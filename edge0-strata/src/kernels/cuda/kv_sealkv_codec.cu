// Optimized isolated trellis codec for SealKV K4V4 (sm_86 / sm_89 / sm_120).
// Drop-in replacement for src/kernels/cuda/kv_sealkv_codec.cu.
// Donor: kacper-daftcode/trellis-kv CUDA Viterbi (L=12, K=4) and qwentin
// little-endian 128 B symbol packing + prefix byte.
//
// Key fixes over the initial implementation:
// - Per-device global codebook buffers (removes cross-device g_inited bug and
//   avoids serialized 32-way __constant__ reads in k_forward and k_decode)
// - k_forward reads cb_f32 with coalesced __ldg loads (keeps exact RN math,
//   MROW=20 float4 transpose, STACK 0, and __launch_bounds__(256, 5))
// - k_walk_pack eliminates uint8_t syms[256] (256 B Local Memory -> 0 B stack),
//   uses __ldg + uint32_t little-endian packing when aligned (byte fallback
//   otherwise), and runs 32-thread warp blocks for better SM utilization
// - k_decode loads the 8 KiB FP16 LUT into __shared__ memory via coalesced
//   uint4 loads and decodes via uint32_t + __shfl_up_sync sliding 12-bit window
//   (4 tiles/block for T >= 256, byte-safe s_lut fallback for unaligned buffers)
// - RHT-256 kernels take precomputed 32-bit sign masks (no inline mix32 hashing),
//   drop __restrict__/__ldg for strictly safe in-place operation, unify Q/O
//   kernels, and adapt warp count per block for small decode vs prefill launches
#include "strata/kernels/kv_sealkv_codec.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kv_sealkv_codebook.inc"
#include "kv_sealkv_codebook_f32.inc"

static_assert(sizeof(kSealKVCodebookF32) == 4096u * sizeof(float),
              "kSealKVCodebookF32 must contain exactly 4096 FP32 entries");
static_assert(sizeof(kSealKVCodebookF16) == 4096u * sizeof(unsigned short),
              "kSealKVCodebookF16 must contain exactly 4096 FP16 entries");

namespace strata::kernels::sealkv {
namespace {

constexpr int N = 256;
constexpr int L = 12;
constexpr int KB = 4;
constexpr int SH = L - KB;          // 8
constexpr int NT = 1 << SH;         // 256 threads
constexpr int NG = 1 << (L - 2 * KB);  // 16
constexpr int NW = NT / 32;         // 8
constexpr int MROW = 20;
constexpr int MBUF = NG * MROW;     // 320
constexpr int TBW = NT / 8;         // 32 traceback words per step
constexpr int kMaxDevs = 64;
constexpr int kMaxSignLayers = 64;

struct SignMask8 {
    uint32_t w[8];
};

struct Kv2SignMasks {
    uint32_t w[2][8];  // [kv_head 0..1][word 0..7]
};

struct DeviceCodecState {
    bool inited = false;
    float* cb_f32 = nullptr;
    uint16_t* lut_f16 = nullptr;
};

DeviceCodecState g_dev[kMaxDevs] = {};
uint32_t g_mask_cache[kMaxSignLayers][2][2][8] = {};
bool g_mask_cached[kMaxSignLayers] = {};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sealkv_codec: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int current_dev_idx() {
    int dev = 0;
    cudaGetDevice(&dev);
    return (dev >= 0 && dev < kMaxDevs) ? dev : 0;
}

bool is_capturing(void* stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing((cudaStream_t) stream, &st);
    return (e == cudaSuccess && st == cudaStreamCaptureStatusActive);
}

DeviceCodecState& ensure_device_tables(bool capturing) {
    const int di = current_dev_idx();
    DeviceCodecState& ds = g_dev[di];
    if (ds.inited) return ds;
    if (capturing) {
        std::fprintf(stderr,
                     "sealkv_codec: codebook not initialized before CUDA graph capture\n");
        return ds;
    }
    float* cb = nullptr;
    uint16_t* lut = nullptr;
    if (cudaMalloc(&cb, sizeof(kSealKVCodebookF32)) != cudaSuccess ||
        cudaMalloc(&lut, sizeof(kSealKVCodebookF16)) != cudaSuccess) {
        if (cb) cudaFree(cb);
        if (lut) cudaFree(lut);
        std::fprintf(stderr, "sealkv_codec: codebook cudaMalloc failed\n");
        std::exit(1);
    }
    if (cudaMemcpy(cb, kSealKVCodebookF32, sizeof(kSealKVCodebookF32), cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        cudaMemcpy(lut, kSealKVCodebookF16, sizeof(kSealKVCodebookF16), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
        cudaFree(cb);
        cudaFree(lut);
        std::fprintf(stderr, "sealkv_codec: codebook cudaMemcpy failed\n");
        std::exit(1);
    }
    ds.cb_f32 = cb;
    ds.lut_f16 = lut;
    ds.inited = true;
    return ds;
}

uint32_t compute_sign_mask_word(int qsa_layer, int kv_head, int is_value, int word) {
    uint32_t m = 0;
    for (int b = 0; b < 32; ++b) {
        const int dim = word * 32 + b;
        uint32_t h = kSignSeed;
        h ^= (uint32_t) qsa_layer * 0x9E3779B9u;
        h ^= (uint32_t) kv_head * 0x85EBCA6Bu;
        h ^= (uint32_t) is_value * 0xC2B2AE35u;
        h ^= (uint32_t) dim * 0x27D4EB2Du;
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h *= 0x846CA68Bu;
        h ^= h >> 16;
        if (h & 1u) m |= (1u << b);
    }
    return m;
}

void ensure_layer_masks(int qsa_layer) {
    if (qsa_layer < 0 || qsa_layer >= kMaxSignLayers || g_mask_cached[qsa_layer]) return;
    for (int h = 0; h < 2; ++h) {
        for (int kv = 0; kv < 2; ++kv) {
            for (int w = 0; w < 8; ++w) {
                g_mask_cache[qsa_layer][h][kv][w] = compute_sign_mask_word(qsa_layer, h, kv, w);
            }
        }
    }
    g_mask_cached[qsa_layer] = true;
}

SignMask8 get_sign_mask8(int qsa_layer, int kv_head, int is_value) {
    SignMask8 out{};
    if (qsa_layer >= 0 && qsa_layer < kMaxSignLayers && kv_head >= 0 && kv_head < 2 &&
        is_value >= 0 && is_value < 2) {
        ensure_layer_masks(qsa_layer);
        for (int w = 0; w < 8; ++w) out.w[w] = g_mask_cache[qsa_layer][kv_head][is_value][w];
    } else {
        for (int w = 0; w < 8; ++w) out.w[w] = compute_sign_mask_word(qsa_layer, kv_head, is_value, w);
    }
    return out;
}

Kv2SignMasks get_kv2_sign_masks(int qsa_layer, int is_value) {
    Kv2SignMasks out{};
    for (int h = 0; h < 2; ++h) {
        const SignMask8 m = get_sign_mask8(qsa_layer, h, is_value);
        for (int w = 0; w < 8; ++w) out.w[h][w] = m.w[w];
    }
    return out;
}

__device__ __forceinline__ void min2(float& v, int& a, float v2, int a2) {
    const bool lt = v2 < v;
    v = lt ? v2 : v;
    a = lt ? a2 : a;
}

__device__ __forceinline__ void min16(const float (&c)[16], float& v, int& a) {
    float w[16];
    int ix[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        w[j] = c[j];
        ix[j] = j;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) min2(w[2 * k], ix[2 * k], w[2 * k + 1], ix[2 * k + 1]);
#pragma unroll
    for (int k = 0; k < 4; ++k) min2(w[4 * k], ix[4 * k], w[4 * k + 2], ix[4 * k + 2]);
#pragma unroll
    for (int k = 0; k < 2; ++k) min2(w[8 * k], ix[8 * k], w[8 * k + 4], ix[8 * k + 4]);
    min2(w[0], ix[0], w[8], ix[8]);
    v = w[0];
    a = ix[0];
}

// Bit-exact Viterbi forward (L=12, K=4). Uses coalesced __ldg loads for cb_f32
// instead of serialized 32-way __constant__ fetches.
__global__ void __launch_bounds__(NT, 5)
k_forward(const float* __restrict__ x, const float* __restrict__ cb_f32,
          uint32_t* __restrict__ tb, int32_t* __restrict__ best) {
    __shared__ float xs[N];
    __shared__ __align__(16) float ms[2][MBUF];
    __shared__ float rv[NW];
    __shared__ int rs[NW];

    const int tile = (int) blockIdx.x;
    const int i = (int) threadIdx.x;
    const int lane = i & 31, warp = i >> 5;
    const int g = i >> KB;
    const float* xrow = x + (size_t) tile * N;
    uint32_t* tbt = tb + (size_t) tile * N * TBW + (i >> 3);

    xs[i] = __ldg(&xrow[i]);
    float cbv[16], cost[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) cbv[j] = __ldg(&cb_f32[(j << SH) | i]);
    __syncthreads();

    {
        const float x0 = xs[0];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(x0, cbv[j]);
            cost[j] = __fmul_rn(d, d);
        }
    }
    const int mslot = (i & (NG - 1)) * MROW + (i >> (L - 2 * KB));
    const float4* mrow0 = reinterpret_cast<const float4*>(&ms[0][g * MROW]);
    const float4* mrow1 = reinterpret_cast<const float4*>(&ms[1][g * MROW]);

#pragma unroll 1
    for (int t = 1; t < N; ++t) {
        float m;
        int a;
        min16(cost, m, a);
        const int par = t & 1;
        ms[par][mslot] = m;
        uint32_t w = (uint32_t) a;
        w |= __shfl_down_sync(0xffffffffu, w, 1) << 4;
        w |= __shfl_down_sync(0xffffffffu, w, 2) << 8;
        w |= __shfl_down_sync(0xffffffffu, w, 4) << 16;
        if ((lane & 7) == 0) tbt[(size_t) t * TBW] = w;
        __syncthreads();
        const float xt = xs[t];
        const float4* mr = par ? mrow1 : mrow0;
        const float4 m0 = mr[0], m1 = mr[1], m2 = mr[2], m3 = mr[3];
        const float mm[16] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w,
                              m2.x, m2.y, m2.z, m2.w, m3.x, m3.y, m3.z, m3.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(xt, cbv[j]);
            cost[j] = __fadd_rn(mm[j], __fmul_rn(d, d));
        }
    }

    float v;
    int a;
    min16(cost, v, a);
    int s = (a << SH) | i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int s2 = __shfl_xor_sync(0xffffffffu, s, o);
        if (v2 < v || (v2 == v && s2 < s)) {
            v = v2;
            s = s2;
        }
    }
    if (lane == 0) {
        rv[warp] = v;
        rs[warp] = s;
    }
    __syncthreads();
    if (i == 0) {
        for (int k = 1; k < NW; ++k) {
            const float v2 = rv[k];
            const int s2 = rs[k];
            if (v2 < v || (v2 == v && s2 < s)) {
                v = v2;
                s = s2;
            }
        }
        best[tile] = s;
    }
}

// Zero-stack traceback + little-endian 128 B symbol packing + prefix byte.
// ALIGNED_U32=true requires 4-byte aligned `codes` (32 uint32 stores vs 128 byte stores).
template <bool ALIGNED_U32>
__global__ void k_walk_pack(const uint32_t* __restrict__ tb, const int32_t* __restrict__ best,
                            uint8_t* __restrict__ codes, uint8_t* __restrict__ prefix, int T) {
    const int tile = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (tile >= T) return;
    const uint32_t* tbt = tb + (size_t) tile * N * TBW;
    uint8_t* dst = codes + (size_t) tile * 128;

    int s = __ldg(&best[tile]);
    if (ALIGNED_U32) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
        uint32_t packed = 0u;
        for (int t = N - 1; t > 0; --t) {
            packed |= ((uint32_t) (s & 15)) << ((t & 7) * 4);
            if ((t & 7) == 0) {
                dst32[t >> 3] = packed;
                packed = 0u;
            }
            const int c = s >> KB;
            const uint32_t w = __ldg(&tbt[(size_t) t * TBW + (c >> 3)]);
            const int nib = (int) ((w >> ((c & 7) * 4)) & 15u);
            s = c | (nib << SH);
        }
        packed |= (uint32_t) (s & 15);
        dst32[0] = packed;
    } else {
        uint8_t odd_sym = 0;
        for (int t = N - 1; t > 0; --t) {
            const uint8_t sym = (uint8_t) (s & 15);
            if (t & 1) {
                odd_sym = sym;
            } else {
                dst[t >> 1] = (uint8_t) (sym | (odd_sym << 4));
            }
            const int c = s >> KB;
            const uint32_t w = __ldg(&tbt[(size_t) t * TBW + (c >> 3)]);
            const int nib = (int) ((w >> ((c & 7) * 4)) & 15u);
            s = c | (nib << SH);
        }
        dst[0] = (uint8_t) ((s & 15) | (odd_sym << 4));
    }
    prefix[tile] = (uint8_t) (((s >> 8) & 15) | (((s >> 4) & 15) << 4));  // n0 | n1<<4
}

template <int K_THREADS>
__device__ __forceinline__ void load_lut_smem(const uint16_t* __restrict__ lut_dev,
                                              uint16_t* __restrict__ s_lut) {
    const int tid = (int) threadIdx.x;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(lut_dev);
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(s_lut);
    constexpr int kVecPerThread = 512 / K_THREADS;  // 8192 B = 512 uint4
#pragma unroll
    for (int i = 0; i < kVecPerThread; ++i) {
        dst4[tid + i * K_THREADS] = __ldg(&src4[tid + i * K_THREADS]);
    }
}

// Fast decode over extended 258-nibble stream [prefix | 128 symbol bytes].
// Requires 4-byte aligned `codes` and 16-byte aligned `out`.
template <int TILES_PER_BLOCK>
__global__ void k_decode_fast(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ prefix,
                              const uint16_t* __restrict__ lut_dev, float* __restrict__ out, int T) {
    constexpr int kThreads = TILES_PER_BLOCK * 32;
    __shared__ __align__(16) uint16_t s_lut[4096];
    load_lut_smem<kThreads>(lut_dev, s_lut);
    if (TILES_PER_BLOCK > 1) __syncthreads();
    else __syncwarp();

    const int lane = (int) threadIdx.x & 31;
    const int warp_id = (int) threadIdx.x >> 5;
    const int tile = (int) blockIdx.x * TILES_PER_BLOCK + warp_id;
    if (tile >= T) return;

    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(codes + (size_t) tile * 128) + lane);
    const uint32_t w_prev = __shfl_up_sync(0xffffffffu, w, 1);
    const uint32_t prev_byte =
        (lane == 0) ? (uint32_t) __ldg(&prefix[tile]) : (w_prev >> 24);
    uint32_t st = ((prev_byte & 0xFu) << 4) | (prev_byte >> 4);
    uint32_t ww = w;
    uint16_t hv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        st = ((st << 4) | (ww & 0xFu)) & 0xFFFu;
        ww >>= 4;
        hv[k] = s_lut[st];
    }

    float4* dst4 = reinterpret_cast<float4*>(out + (size_t) tile * N);
    dst4[lane * 2] = make_float4(__half2float(__ushort_as_half(hv[0])),
                                 __half2float(__ushort_as_half(hv[1])),
                                 __half2float(__ushort_as_half(hv[2])),
                                 __half2float(__ushort_as_half(hv[3])));
    dst4[lane * 2 + 1] = make_float4(__half2float(__ushort_as_half(hv[4])),
                                     __half2float(__ushort_as_half(hv[5])),
                                     __half2float(__ushort_as_half(hv[6])),
                                     __half2float(__ushort_as_half(hv[7])));
}

// Alignment-safe fallback (still uses __shared__ s_lut instead of __constant__).
__global__ void k_decode_unaligned(const uint8_t* __restrict__ codes,
                                   const uint8_t* __restrict__ prefix,
                                   const uint16_t* __restrict__ lut_dev,
                                   float* __restrict__ out, int T) {
    __shared__ __align__(16) uint16_t s_lut[4096];
    load_lut_smem<N>(lut_dev, s_lut);
    __syncthreads();

    const int tile = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (tile >= T || d >= N) return;
    const uint8_t* c = codes + (size_t) tile * 128;
    const uint8_t pfx = prefix[tile];
    uint32_t nibs[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int ext = d + k;
        if (ext <= 0) {
            nibs[k] = (uint32_t) (pfx & 15u);
        } else if (ext == 1) {
            nibs[k] = (uint32_t) (pfx >> 4);
        } else {
            const int t = ext - 2;
            const uint8_t byte = c[t >> 1];
            nibs[k] = (uint32_t) ((t & 1) ? (byte >> 4) : (byte & 15u));
        }
    }
    const uint32_t state = (nibs[0] << 8) | (nibs[1] << 4) | nibs[2];
    const uint16_t h = s_lut[state];
    out[(size_t) tile * N + d] = __half2float(__ushort_as_half(h));
}

template <bool INVERSE>
__device__ __forceinline__ void rht256_warp_apply(const float* src, float* dst, int64_t row_idx,
                                                  const uint32_t m[8], int lane) {
    constexpr int el_w = N / 32;  // 8
    const float* row_src = src + row_idx * N;
    float* row_dst = dst + row_idx * N;
    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int dim = i * 32 + lane;
        float v = row_src[dim];
        if (!INVERSE) v *= ((m[i] >> lane) & 1u) ? 1.0f : -1.0f;
        reg[i] = v * (1.0f / 16.0f);
    }
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, 32);
            reg[j] = ((lane & h) == 0) ? (val + val2) : (val2 - val);
        }
    }
#pragma unroll
    for (int h = 32; h < N; h <<= 1) {
        const int step = h >> 5;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int dim = i * 32 + lane;
        float v = reg[i];
        if (INVERSE) v *= ((m[i] >> lane) & 1u) ? 1.0f : -1.0f;
        row_dst[dim] = v;
    }
}

// No __restrict__: safely supports in-place src == dst (loads finish before stores).
template <bool INVERSE>
__global__ void rht256_kernel(const float* src, float* dst, int64_t n_rows, SignMask8 masks) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    rht256_warp_apply<INVERSE>(src, dst, r, masks.w, (int) threadIdx.x);
}

// Unified Q/O batched kernel with GQA map (r % 24) / 12. No __restrict__ for safe in-place use.
template <bool INVERSE>
__global__ void rht256_gqa_kernel(const float* src, float* dst, int64_t n_q_heads,
                                  Kv2SignMasks masks) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_q_heads) return;
    const int kv_head = (int) ((r % 24) / 12);
    rht256_warp_apply<INVERSE>(src, dst, r, masks.w[kv_head], (int) threadIdx.x);
}

}  // namespace

float codebook_std() { return kCodebookStd; }

void codec_init() { ensure_device_tables(false); }

void codec_upload_codebook(const float* cb_f32_4096) {
    if (!cb_f32_4096) return;
    DeviceCodecState& ds = ensure_device_tables(false);
    if (!ds.inited || !ds.cb_f32 || !ds.lut_f16) return;
    std::vector<uint16_t> lut(4096);
    for (int i = 0; i < 4096; ++i) {
        const __half h = __float2half(cb_f32_4096[i]);
        lut[(size_t) i] = *reinterpret_cast<const uint16_t*>(&h);
    }
    if (cudaMemcpy(ds.cb_f32, cb_f32_4096, 4096 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ds.lut_f16, lut.data(), 4096 * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "sealkv_codec: codebook upload failed\n");
        std::exit(1);
    }
}

uint64_t encode_workspace_bytes(int num_vecs) {
    if (num_vecs < 1) num_vecs = 1;
    const uint64_t tb = (uint64_t) num_vecs * N * TBW * sizeof(uint32_t);
    const uint64_t best = (uint64_t) num_vecs * sizeof(int32_t);
    return tb + best + 256;
}

void encode_trellis_batch(const float* z, int num_vecs, uint8_t* codes, uint8_t* prefix,
                          void* workspace, void* stream) {
    if (num_vecs <= 0) return;
    const DeviceCodecState& ds = ensure_device_tables(is_capturing(stream));
    if (!ds.inited || !workspace) return;
    auto* st = (cudaStream_t) stream;
    uint8_t* ws = (uint8_t*) workspace;
    uint32_t* tb = (uint32_t*) ws;
    int32_t* best = (int32_t*) (ws + (size_t) num_vecs * N * TBW * sizeof(uint32_t));
    k_forward<<<(unsigned) num_vecs, NT, 0, st>>>(z, ds.cb_f32, tb, best);
    const unsigned wp_blocks = (unsigned) ((num_vecs + 31) / 32);
    if ((reinterpret_cast<uintptr_t>(codes) & 3u) == 0u) {
        k_walk_pack<true><<<wp_blocks, 32, 0, st>>>(tb, best, codes, prefix, num_vecs);
    } else {
        k_walk_pack<false><<<wp_blocks, 32, 0, st>>>(tb, best, codes, prefix, num_vecs);
    }
    check("encode_trellis_batch");
}

void decode_trellis_batch(const uint8_t* codes, const uint8_t* prefix, int num_vecs, float* out,
                          void* stream) {
    if (num_vecs <= 0) return;
    const DeviceCodecState& ds = ensure_device_tables(is_capturing(stream));
    if (!ds.inited) return;
    auto* st = (cudaStream_t) stream;
    const bool aligned = ((reinterpret_cast<uintptr_t>(codes) & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (aligned) {
        if (num_vecs >= 256) {
            const unsigned blocks = (unsigned) ((num_vecs + 3) / 4);
            k_decode_fast<4><<<blocks, 128, 0, st>>>(codes, prefix, ds.lut_f16, out, num_vecs);
        } else {
            k_decode_fast<1><<<(unsigned) num_vecs, 32, 0, st>>>(codes, prefix, ds.lut_f16, out,
                                                                 num_vecs);
        }
    } else {
        k_decode_unaligned<<<(unsigned) num_vecs, N, 0, st>>>(codes, prefix, ds.lut_f16, out,
                                                              num_vecs);
    }
    check("decode_trellis_batch");
}

uint32_t rht_sign_mask_word(int qsa_layer, int kv_head, int is_value, int word) {
    if (qsa_layer >= 0 && qsa_layer < kMaxSignLayers && kv_head >= 0 && kv_head < 2 &&
        is_value >= 0 && is_value < 2 && word >= 0 && word < 8) {
        ensure_layer_masks(qsa_layer);
        return g_mask_cache[qsa_layer][kv_head][is_value][word];
    }
    return compute_sign_mask_word(qsa_layer, kv_head, is_value, word);
}

void rht256_cuda(const float* src, float* dst, int n_rows, int qsa_layer, int kv_head,
                 int is_value, bool inverse, void* stream) {
    if (n_rows <= 0) return;
    const SignMask8 masks = get_sign_mask8(qsa_layer, kv_head, is_value);
    const unsigned wy = (n_rows >= 256) ? 4u : 1u;
    dim3 block(32u, wy);
    dim3 grid((unsigned) (((int64_t) n_rows + wy - 1) / wy));
    auto* st = (cudaStream_t) stream;
    if (inverse) rht256_kernel<true><<<grid, block, 0, st>>>(src, dst, n_rows, masks);
    else rht256_kernel<false><<<grid, block, 0, st>>>(src, dst, n_rows, masks);
    check("rht256");
}

void rht256_q_cuda(const float* src, float* dst, int n_q_heads, int qsa_layer, bool inverse,
                   void* stream) {
    if (n_q_heads <= 0) return;
    const Kv2SignMasks masks = get_kv2_sign_masks(qsa_layer, 0);
    const unsigned wy = (n_q_heads >= 256) ? 4u : 1u;
    dim3 block(32u, wy);
    dim3 grid((unsigned) (((int64_t) n_q_heads + wy - 1) / wy));
    auto* st = (cudaStream_t) stream;
    if (inverse) rht256_gqa_kernel<true><<<grid, block, 0, st>>>(src, dst, n_q_heads, masks);
    else rht256_gqa_kernel<false><<<grid, block, 0, st>>>(src, dst, n_q_heads, masks);
    check("rht256_q");
}

void rht256_o_cuda(const float* src, float* dst, int n_q_heads, int qsa_layer, void* stream) {
    if (n_q_heads <= 0) return;
    const Kv2SignMasks masks = get_kv2_sign_masks(qsa_layer, 1);
    const unsigned wy = (n_q_heads >= 256) ? 4u : 1u;
    dim3 block(32u, wy);
    dim3 grid((unsigned) (((int64_t) n_q_heads + wy - 1) / wy));
    rht256_gqa_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(src, dst, n_q_heads, masks);
    check("rht256_o");
}

}  // namespace strata::kernels::sealkv