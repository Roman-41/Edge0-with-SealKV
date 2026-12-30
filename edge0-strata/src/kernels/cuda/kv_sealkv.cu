// Optimized SealKV K4V4 pool, fused RHT+append, batched BMS+Viterbi seal (sm_86 / sm_89 / sm_120).
// Drop-in replacement for src/kernels/cuda/kv_sealkv.cu.
// Indexer caches are never touched here.
//
// Key fixes over the initial implementation:
// - Fused RHT-256 + BF16 sink/window append (1 launch/span or 1 launch/step instead of 5*T)
// - Automatic subchunking in sealkv_append_span when pos0 + T - sealed_end > W (prevents
//   ring-buffer overwrite of middle tokens even if caller passes T = 512 > W = 256)
// - Batched BMS kernel reads directly from BF16 win[] (no gather_block/store_scales/store_means),
//   uses warp reductions (4 __syncthreads() instead of 172), and avoids positive-peak clipping
// - Integrated zero-stack, *go-gated Viterbi L=12/K=4 forward + direct-write walk/pack
//   (bit-exact match with kv_sealkv_codec.cu; 0 B Local Memory; eliminates store_codes)
// - Dirty-tracked host mirror removes cudaStreamSynchronize + D2H stalls on non-capture calls
// - Per-device scratch isolation and CUDA-graph-safe 1-2 attempt gated capture path
#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/decode_profile.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kv_sealkv_codebook_f32.inc"

static_assert(sizeof(kSealKVCodebookF32) == 4096u * sizeof(float),
              "kSealKVCodebookF32 must contain exactly 4096 FP32 entries");

namespace strata::kernels {
namespace {

constexpr int kHeadDim = 256;
constexpr int kMaxDevs = 64;
constexpr int kMaxPools = 64;
constexpr int kMaxSignLayers = 64;

// Viterbi L=12, K=4 geometry (must match kv_sealkv_codec.cu).
constexpr int kVN = 256;
constexpr int kVL = 12;
constexpr int kVKB = 4;
constexpr int kVSH = kVL - kVKB;              // 8
constexpr int kVNT = 1 << kVSH;               // 256 threads
constexpr int kVNG = 1 << (kVL - 2 * kVKB);   // 16
constexpr int kVNW = kVNT / 32;               // 8
constexpr int kVMROW = 20;
constexpr int kVMBUF = kVNG * kVMROW;         // 320
constexpr int kVTBW = kVNT / 8;               // 32 words/step
constexpr int kVecsPerBlock = 64;             // 16 tokens * 2 (K/V) * 2 (heads)

// Up to 7 blocks (448 vectors) per launch covers a full 112-token subchunk in one shot
// (~14.45 MiB scratch per device). The batch is sized by the 112-token subchunk, so the
// same launch covers RTX 30, RTX 40 and RTX 50 cards.
constexpr int kMaxSealBatchBlocks = 7;
constexpr int kMaxSealBatchVecs = kMaxSealBatchBlocks * kVecsPerBlock;  // 448

__device__ __constant__ float c_sealkv_cb_f32[4096];

struct KvSignMasks {
    uint32_t w[2][2][8];  // [kv_head][is_value][word], bit lane = dim word*32 + lane
};

struct DeviceScratch {
    bool cb_inited = false;
    uint32_t* tb = nullptr;
    int32_t* best = nullptr;
    float* z = nullptr;
    uint8_t* codes16 = nullptr;
    uint8_t* pref16 = nullptr;
    int32_t* go = nullptr;
};

struct PoolTrack {
    const int32_t* key = nullptr;
    bool committed_dirty = false;
    bool sealed_dirty = false;
};

DeviceScratch g_dev[kMaxDevs] = {};
PoolTrack g_tracks[kMaxPools] = {};
KvSignMasks g_mask_cache[kMaxSignLayers] = {};
bool g_mask_cached[kMaxSignLayers] = {};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sealkv: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t align16(uint64_t n) { return (n + 15u) & ~15ull; }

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

PoolTrack* find_track(const int32_t* key) {
    if (!key) return nullptr;
    for (int i = 0; i < kMaxPools; ++i) {
        if (g_tracks[i].key == key) return &g_tracks[i];
    }
    return nullptr;
}

PoolTrack* find_or_create_track(const int32_t* key) {
    if (!key) return nullptr;
    if (PoolTrack* t = find_track(key)) return t;
    for (int i = 0; i < kMaxPools; ++i) {
        if (g_tracks[i].key == nullptr) {
            g_tracks[i] = PoolTrack{key, false, false};
            return &g_tracks[i];
        }
    }
    return nullptr;
}

KvSignMasks get_sign_masks(int qsa_layer) {
    if (qsa_layer >= 0 && qsa_layer < kMaxSignLayers && g_mask_cached[qsa_layer]) {
        return g_mask_cache[qsa_layer];
    }
    KvSignMasks m{};
    for (int h = 0; h < 2; ++h) {
        for (int kv = 0; kv < 2; ++kv) {
            for (int w = 0; w < 8; ++w) {
                m.w[h][kv][w] = sealkv::rht_sign_mask_word(qsa_layer, h, kv, w);
            }
        }
    }
    if (qsa_layer >= 0 && qsa_layer < kMaxSignLayers) {
        g_mask_cache[qsa_layer] = m;
        g_mask_cached[qsa_layer] = true;
    }
    return m;
}

DeviceScratch& ensure_scratch(bool capturing) {
    const int di = current_dev_idx();
    DeviceScratch& sc = g_dev[di];
    if (!capturing) sealkv::codec_init();
    if (!sc.cb_inited) {
        if (capturing) {
            std::fprintf(stderr, "sealkv: codebook not initialized before CUDA graph capture\n");
            return sc;
        }
        cudaMemcpyToSymbol(c_sealkv_cb_f32, kSealKVCodebookF32, sizeof(kSealKVCodebookF32));
        check("upload codebook f32");
        sc.cb_inited = true;
    }
    if (sc.tb == nullptr) {
        if (capturing) {
            std::fprintf(stderr, "sealkv: scratch not allocated before CUDA graph capture\n");
            return sc;
        }
        const size_t tb_bytes =
            (size_t) kMaxSealBatchVecs * (size_t) kVN * (size_t) kVTBW * sizeof(uint32_t);
        if (cudaMalloc(&sc.tb, tb_bytes) != cudaSuccess ||
            cudaMalloc(&sc.best, (size_t) kMaxSealBatchVecs * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&sc.z, (size_t) kMaxSealBatchVecs * (size_t) kVN * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sc.codes16, 16u * 128u) != cudaSuccess ||
            cudaMalloc(&sc.pref16, 16u) != cudaSuccess ||
            cudaMalloc(&sc.go, sizeof(int32_t)) != cudaSuccess) {
            std::fprintf(stderr, "sealkv: ensure_scratch cudaMalloc failed\n");
            std::exit(1);
        }
    }
    return sc;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16(x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t x) {
    return __uint_as_float((uint32_t) x << 16);
}

// Forward RHT-256 on one warp (32 lanes x 8 dims, identical to kv_sealkv_codec.cu).
__device__ __forceinline__ void rht256_fwd_to_bf16_warp(const float* __restrict__ src,
                                                        uint16_t* __restrict__ dst,
                                                        const uint32_t masks[8], int lane) {
    constexpr int el_w = 8;
    float reg[el_w];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float sgn = ((masks[i] >> lane) & 1u) ? 1.0f : -1.0f;
        reg[i] = (__ldg(&src[i * 32 + lane]) * sgn) * (1.0f / 16.0f);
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
    for (int h = 32; h < kHeadDim; h <<= 1) {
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
        dst[i * 32 + lane] = f32_to_bf16(reg[i]);
    }
}

__global__ void set_i32_kernel(int32_t* dst, int32_t val) {
    *dst = val;
}

__global__ void seal_decide_kernel(const int32_t* __restrict__ committed,
                                   const int32_t* __restrict__ sealed, int B, int Delta,
                                   int32_t* __restrict__ go) {
    *go = (*sealed + B <= *committed - Delta) ? 1 : 0;
}

__global__ void seal_bump_kernel(int32_t* __restrict__ sealed, const int32_t* __restrict__ go, int B) {
    if (*go) *sealed += B;
}

// 1 block = 1 token, 4 warps = (K, h0), (K, h1), (V, h0), (V, h1).
__global__ void rht_append_span_kernel(uint16_t* __restrict__ sink_k, uint16_t* __restrict__ sink_v,
                                       uint16_t* __restrict__ win_k, uint16_t* __restrict__ win_v,
                                       const float* __restrict__ k_rope, const float* __restrict__ v,
                                       int pos0, int P, int W, int win_mask, KvSignMasks masks) {
    const int t = (int) blockIdx.x;
    const int w = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int is_val = w >> 1;
    const int h = w & 1;
    const int pos = pos0 + t;
    const int slot = (win_mask >= 0) ? (pos & win_mask) : (pos % W);

    const float* src = (is_val ? v : k_rope) + ((size_t) t * 2 + h) * kHeadDim;
    uint16_t* win_dst = (is_val ? win_v : win_k) + ((size_t) slot * 2 + h) * kHeadDim;

    constexpr int el_w = 8;
    float reg[el_w];
    const uint32_t* m = masks.w[h][is_val];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float sgn = ((m[i] >> lane) & 1u) ? 1.0f : -1.0f;
        reg[i] = (__ldg(&src[i * 32 + lane]) * sgn) * (1.0f / 16.0f);
    }
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, sh, 32);
            reg[j] = ((lane & sh) == 0) ? (val + val2) : (val2 - val);
        }
    }
#pragma unroll
    for (int sh = 32; sh < kHeadDim; sh <<= 1) {
        const int step = sh >> 5;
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
    uint16_t* sink_dst = (pos < P) ? ((is_val ? sink_v : sink_k) + ((size_t) pos * 2 + h) * kHeadDim)
                                   : nullptr;
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const uint16_t b = f32_to_bf16(reg[i]);
        const int dim = i * 32 + lane;
        win_dst[dim] = b;
        if (sink_dst) sink_dst[dim] = b;
    }
}

// 1 block = 128 threads (4 warps) for single-token decode/verify step (CUDA-graph safe).
__global__ void rht_append_step_kernel(uint16_t* __restrict__ sink_k, uint16_t* __restrict__ sink_v,
                                       uint16_t* __restrict__ win_k, uint16_t* __restrict__ win_v,
                                       const float* __restrict__ k_rope, const float* __restrict__ v,
                                       const int32_t* __restrict__ step, int P, int W, int win_mask,
                                       int32_t* __restrict__ committed_len, KvSignMasks masks) {
    const int pos = __ldg(step + kStepPos);
    const int w = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int is_val = w >> 1;
    const int h = w & 1;
    const int slot = (win_mask >= 0) ? (pos & win_mask) : (pos % W);

    const float* src = (is_val ? v : k_rope) + (size_t) h * kHeadDim;
    uint16_t* win_dst = (is_val ? win_v : win_k) + ((size_t) slot * 2 + h) * kHeadDim;

    constexpr int el_w = 8;
    float reg[el_w];
    const uint32_t* m = masks.w[h][is_val];
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float sgn = ((m[i] >> lane) & 1u) ? 1.0f : -1.0f;
        reg[i] = (__ldg(&src[i * 32 + lane]) * sgn) * (1.0f / 16.0f);
    }
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, sh, 32);
            reg[j] = ((lane & sh) == 0) ? (val + val2) : (val2 - val);
        }
    }
#pragma unroll
    for (int sh = 32; sh < kHeadDim; sh <<= 1) {
        const int step_w = sh >> 5;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step_w) {
#pragma unroll
            for (int k = 0; k < step_w; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step_w];
                reg[j + k] = x + y;
                reg[j + k + step_w] = x - y;
            }
        }
    }
    uint16_t* sink_dst = (pos < P) ? ((is_val ? sink_v : sink_k) + ((size_t) pos * 2 + h) * kHeadDim)
                                   : nullptr;
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const uint16_t b = f32_to_bf16(reg[i]);
        const int dim = i * 32 + lane;
        win_dst[dim] = b;
        if (sink_dst) sink_dst[dim] = b;
    }
    if (w == 0 && lane == 0 && committed_len) *committed_len = pos + 1;
}

// Batched BMS + mean quantization + per-token RMS normalization + direct scale/mean writes.
// Grid: n_blocks * 4 (one block per (b_idx, kv, h)). Block: 256 threads (1 thread per dim d).
// Only 4 __syncthreads() per block (down from 172 in the original kernel).
__global__ void bms_seal_batch_kernel(
    const uint16_t* __restrict__ win_k, const uint16_t* __restrict__ win_v,
    uint16_t* __restrict__ mid_k_scales, uint16_t* __restrict__ mid_v_scales,
    uint8_t* __restrict__ mid_k_means, uint8_t* __restrict__ mid_v_means,
    float* __restrict__ z_out, const int32_t* __restrict__ sealed_base_dev, int sealed_base_host,
    const int32_t* __restrict__ go, int P, int W, int win_mask, int mean_bits, int rec_bytes,
    float codebook_std) {
    if (go && !*go) return;

    const int grp = (int) blockIdx.x;
    const int b_idx = grp >> 2;
    const int kv = (grp >> 1) & 1;
    const int h = grp & 1;
    const int d = (int) threadIdx.x;
    const int lane = d & 31;
    const int wid = d >> 5;

    const int t0 = (sealed_base_dev ? __ldg(sealed_base_dev) : sealed_base_host) + (b_idx << 4);
    const int t_mid0 = t0 - P;
    const int block_id = t_mid0 >> 4;

    const uint16_t* __restrict__ win = kv ? win_v : win_k;
    uint16_t* __restrict__ mid_scales = kv ? mid_v_scales : mid_k_scales;
    uint8_t* __restrict__ mean_rec =
        (kv ? mid_v_means : mid_k_means) + ((size_t) block_id * 2 + h) * rec_bytes;

    float xv[16];
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int pos = t0 + t;
        const int slot = (win_mask >= 0) ? (pos & win_mask) : (pos % W);
        const float val = bf16_to_f32(__ldg(&win[((size_t) slot * 2 + h) * kHeadDim + d]));
        xv[t] = val;
        sum += val;
    }
    const float mu_d = sum * (1.0f / 16.0f);

    __shared__ float s_warp[8];
    __shared__ float s_maxabs;
    __shared__ float s_e2[16][8];
    __shared__ float s_a[16];

    float ma = fabsf(mu_d);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
    if (lane == 0) s_warp[wid] = ma;
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_maxabs = fmaxf(v, 1e-6f);
    }
    __syncthreads();

    constexpr float eps = 1e-6f;
    const float maxabs = s_maxabs;
    float muhat_d;
    uint16_t m_bf;
    if (mean_bits == 8) {
        // Scale by 128/127 so +maxabs maps to u=255 without positive-peak clipping.
        // Decoder reconstructs muhat = m * (u - 128) / 128.
        m_bf = f32_to_bf16(maxabs * (128.0f / 127.0f));
        const float m_dq = bf16_to_f32(m_bf);
        int u = (int) rintf(mu_d / m_dq * 128.0f + 128.0f);
        if (u < 0) u = 0;
        if (u > 255) u = 255;
        mean_rec[4 + d] = (uint8_t) u;
        muhat_d = m_dq * ((float) u - 128.0f) * (1.0f / 128.0f);
    } else {
        // Scale by 8/7 so +maxabs maps to u=15 without 12.5% positive-peak clipping.
        // Decoder reconstructs muhat = m * (u - 8) / 8.
        m_bf = f32_to_bf16(maxabs * (8.0f / 7.0f));
        const float m_dq = bf16_to_f32(m_bf);
        int u = (int) rintf(mu_d / m_dq * 8.0f + 8.0f);
        if (u < 0) u = 0;
        if (u > 15) u = 15;
        const uint32_t u_lo = (uint32_t) u;
        const uint32_t u_hi = __shfl_down_sync(0xffffffffu, u_lo, 1);
        if ((d & 1) == 0) mean_rec[4 + (d >> 1)] = (uint8_t) (u_lo | (u_hi << 4));
        muhat_d = m_dq * ((float) u - 8.0f) * (1.0f / 8.0f);
    }
    if (d == 0) *reinterpret_cast<uint32_t*>(mean_rec) = (uint32_t) m_bf;


#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const float e = xv[t] - muhat_d;
        xv[t] = e;
        float e2 = e * e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, off);
        if (lane == 0) s_e2[t][wid] = e2;
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int t = wid + pass * 8;
        float ss = (lane < 8) ? s_e2[t][lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) {
            float rho = sqrtf(ss * (1.0f / 256.0f));
            if (!(rho > eps)) rho = eps;
            const uint16_t a_bf = f32_to_bf16(rho / codebook_std);
            s_a[t] = bf16_to_f32(a_bf);
            mid_scales[(size_t) (t_mid0 + t) * 2 + h] = a_bf;
        }
    }
    __syncthreads();

    float* z_blk = z_out + (size_t) grp * 16 * kHeadDim;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const float a = s_a[t];
        z_blk[t * kHeadDim + d] = (a > 0.f) ? (xv[t] / a) : 0.f;
    }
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

// Bit-exact match with k_forward in kv_sealkv_codec.cu, plus *go early exit for CUDA graphs.
__global__ void __launch_bounds__(kVNT, 5)
viterbi_fwd_batch_kernel(const float* __restrict__ x, uint32_t* __restrict__ tb,
                         int32_t* __restrict__ best, const int32_t* __restrict__ go, int num_vecs) {
    if (go && !*go) return;
    const int tile = (int) blockIdx.x;
    if (tile >= num_vecs) return;

    __shared__ float xs[kVN];
    __shared__ __align__(16) float ms[2][kVMBUF];
    __shared__ float rv[kVNW];
    __shared__ int rs[kVNW];

    const int i = (int) threadIdx.x;
    const int lane = i & 31, warp = i >> 5;
    const int g = i >> kVKB;
    const float* xrow = x + (size_t) tile * kVN;
    uint32_t* tbt = tb + (size_t) tile * kVN * kVTBW + (i >> 3);

    xs[i] = xrow[i];
    float cbv[16], cost[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) cbv[j] = c_sealkv_cb_f32[(j << kVSH) | i];
    __syncthreads();

    {
        const float x0 = xs[0];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(x0, cbv[j]);
            cost[j] = __fmul_rn(d, d);
        }
    }
    const int mslot = (i & (kVNG - 1)) * kVMROW + (i >> (kVL - 2 * kVKB));
    const float4* mrow0 = reinterpret_cast<const float4*>(&ms[0][g * kVMROW]);
    const float4* mrow1 = reinterpret_cast<const float4*>(&ms[1][g * kVMROW]);

#pragma unroll 1
    for (int t = 1; t < kVN; ++t) {
        float m;
        int a;
        min16(cost, m, a);
        const int par = t & 1;
        ms[par][mslot] = m;
        uint32_t w = (uint32_t) a;
        w |= __shfl_down_sync(0xffffffffu, w, 1) << 4;
        w |= __shfl_down_sync(0xffffffffu, w, 2) << 8;
        w |= __shfl_down_sync(0xffffffffu, w, 4) << 16;
        if ((lane & 7) == 0) tbt[(size_t) t * kVTBW] = w;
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
    int s = (a << kVSH) | i;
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
        for (int k = 1; k < kVNW; ++k) {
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

// Zero-stack (0 B Local Memory) traceback + direct write into mid_{k,v}_codes / prefix.
__global__ void viterbi_walk_pack_batch_kernel(
    const uint32_t* __restrict__ tb, const int32_t* __restrict__ best,
    uint8_t* __restrict__ mid_k_codes, uint8_t* __restrict__ mid_v_codes,
    uint8_t* __restrict__ mid_k_prefix, uint8_t* __restrict__ mid_v_prefix,
    const int32_t* __restrict__ sealed_base_dev, int sealed_base_host,
    const int32_t* __restrict__ go, int P, int num_vecs) {
    if (go && !*go) return;
    const int tile = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (tile >= num_vecs) return;

    const int grp = tile >> 4;
    const int tok = tile & 15;
    const int b_idx = grp >> 2;
    const int kv = (grp >> 1) & 1;
    const int h = grp & 1;
    const int t0 = (sealed_base_dev ? __ldg(sealed_base_dev) : sealed_base_host) + (b_idx << 4);
    const int t_mid = (t0 - P) + tok;

    const uint32_t* tbt = tb + (size_t) tile * kVN * kVTBW;
    uint8_t* dst = (kv ? mid_v_codes : mid_k_codes) + ((size_t) t_mid * 2 + h) * 128;
    uint8_t* pfx = (kv ? mid_v_prefix : mid_k_prefix) + ((size_t) t_mid * 2 + h);

    uint8_t odd_sym = 0;
    int s = best[tile];
    for (int t = kVN - 1; t > 0; --t) {
        const uint8_t sym = (uint8_t) (s & 15);
        if (t & 1) {
            odd_sym = sym;
        } else {
            dst[t >> 1] = (uint8_t) (sym | (odd_sym << 4));
        }
        const int c = s >> kVKB;
        const uint32_t w = tbt[(size_t) t * kVTBW + (c >> 3)];
        const int nib = (int) ((w >> ((c & 7) * 4)) & 15u);
        s = c | (nib << kVSH);
    }
    dst[0] = (uint8_t) ((s & 15) | (odd_sym << 4));
    *pfx = (uint8_t) (((s >> 8) & 15) | (((s >> 4) & 15) << 4));
}

// Used only when caller passes a custom non-null workspace to sealkv_seal_ready.
__global__ void scatter_16_kernel(uint8_t* __restrict__ codes, uint8_t* __restrict__ prefix,
                                  const uint8_t* __restrict__ codes16,
                                  const uint8_t* __restrict__ prefix16, int t_mid0, int head) {
    const int t = (int) blockIdx.x;
    const int i = (int) threadIdx.x;
    if (t >= 16 || i >= 32) return;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(codes16 + t * 128);
    uint32_t* dst = reinterpret_cast<uint32_t*>(codes + ((size_t) (t_mid0 + t) * 2 + head) * 128);
    dst[i] = src[i];
    if (i == 0) prefix[(size_t) (t_mid0 + t) * 2 + head] = prefix16[t];
}

}  // namespace

const char* sealkv_validate_params(const SealKVParams& p) {
    if (p.block != 16) return "SealKV B must be 16";
    if (p.sink != 128) return "SealKV sink P must be 128";
    if (p.window < 32) return "SealKV window too small";
    if (p.mean_bits != 4 && p.mean_bits != 8) return "--sealkv-mean-bits must be 4 or 8";
    if (p.seal_dist % p.block) return "--sealkv-seal-dist must be a multiple of 16";
    if (!(p.block + p.spec_max < p.seal_dist)) return "need B + spec_max < seal_dist";
    if (p.seal_dist > p.window - p.block) return "need seal_dist <= window - 16";
    return nullptr;
}

uint64_t sealkv_pool_bytes(int max_ctx, const SealKVParams& p) {
    const int P = p.sink, W = p.window, B = p.block;
    const int max_mid = max_ctx > P ? max_ctx - P : 0;
    const int max_blocks = (max_mid + B - 1) / B;
    const int rec = sealkv_mean_record_bytes(p.mean_bits);
    uint64_t n = 0;
    n += align16((uint64_t) P * 2 * 256 * 2) * 2;       // sink k/v bf16
    n += align16((uint64_t) W * 2 * 256 * 2) * 2;       // window k/v bf16
    n += align16((uint64_t) max_mid * 2 * 128) * 2;     // codes
    n += align16((uint64_t) max_mid * 2) * 2;           // prefix
    n += align16((uint64_t) max_mid * 2 * 2) * 2;       // scales bf16
    n += align16((uint64_t) max_blocks * 2 * rec) * 2;  // means
    n += 16 + 16;                                       // committed, sealed
    n += 256;
    return n;
}

void sealkv_pool_bind(SealKVPool& pool, void* base, int max_ctx, int qsa_layer, const SealKVParams& p) {
    pool = SealKVPool{};
    pool.max_ctx = max_ctx;
    pool.qsa_layer = qsa_layer;
    pool.params = p;
    const int P = p.sink, W = p.window, B = p.block;
    pool.max_mid_tokens = max_ctx > P ? max_ctx - P : 0;
    pool.max_mid_blocks = (pool.max_mid_tokens + B - 1) / B;
    const int rec = sealkv_mean_record_bytes(p.mean_bits);
    uint8_t* c = (uint8_t*) base;
    auto take = [&](uint64_t bytes) {
        void* r = c;
        c += align16(bytes);
        return r;
    };
    pool.sink_k = (uint16_t*) take((uint64_t) P * 2 * 256 * 2);
    pool.sink_v = (uint16_t*) take((uint64_t) P * 2 * 256 * 2);
    pool.win_k = (uint16_t*) take((uint64_t) W * 2 * 256 * 2);
    pool.win_v = (uint16_t*) take((uint64_t) W * 2 * 256 * 2);
    pool.mid_k_codes = (uint8_t*) take((uint64_t) pool.max_mid_tokens * 2 * 128);
    pool.mid_v_codes = (uint8_t*) take((uint64_t) pool.max_mid_tokens * 2 * 128);
    pool.mid_k_prefix = (uint8_t*) take((uint64_t) pool.max_mid_tokens * 2);
    pool.mid_v_prefix = (uint8_t*) take((uint64_t) pool.max_mid_tokens * 2);
    pool.mid_k_scales = (uint16_t*) take((uint64_t) pool.max_mid_tokens * 2 * 2);
    pool.mid_v_scales = (uint16_t*) take((uint64_t) pool.max_mid_tokens * 2 * 2);
    pool.mid_k_means = (uint8_t*) take((uint64_t) pool.max_mid_blocks * 2 * rec);
    pool.mid_v_means = (uint8_t*) take((uint64_t) pool.max_mid_blocks * 2 * rec);
    pool.committed_len = (int32_t*) take(16);
    pool.sealed_end = (int32_t*) take(16);
    pool.host_committed = 0;
    pool.host_sealed = p.sink;
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = false;
        tr->sealed_dirty = false;
    }
}

void sealkv_pool_zero(SealKVPool& pool, void* stream) {
    auto* cs = (cudaStream_t) stream;
    const bool capturing = is_capturing(stream);
    if (!capturing) ensure_scratch(false);
    auto z = [&](void* ptr, uint64_t n) {
        if (ptr && n) cudaMemsetAsync(ptr, 0, n, cs);
    };
    const auto& p = pool.params;
    const int rec = sealkv_mean_record_bytes(p.mean_bits);
    z(pool.sink_k, (uint64_t) p.sink * 2 * 256 * 2);
    z(pool.sink_v, (uint64_t) p.sink * 2 * 256 * 2);
    z(pool.win_k, (uint64_t) p.window * 2 * 256 * 2);
    z(pool.win_v, (uint64_t) p.window * 2 * 256 * 2);
    z(pool.mid_k_codes, (uint64_t) pool.max_mid_tokens * 2 * 128);
    z(pool.mid_v_codes, (uint64_t) pool.max_mid_tokens * 2 * 128);
    z(pool.mid_k_prefix, (uint64_t) pool.max_mid_tokens * 2);
    z(pool.mid_v_prefix, (uint64_t) pool.max_mid_tokens * 2);
    z(pool.mid_k_scales, (uint64_t) pool.max_mid_tokens * 2 * 2);
    z(pool.mid_v_scales, (uint64_t) pool.max_mid_tokens * 2 * 2);
    z(pool.mid_k_means, (uint64_t) pool.max_mid_blocks * 2 * rec);
    z(pool.mid_v_means, (uint64_t) pool.max_mid_blocks * 2 * rec);
    pool.host_committed = 0;
    pool.host_sealed = p.sink;
    set_i32_kernel<<<1, 1, 0, cs>>>(pool.committed_len, 0);
    set_i32_kernel<<<1, 1, 0, cs>>>(pool.sealed_end, p.sink);
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = false;
        tr->sealed_dirty = false;
    }
    check("pool_zero");
}

namespace {
void maybe_dump_sealkv_kv(const SealKVPool& pool, const float* k_rope, const float* v, int pos0, int T,
                          cudaStream_t cs, bool capturing);
}

void sealkv_append_span(SealKVPool& pool, const float* k_rope, const float* v, int pos0, int T,
                        void* stream) {
    if (T <= 0) return;
    auto* cs = (cudaStream_t) stream;
    const bool capturing = is_capturing(stream);
    ensure_scratch(capturing);
    maybe_dump_sealkv_kv(pool, k_rope, v, pos0, T, cs, capturing);
    const int P = pool.params.sink;
    const int W = pool.params.window;
    const int B = pool.params.block;
    const int Delta = pool.params.seal_dist;
    const int win_mask = (W > 0 && (W & (W - 1)) == 0) ? (W - 1) : -1;
    const KvSignMasks masks = get_sign_masks(pool.qsa_layer);

    if (!capturing) {
        PoolTrack* tr = find_track(pool.committed_len);
        if (!tr || tr->sealed_dirty) sealkv_sync_host(pool, stream);
        // If appending all T tokens at once would wrap past sealed_end inside win[pos % W],
        // slice into safe subchunks (112 tokens for W=256, Delta=128, B=16) and seal as we go.
        if (pos0 + T - pool.host_sealed > W) {
            if (pos0 - pool.host_sealed > Delta + B - 1 &&
                pool.host_committed > pool.host_sealed + Delta) {
                sealkv_seal_ready(pool, nullptr, stream);
            }
            const int raw_safe = W - Delta - (B - 1);
            const int safe_sub = (raw_safe >= B) ? ((raw_safe / B) * B) : std::max(1, raw_safe);
            for (int off = 0; off < T; off += safe_sub) {
                const int sub = std::min(safe_sub, T - off);
                rht_append_span_kernel<<<(unsigned) sub, 128, 0, cs>>>(
                    pool.sink_k, pool.sink_v, pool.win_k, pool.win_v,
                    k_rope + (size_t) off * 2 * kHeadDim, v + (size_t) off * 2 * kHeadDim,
                    pos0 + off, P, W, win_mask, masks);
                sealkv_set_committed(pool, pos0 + off + sub, stream);
                sealkv_seal_ready(pool, nullptr, stream);
            }
            check("append_span_subchunk");
            return;
        }
    }

    rht_append_span_kernel<<<(unsigned) T, 128, 0, cs>>>(
        pool.sink_k, pool.sink_v, pool.win_k, pool.win_v, k_rope, v, pos0, P, W, win_mask, masks);
    check("append_span");
}

namespace {
constexpr int kTimingSlots = 5;
constexpr int kTimingPairs = 256;
bool g_timing_on = false;
cudaEvent_t g_timing_start[kTimingSlots][kTimingPairs] = {};
cudaEvent_t g_timing_stop[kTimingSlots][kTimingPairs] = {};
int g_timing_n[kTimingSlots] = {};
double g_timing_ms[kTimingSlots] = {};
int g_timing_calls[kTimingSlots] = {};
bool g_timing_eager = false;

const char* timing_name(int slot) {
    switch (slot) {
        case 0: return "sealkv_append_step";
        case 1: return "sealkv_seal_ready";
        case 2: return "sealkv_rotate_q";
        case 3: return "sealkv_attn_g12_kernel";
        case 4: return "sealkv_unrotate_o";
        default: return "sealkv";
    }
}
}  // namespace

void sealkv_timing_enable() {
    if (g_timing_on) return;
    for (int s = 0; s < kTimingSlots; ++s) {
        for (int i = 0; i < kTimingPairs; ++i) {
            if (cudaEventCreate(&g_timing_start[s][i]) != cudaSuccess ||
                cudaEventCreate(&g_timing_stop[s][i]) != cudaSuccess) {
                std::fprintf(stderr, "sealkv timing: cudaEventCreate failed\n");
                g_timing_on = false;
                return;
            }
        }
    }
    g_timing_on = true;
}
bool sealkv_timing_enabled() { return g_timing_on; }
static bool timing_stream_capturing(void* stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t) stream, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return st == cudaStreamCaptureStatusActive;
}
void sealkv_timing_begin(int slot, void* stream) {
    if (!g_timing_on || slot < 0 || slot >= kTimingSlots) return;
    if (timing_stream_capturing(stream)) return;
    g_timing_eager = true;
    const int i = g_timing_n[slot];
    if (i >= kTimingPairs) return;
    cudaEventRecord(g_timing_start[slot][i], (cudaStream_t) stream);
}
void sealkv_timing_end(int slot, void* stream) {
    if (!g_timing_on || slot < 0 || slot >= kTimingSlots) return;
    if (timing_stream_capturing(stream)) return;
    const int i = g_timing_n[slot];
    if (i >= kTimingPairs) return;
    cudaEventRecord(g_timing_stop[slot][i], (cudaStream_t) stream);
    ++g_timing_n[slot];
}
void sealkv_timing_collect() {
    if (!g_timing_on) return;
    cudaDeviceSynchronize();
    for (int s = 0; s < kTimingSlots; ++s) {
        for (int i = 0; i < g_timing_n[s]; ++i) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, g_timing_start[s][i], g_timing_stop[s][i]) == cudaSuccess) {
                g_timing_ms[s] += (double) ms;
                ++g_timing_calls[s];
            }
        }
        if (g_timing_eager) g_timing_n[s] = 0;
    }
    g_timing_eager = false;
}
void sealkv_timing_report() {
    if (!g_timing_on) return;
    std::fprintf(stderr, "sealkv timing:\n");
    for (int s = 0; s < kTimingSlots; ++s) {
        const double per = g_timing_calls[s] ? g_timing_ms[s] / (double) g_timing_calls[s] : 0.0;
        std::fprintf(stderr, "  %-24s calls=%d total=%.3f ms mean=%.4f ms\n", timing_name(s),
                     g_timing_calls[s], g_timing_ms[s], per);
    }
}

namespace {
// Optional diagnostic dump of post-RoPE K/V rows. Off unless STRATA_DUMP_SEALKV_KV is set.
// Record: magic "SKV1", int32 layer, pos0, T, then K and V as float [T, 2, 256].
void maybe_dump_sealkv_kv(const SealKVPool& pool, const float* k_rope, const float* v, int pos0, int T,
                          cudaStream_t cs, bool capturing) {
    const char* path = std::getenv("STRATA_DUMP_SEALKV_KV");
    if (!path || !*path || capturing || T <= 0 || !k_rope || !v) return;
    int cap = 4096;
    if (const char* c = std::getenv("STRATA_DUMP_SEALKV_KV_TOKENS")) {
        const int n = std::atoi(c);
        if (n > 0) cap = n;
    }
    if (pos0 >= cap) return;
    if (pos0 + T > cap) T = cap - pos0;
    if (T <= 0) return;
    cudaStreamSynchronize(cs);
    const size_t n = (size_t) T * 2 * 256;
    std::vector<float> hk(n), hv(n);
    if (cudaMemcpy(hk.data(), k_rope, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hv.data(), v, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    FILE* f = std::fopen(path, "ab");
    if (!f) return;
    const char magic[4] = {'S', 'K', 'V', '1'};
    const int32_t layer = pool.qsa_layer;
    const int32_t p0 = pos0;
    const int32_t tt = T;
    std::fwrite(magic, 1, 4, f);
    std::fwrite(&layer, 4, 1, f);
    std::fwrite(&p0, 4, 1, f);
    std::fwrite(&tt, 4, 1, f);
    std::fwrite(hk.data(), 4, n, f);
    std::fwrite(hv.data(), 4, n, f);
    std::fclose(f);
}
}  // namespace

void sealkv_append_step(SealKVPool& pool, const float* k_rope, const float* v, const int32_t* step,
                        void* stream) {
    sealkv_timing_begin(kSealKvTimeAppend, stream);
    auto* cs = (cudaStream_t) stream;
    const bool capturing = is_capturing(stream);
    ensure_scratch(capturing);
    if (!capturing && std::getenv("STRATA_DUMP_SEALKV_KV")) {
        int32_t pos = 0;
        if (step) cudaMemcpy(&pos, step + kStepPos, 4, cudaMemcpyDeviceToHost);
        maybe_dump_sealkv_kv(pool, k_rope, v, pos, 1, cs, capturing);
    }
    const int P = pool.params.sink;
    const int W = pool.params.window;
    const int win_mask = (W > 0 && (W & (W - 1)) == 0) ? (W - 1) : -1;
    const KvSignMasks masks = get_sign_masks(pool.qsa_layer);
    rht_append_step_kernel<<<1, 128, 0, cs>>>(pool.sink_k, pool.sink_v, pool.win_k, pool.win_v,
                                              k_rope, v, step, P, W, win_mask, pool.committed_len,
                                              masks);
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = true;
    }
    check("append_step");
    sealkv_timing_end(kSealKvTimeAppend, stream);
}

void sealkv_set_committed(SealKVPool& pool, int committed_len, void* stream) {
    pool.host_committed = committed_len;
    set_i32_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(pool.committed_len, committed_len);
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = false;
    }
    check("set_committed");
}

void sealkv_note_committed(SealKVPool& pool, int committed_len) {
    pool.host_committed = committed_len;
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = false;
    }
}

void sealkv_rewind(SealKVPool& pool, int committed_len, void* stream) {
    const int P = pool.params.sink;
    const int B = pool.params.block;
    const int Delta = pool.params.seal_dist;
    int sealed = P;
    if (committed_len > P && B > 0) {
        const int raw = committed_len - Delta;
        if (raw > P) sealed = P + ((raw - P) / B) * B;
    }
    if (sealed > committed_len) sealed = P;
    pool.host_committed = committed_len;
    pool.host_sealed = sealed;
    auto* cs = (cudaStream_t) stream;
    set_i32_kernel<<<1, 1, 0, cs>>>(pool.committed_len, committed_len);
    set_i32_kernel<<<1, 1, 0, cs>>>(pool.sealed_end, sealed);
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = false;
        tr->sealed_dirty = false;
    }
    check("rewind");
}

void sealkv_rollback(SealKVPool& pool, int pos, void* stream) {
    PoolTrack* tr = find_track(pool.committed_len);
    if (tr && !tr->sealed_dirty && pos < pool.host_sealed) {
        std::fprintf(stderr,
                     "sealkv: rollback pos %d < sealed_end %d; caller must restore snapshot or re-prefill\n",
                     pos, pool.host_sealed);
    }
    pool.host_committed = pos;
    set_i32_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(pool.committed_len, pos);
    if (PoolTrack* tr2 = find_or_create_track(pool.committed_len)) {
        tr2->committed_dirty = false;
    }
    check("rollback");
}

namespace {
constexpr int kBmsLogCap = 256;
struct BmsOutlier {
    int layer, pos, kv, head, clip, n_u;
    float max_abs, m, rel_err;
};
BmsOutlier* g_bms_log = nullptr;
int* g_bms_log_n = nullptr;
int g_bms_log_printed = 0;
int g_bms_log_seen = 0;
bool g_bms_log_on = false;
bool g_bms_log_checked = false;

bool bms_log_enabled() {
    if (!g_bms_log_checked) {
        g_bms_log_checked = true;
        const char* v = std::getenv("STRATA_SEALKV_BMS_LOG");
        g_bms_log_on = v != nullptr && v[0] == '1';
    }
    return g_bms_log_on;
}

bool ensure_bms_log(bool capturing) {
    if (!bms_log_enabled()) return false;
    if (g_bms_log && g_bms_log_n) return true;
    if (capturing) return false;
    if (cudaMalloc(&g_bms_log, sizeof(BmsOutlier) * kBmsLogCap) != cudaSuccess) return false;
    if (cudaMalloc(&g_bms_log_n, sizeof(int) * 2) != cudaSuccess) return false;
    cudaMemset(g_bms_log_n, 0, sizeof(int) * 2);
    return true;
}

__global__ void bms_outlier_scan_kernel(const uint16_t* win_k, const uint16_t* win_v, const uint8_t* k_means,
                                        const uint8_t* v_means, const int32_t* sealed_base_dev, int sealed_base_host,
                                        const int32_t* go, int n_blk, int layer, int P, int W, int win_mask,
                                        int mean_bits, int rec_bytes, BmsOutlier* out, int* out_n, int cap) {
    if (go && !*go) return;
    const int grp = (int) blockIdx.x;
    if (grp >= n_blk * 4) return;
    const int b_idx = grp >> 2;
    const int kv = (grp >> 1) & 1;
    const int h = grp & 1;
    const int d = (int) threadIdx.x;
    const int t0 = (sealed_base_dev ? __ldg(sealed_base_dev) : sealed_base_host) + (b_idx << 4);
    const int block_id = (t0 - P) >> 4;
    const uint16_t* win = kv ? win_v : win_k;
    const uint8_t* rec = (kv ? v_means : k_means) + ((size_t) block_id * 2 + h) * rec_bytes;
    float xmax = 0.f;
    float sum = 0.f;
    for (int t = 0; t < 16; ++t) {
        const int pos = t0 + t;
        const int slot = (win_mask >= 0) ? (pos & win_mask) : (pos % W);
        const float val = bf16_to_f32(__ldg(&win[((size_t) slot * 2 + h) * kHeadDim + d]));
        sum += val;
        xmax = fmaxf(xmax, fabsf(val));
    }
    const float mu = sum * (1.0f / 16.0f);
    const float m = bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rec)));
    int u = 0;
    float muhat = 0.f;
    if (mean_bits == 8) {
        u = rec[4 + d];
        muhat = m * ((float) u - 128.f) / 128.f;
    } else {
        const uint8_t b = rec[4 + (d >> 1)];
        u = (d & 1) ? (b >> 4) : (b & 0xF);
        muhat = m * ((float) u - 8.f) / 8.f;
    }
    const float rel = m > 1e-6f ? fabsf(mu - muhat) / m : 0.f;
    __shared__ float s_max[256];
    __shared__ int s_clip[256];
    __shared__ float s_rel[256];
    s_max[d] = xmax;
    s_clip[d] = (mean_bits == 8) ? ((u == 0 || u == 255) ? 1 : 0) : ((u == 0 || u == 15) ? 1 : 0);
    s_rel[d] = rel;
    __syncthreads();
    if (d == 0) {
        float mx = 0.f, rel = 0.f;
        int clip = 0;
        for (int i = 0; i < 256; ++i) {
            mx = fmaxf(mx, s_max[i]);
            clip += s_clip[i];
            rel = fmaxf(rel, s_rel[i]);
        }
        const float clip_frac = (float) clip / 256.f;
        // m > 1 is common on real K/V, so it is counted separately and does not fill the outlier ring.
        if (m > 1.0f) atomicAdd(out_n + 1, 1);
        if (mx > 15.0f || clip_frac > 0.05f || rel > 0.02f || m > 8.0f) {
            const int slot = atomicAdd(out_n, 1);
            if (slot < cap) {
                out[slot] = BmsOutlier{layer, t0, kv, h, clip, 256, mx, m, rel};
            }
        }
    }
}

void bms_log_after(const SealKVPool& pool, int t0, int n_blk, const int32_t* sealed_dev, const int32_t* go,
                   void* stream, bool capturing) {
    if (!ensure_bms_log(capturing)) return;
    const int W = pool.params.window;
    const int win_mask = (W > 0 && (W & (W - 1)) == 0) ? (W - 1) : -1;
    const int rec = sealkv_mean_record_bytes(pool.params.mean_bits);
    bms_outlier_scan_kernel<<<(unsigned) (n_blk * 4), 256, 0, (cudaStream_t) stream>>>(
        pool.win_k, pool.win_v, pool.mid_k_means, pool.mid_v_means, sealed_dev, t0, go, n_blk, pool.qsa_layer,
        pool.params.sink, W, win_mask, pool.params.mean_bits, rec, g_bms_log, g_bms_log_n, kBmsLogCap);
}
}  // namespace

void sealkv_bms_log_drain() {
    if (!bms_log_enabled() || !g_bms_log_n) return;
    int counts[2] = {0, 0};
    if (cudaMemcpy(counts, g_bms_log_n, sizeof(counts), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    const int n = counts[0];
    static int last_m_gt_1 = 0;
    if (n <= g_bms_log_seen && counts[1] == last_m_gt_1) return;
    last_m_gt_1 = counts[1];
    const int take = std::min(n, kBmsLogCap);
    std::vector<BmsOutlier> host((size_t) take);
    cudaMemcpy(host.data(), g_bms_log, sizeof(BmsOutlier) * (size_t) take, cudaMemcpyDeviceToHost);
    for (int i = g_bms_log_seen; i < take && g_bms_log_printed < 64; ++i) {
        const BmsOutlier& o = host[(size_t) i];
        std::fprintf(stderr,
                     "sealkv bms outlier: layer=%d pos_start=%d kv=%d head=%d max_abs=%.4g m=%.4g rel_err=%.4g clip=%d/%d\n",
                     o.layer, o.pos, o.kv, o.head, o.max_abs, o.m, o.rel_err, o.clip, o.n_u);
        ++g_bms_log_printed;
    }
    g_bms_log_seen = n;
    std::fprintf(stderr, "sealkv bms outlier summary: seen=%d printed=%d cap=%d m_gt_1=%d\n", n, g_bms_log_printed,
                 kBmsLogCap, counts[1]);
}

void sealkv_seal_ready(SealKVPool& pool, void* workspace, void* stream) {
    struct SealHostTimer {
        double t0;
        bool on;
        SealHostTimer() : t0(strata::decode_profile::enabled() ? strata::decode_profile::now_ms() : 0.0),
                          on(strata::decode_profile::enabled()) {}
        ~SealHostTimer() {
            if (on) strata::decode_profile::add_seal(strata::decode_profile::now_ms() - t0);
        }
    } seal_host_timer;
    sealkv_timing_begin(kSealKvTimeSeal, stream);
    auto* cs = (cudaStream_t) stream;
    const bool capturing = is_capturing(stream);
    DeviceScratch& sc = ensure_scratch(capturing);
    if (!sc.cb_inited || !sc.tb) {
        sealkv_timing_end(kSealKvTimeSeal, stream);
        return;
    }

    const int P = pool.params.sink;
    const int W = pool.params.window;
    const int B = pool.params.block;
    const int Delta = pool.params.seal_dist;
    const int rec_bytes = sealkv_mean_record_bytes(pool.params.mean_bits);
    if ((rec_bytes & 3) != 0) {
        std::fprintf(stderr, "sealkv: mean_record_bytes (%d) must be a multiple of 4\n", rec_bytes);
        std::exit(1);
    }
    const int win_mask = (W > 0 && (W & (W - 1)) == 0) ? (W - 1) : -1;
    const float cb_std = sealkv::codebook_std();

    if (capturing) {
        if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
            tr->committed_dirty = true;
            tr->sealed_dirty = true;
        }
        const int max_attempts = std::max(1, (pool.params.spec_max + 1 + B - 1) / B);
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            seal_decide_kernel<<<1, 1, 0, cs>>>(pool.committed_len, pool.sealed_end, B, Delta, sc.go);
            bms_seal_batch_kernel<<<4, 256, 0, cs>>>(
                pool.win_k, pool.win_v, pool.mid_k_scales, pool.mid_v_scales, pool.mid_k_means,
                pool.mid_v_means, sc.z, pool.sealed_end, 0, sc.go, P, W, win_mask,
                pool.params.mean_bits, rec_bytes, cb_std);
            bms_log_after(pool, 0, 1, pool.sealed_end, sc.go, stream, true);
            viterbi_fwd_batch_kernel<<<kVecsPerBlock, kVNT, 0, cs>>>(sc.z, sc.tb, sc.best, sc.go,
                                                                     kVecsPerBlock);
            viterbi_walk_pack_batch_kernel<<<kVecsPerBlock / 32, 32, 0, cs>>>(
                sc.tb, sc.best, pool.mid_k_codes, pool.mid_v_codes, pool.mid_k_prefix,
                pool.mid_v_prefix, pool.sealed_end, 0, sc.go, P, kVecsPerBlock);
            seal_bump_kernel<<<1, 1, 0, cs>>>(pool.sealed_end, sc.go, B);
        }
        check("seal_ready_capture");
        sealkv_timing_end(kSealKvTimeSeal, stream);
        return;
    }

    PoolTrack* tr = find_track(pool.committed_len);
    if (!tr || tr->committed_dirty || tr->sealed_dirty) {
        sealkv_sync_host(pool, stream);
        tr = find_track(pool.committed_len);
    }

    const int avail = (pool.host_committed - Delta) - pool.host_sealed;
    if (avail < B) return;
    int ready_blocks = avail / B;
    bool sealed_any = false;

    while (ready_blocks > 0) {
        const int t0 = pool.host_sealed;
        if (workspace == nullptr) {
            const int n_blk = std::min(ready_blocks, kMaxSealBatchBlocks);
            if (t0 < P || (t0 - P) + n_blk * B > pool.max_mid_tokens) {
                std::fprintf(stderr, "sealkv: seal range [%d, %d) exceeds max_mid_tokens %d\n",
                             t0 - P, (t0 - P) + n_blk * B, pool.max_mid_tokens);
                break;
            }
            const int num_vecs = n_blk * kVecsPerBlock;
            bms_seal_batch_kernel<<<(unsigned) (n_blk * 4), 256, 0, cs>>>(
                pool.win_k, pool.win_v, pool.mid_k_scales, pool.mid_v_scales, pool.mid_k_means,
                pool.mid_v_means, sc.z, nullptr, t0, nullptr, P, W, win_mask, pool.params.mean_bits,
                rec_bytes, cb_std);
            bms_log_after(pool, t0, n_blk, nullptr, nullptr, stream, false);
            viterbi_fwd_batch_kernel<<<(unsigned) num_vecs, kVNT, 0, cs>>>(sc.z, sc.tb, sc.best,
                                                                           nullptr, num_vecs);
            viterbi_walk_pack_batch_kernel<<<(unsigned) ((num_vecs + 31) / 32), 32, 0, cs>>>(
                sc.tb, sc.best, pool.mid_k_codes, pool.mid_v_codes, pool.mid_k_prefix,
                pool.mid_v_prefix, nullptr, t0, nullptr, P, num_vecs);
            pool.host_sealed += n_blk * B;
            ready_blocks -= n_blk;
            sealed_any = true;
        } else {
            // Safe path for caller-supplied workspace (may be sized for only 16 vectors).
            if (t0 < P || (t0 - P) + B > pool.max_mid_tokens) {
                std::fprintf(stderr, "sealkv: seal range [%d, %d) exceeds max_mid_tokens %d\n",
                             t0 - P, (t0 - P) + B, pool.max_mid_tokens);
                break;
            }
            const int t_mid0 = t0 - P;
            bms_seal_batch_kernel<<<4, 256, 0, cs>>>(
                pool.win_k, pool.win_v, pool.mid_k_scales, pool.mid_v_scales, pool.mid_k_means,
                pool.mid_v_means, sc.z, nullptr, t0, nullptr, P, W, win_mask, pool.params.mean_bits,
                rec_bytes, cb_std);
            bms_log_after(pool, t0, 1, nullptr, nullptr, stream, false);
            for (int grp = 0; grp < 4; ++grp) {
                const int kv = grp >> 1;
                const int h = grp & 1;
                sealkv::encode_trellis_batch(sc.z + (size_t) grp * 16 * kHeadDim, 16, sc.codes16,
                                             sc.pref16, workspace, stream);
                scatter_16_kernel<<<16, 32, 0, cs>>>(
                    kv ? pool.mid_v_codes : pool.mid_k_codes,
                    kv ? pool.mid_v_prefix : pool.mid_k_prefix, sc.codes16, sc.pref16, t_mid0, h);
            }
            pool.host_sealed += B;
            ready_blocks -= 1;
            sealed_any = true;
        }
    }

    if (sealed_any) {
        set_i32_kernel<<<1, 1, 0, cs>>>(pool.sealed_end, pool.host_sealed);
    }
    if (tr) tr->sealed_dirty = false;
    check("seal_ready");
    sealkv_timing_end(kSealKvTimeSeal, stream);
}

void sealkv_rotate_q(float* q, int n_q_heads, int qsa_layer, void* stream) {
    sealkv_timing_begin(kSealKvTimeRotateQ, stream);
    sealkv::rht256_q_cuda(q, q, n_q_heads, qsa_layer, false, stream);
    sealkv_timing_end(kSealKvTimeRotateQ, stream);
}

void sealkv_unrotate_o(float* o, int n_q_heads, int qsa_layer, void* stream) {
    sealkv_timing_begin(kSealKvTimeUnrotate, stream);
    sealkv::rht256_o_cuda(o, o, n_q_heads, qsa_layer, stream);
    sealkv_timing_end(kSealKvTimeUnrotate, stream);
}

void sealkv_invalidate_host(SealKVPool& pool) {
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = true;
        tr->sealed_dirty = true;
    }
}

void sealkv_sync_host(SealKVPool& pool, void* stream) {
    auto* cs = (cudaStream_t) stream;
    if (pool.committed_len) {
        strata::decode_profile::memcpy_async();
        cudaMemcpyAsync(&pool.host_committed, pool.committed_len, 4, cudaMemcpyDeviceToHost, cs);
    }
    if (pool.sealed_end) {
        strata::decode_profile::memcpy_async();
        cudaMemcpyAsync(&pool.host_sealed, pool.sealed_end, 4, cudaMemcpyDeviceToHost, cs);
    }
    strata::decode_profile::sync("sealkv_sync_host");
    cudaStreamSynchronize(cs);
    if (PoolTrack* tr = find_or_create_track(pool.committed_len)) {
        tr->committed_dirty = false;
        tr->sealed_dirty = false;
    }
}

}  // namespace strata::kernels