// Optimized fused QSA sparse attention over SealKV K4V4 pools.
// sm_86 (RTX 30), sm_89 (RTX 40) and sm_120 (RTX 50):
// - 8 KiB FP16 trellis LUT cooperatively loaded from global L2 into __shared__ memory
// - 1 warp = 32 lanes x 8 dims; lane-transposed [8][32] smem layout (zero bank conflicts)
// - 128 B trellis codes loaded as coalesced uint32_t + __shfl_up_sync sliding 12-bit window
// - BF16 sink/window loaded via coalesced uint4; MeanRecord loaded via coalesced uint32_t
// - 4 warps decode 4 tokens in parallel and share KV across all 12 Q-heads (GQA=12)
// - True BMS factorization (qk_mean cached per block j, block_alpha flushed once per block)
// - Split-KV fills the device SM count (RTX 5090: 170 SMs, up to 85 splits)
#include "strata/kernels/kv_sealkv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "kv_sealkv_codebook.inc"

static_assert(sizeof(kSealKVCodebookF16) == 4096u * sizeof(uint16_t),
              "kSealKVCodebookF16 must contain exactly 4096 FP16 entries");

namespace strata::kernels {
namespace {

constexpr int kHeadDim = 256;
constexpr int kElPerLane = 8;          // 256 / 32
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;  // 128
constexpr int kTileT = 4;              // 1 token decoded per warp per iteration
constexpr int kQPerWarp = 3;           // 4 warps * 3 = 12 Q-heads per KV-head
constexpr int kGqaFast = 12;           // Edge0-145B/120B: 24 Q-heads / 2 KV-heads
constexpr int kMaxSplits = 128;  // RTX 5090 uses up to 85 splits (170 SMs / 2)
constexpr int kMaxDevs = 64;
constexpr float kAttnScale = 0.0625f;  // rsqrtf(256.f), exact in IEEE 754 FP32

// Exact shared memory footprint: 8192 + 1024 + 1024 + 4096 + 4096 = 18432 B (18.0 KiB).
// Fits the 48 KiB static smem/block limit on sm_86, sm_89 and sm_120. Ampere and Ada
// have 100 KiB shared memory per SM (99 KiB per block), so 5 blocks/SM still fit.
struct __align__(16) SmemLayout {
    uint16_t lut[4096];                    // 8192 B
    float mu_k[kElPerLane][32];            // 1024 B (bank-conflict-free: [k][lane])
    float mu_v[kElPerLane][32];            // 1024 B
    float k_tile[kTileT][kElPerLane][32];  // 4096 B
    float v_tile[kTileT][kElPerLane][32];  // 4096 B
};

// Per-device read-only global LUT (hot in 64 MiB L2) and reusable Split-KV scratch.
uint16_t* g_lut_dev[kMaxDevs] = {};
float* g_part_buf[kMaxDevs] = {};
size_t g_part_cap[kMaxDevs] = {};

int current_dev_idx() {
    int dev = 0;
    cudaGetDevice(&dev);
    return (dev >= 0 && dev < kMaxDevs) ? dev : 0;
}

// SM count is fixed for the process. Query it before CUDA graph capture so
// num_splits stays a launch-time constant. The count comes from the card:
// RTX 3060 28, RTX 4080 76, RTX 4090 128, RTX 5080 84, RTX 5090 170.
int g_sm_count[kMaxDevs] = {};

int device_sm_count(int di) {
    if (di >= 0 && di < kMaxDevs && g_sm_count[di] > 0) return g_sm_count[di];
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    int sm = 0;
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) sm = prop.multiProcessorCount;
    if (sm <= 0) return 0;
    if (di >= 0 && di < kMaxDevs) g_sm_count[di] = sm;
    return sm;
}

// Same fill rule as the RTX 5080 kernel: one block per SM when n_q is small.
// max_splits = sm/2 because the unsplit grid already has n_head_kv = 2 blocks per query.
int sealkv_num_splits(int n_q, int n_head_kv, int sm) {
    if (n_q <= 0 || n_head_kv <= 0 || sm <= 0) return 1;
    const int total_kv_q = n_q * n_head_kv;
    int max_splits = sm / 2;
    if (max_splits > kMaxSplits) max_splits = kMaxSplits;
    if (max_splits < 2 || total_kv_q >= max_splits) return 1;
    int num_splits = (sm + total_kv_q - 1) / total_kv_q;
    if (num_splits > max_splits) num_splits = max_splits;
    if (num_splits < 2) num_splits = 1;
    return num_splits;
}

bool ensure_lut_dev(int di, bool capturing) {
    if (g_lut_dev[di] != nullptr) return true;
    if (capturing) {
        std::fprintf(stderr, "qsa_sealkv_k4v4_attn: LUT not initialized before CUDA graph capture\n");
        return false;
    }
    uint16_t* ptr = nullptr;
    cudaError_t e = cudaMalloc(&ptr, sizeof(kSealKVCodebookF16));
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_sealkv_k4v4_attn: LUT cudaMalloc: %s\n", cudaGetErrorString(e));
        return false;
    }
    e = cudaMemcpy(ptr, kSealKVCodebookF16, sizeof(kSealKVCodebookF16), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        cudaFree(ptr);
        std::fprintf(stderr, "qsa_sealkv_k4v4_attn: LUT cudaMemcpy: %s\n", cudaGetErrorString(e));
        return false;
    }
    g_lut_dev[di] = ptr;
    return true;
}

bool ensure_split_buf(int di, size_t need_bytes, bool capturing) {
    if (g_part_cap[di] >= need_bytes) return true;
    if (capturing) return false;  // caller cleanly falls back to num_splits = 1
    // Cover all n_q <= 20 split launches without reallocating. 128 splits covers RTX 5090.
    constexpr size_t kMinSplitBytes = (size_t) kMaxSplits * 24u * 260u * sizeof(float);
    const size_t alloc_bytes = std::max(need_bytes, kMinSplitBytes);
    if (g_part_buf[di] != nullptr) {
        cudaFree(g_part_buf[di]);
        g_part_buf[di] = nullptr;
        g_part_cap[di] = 0;
    }
    float* ptr = nullptr;
    const cudaError_t e = cudaMalloc(&ptr, alloc_bytes);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_sealkv_k4v4_attn: split scratch cudaMalloc: %s\n", cudaGetErrorString(e));
        return false;
    }
    g_part_buf[di] = ptr;
    g_part_cap[di] = alloc_bytes;
    return true;
}

__device__ __forceinline__ float bf16f(uint16_t x) {
    return __uint_as_float((uint32_t) x << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void load_lut_smem(const uint16_t* __restrict__ lut_dev,
                                              uint16_t* __restrict__ s_lut) {
    const int tid = (int) threadIdx.x;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(lut_dev);
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(s_lut);
    // 8192 B = 512 uint4 -> 4 coalesced uint4 loads per thread for 128 threads.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst4[tid + i * kThreads] = __ldg(&src4[tid + i * kThreads]);
    }
}

__device__ __forceinline__ void load_q_row(const float* __restrict__ qrow, int lane, float out[kElPerLane]) {
    const float4* src4 = reinterpret_cast<const float4*>(qrow);
    const float4 v0 = __ldg(&src4[lane * 2]);
    const float4 v1 = __ldg(&src4[lane * 2 + 1]);
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __forceinline__ void store_f32_row(float* __restrict__ dst, int lane,
                                              const float v[kElPerLane], float scale) {
    float4* dst4 = reinterpret_cast<float4*>(dst);
    dst4[lane * 2] = make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
    dst4[lane * 2 + 1] = make_float4(v[4] * scale, v[5] * scale, v[6] * scale, v[7] * scale);
}

__device__ __forceinline__ void store_f32_row_unscaled(float* __restrict__ dst, int lane,
                                                       const float v[kElPerLane]) {
    float4* dst4 = reinterpret_cast<float4*>(dst);
    dst4[lane * 2] = make_float4(v[0], v[1], v[2], v[3]);
    dst4[lane * 2 + 1] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void load_bf16_vec_warp(const uint16_t* __restrict__ ptr, int lane,
                                                   float out[kElPerLane]) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr) + lane);
    __nv_bfloat162 b0, b1, b2, b3;
    std::memcpy(&b0, &raw.x, sizeof(b0));
    std::memcpy(&b1, &raw.y, sizeof(b1));
    std::memcpy(&b2, &raw.z, sizeof(b2));
    std::memcpy(&b3, &raw.w, sizeof(b3));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

// Bit-exact match with kv_sealkv_codec.cu:
// Extended 258-nibble stream is [prefix_lo, prefix_hi, codes[0]_lo, codes[0]_hi, ...].
// State at dim d is big-endian (ext[d] << 8) | (ext[d+1] << 4) | ext[d+2].
__device__ __forceinline__ void decode_trellis_warp(const uint8_t* __restrict__ codes, uint8_t prefix,
                                                    float scale, const uint16_t* __restrict__ s_lut,
                                                    int lane, float out[kElPerLane]) {
    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(codes) + lane);
    const uint32_t w_prev = __shfl_up_sync(0xffffffffu, w, 1);
    const uint32_t prev_byte = (lane == 0) ? (uint32_t) prefix : (w_prev >> 24);
    uint32_t st = ((prev_byte & 0xFu) << 4) | (prev_byte >> 4);
    uint32_t ww = w;
    uint16_t hv[kElPerLane];
#pragma unroll
    for (int k = 0; k < kElPerLane; ++k) {
        st = ((st << 4) | (ww & 0xFu)) & 0xFFFu;
        ww >>= 4;
        hv[k] = s_lut[st];
    }
#pragma unroll
    for (int k = 0; k < kElPerLane; ++k) {
        out[k] = __half2float(__ushort_as_half(hv[k])) * scale;
    }
}

// Requires rec to be 4-byte aligned (guaranteed when base is align16 and rec_bytes % 4 == 0).
__device__ __forceinline__ void load_mean_warp(const uint8_t* __restrict__ rec, int mean_bits, int lane,
                                               float out[kElPerLane]) {
    const float m = bf16f(__ldg(reinterpret_cast<const uint16_t*>(rec)));
    const uint32_t* __restrict__ u32 = reinterpret_cast<const uint32_t*>(rec + 4);
    if (mean_bits == 8) {
        const float scale = m * (1.0f / 128.0f);
        const uint32_t p0 = __ldg(u32 + lane * 2);
        const uint32_t p1 = __ldg(u32 + lane * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k] = ((float) ((p0 >> (8 * k)) & 0xFFu) - 128.0f) * scale;
            out[k + 4] = ((float) ((p1 >> (8 * k)) & 0xFFu) - 128.0f) * scale;
        }
    } else {
        const float scale = m * (1.0f / 8.0f);
        const uint32_t p = __ldg(u32 + lane);
#pragma unroll
        for (int k = 0; k < kElPerLane; ++k) {
            out[k] = ((float) ((p >> (4 * k)) & 0xFu) - 8.0f) * scale;
        }
    }
}

__device__ __forceinline__ void load_mean_warp_to_smem(const uint8_t* __restrict__ rec, int mean_bits,
                                                       int lane, float dst[kElPerLane][32]) {
    float tmp[kElPerLane];
    load_mean_warp(rec, mean_bits, lane, tmp);
#pragma unroll
    for (int k = 0; k < kElPerLane; ++k) dst[k][lane] = tmp[k];
}

__device__ __forceinline__ float dot_smem_warp(const float q[kElPerLane],
                                               const float vec[kElPerLane][32], int lane) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < kElPerLane; ++k) acc = fmaf(q[k], vec[k][lane], acc);
    return warp_sum(acc);
}

// Fast path for Edge0-145B / 120B (n_head_kv = 2, n_head = 24, GQA group = 12).
// Grid: (n_head_kv = 2, n_q, num_splits). Block: 128 threads (4 warps x 3 Q-heads).
template <bool USE_SPLIT>
__global__ __launch_bounds__(kThreads, 4)
void sealkv_attn_g12_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ sink_k,
    const uint16_t* __restrict__ sink_v, const uint16_t* __restrict__ win_k,
    const uint16_t* __restrict__ win_v, const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ v_codes, const uint8_t* __restrict__ k_pref,
    const uint8_t* __restrict__ v_pref, const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales, const uint8_t* __restrict__ k_means,
    const uint8_t* __restrict__ v_means, const uint16_t* __restrict__ lut_dev,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap, int n_head,
    int P, int W, int win_mask, int mean_bits, int rec_bytes,
    const int32_t* __restrict__ committed_len, const int32_t* __restrict__ sealed_end,
    int num_splits, float* __restrict__ attn, float* __restrict__ part_o,
    float* __restrict__ part_m, float* __restrict__ part_l) {
    const int h = (int) blockIdx.x;  // 0..1
    const int qi = (int) blockIdx.y;
    const int split_idx = USE_SPLIT ? (int) blockIdx.z : 0;
    const int lane = (int) threadIdx.x & 31;
    const int warp_id = (int) threadIdx.x >> 5;

    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int width = __ldg(&st[kStepWidth]);
    const int n_kv = __ldg(&st[kStepNKv]);
    const int N = committed_len ? __ldg(committed_len) : n_kv;
    const int sealed = sealed_end ? __ldg(sealed_end) : P;
    const int p = P < N ? P : N;
    int nsel = width < cap ? width : cap;
    if (nsel < 0) nsel = 0;

    int split_lo = 0;
    int split_hi = nsel;
    if (USE_SPLIT) {
        // Align split boundaries to 16-token BMS blocks (and kTileT = 4) for zero duplicate MeanRecord loads.
        const int n_bms = (nsel + 15) >> 4;
        const int base_bms = n_bms / num_splits;
        const int rem_bms = n_bms % num_splits;
        const int start_bms = split_idx * base_bms + (split_idx < rem_bms ? split_idx : rem_bms);
        const int count_bms = base_bms + (split_idx < rem_bms ? 1 : 0);
        split_lo = start_bms << 4;
        split_hi = (start_bms + count_bms) << 4;
        if (split_hi > nsel) split_hi = nsel;
    }

    if (split_lo >= split_hi) {
        if (USE_SPLIT) {
            const float z[kElPerLane] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < kQPerWarp; ++g) {
                const int qh = h * kGqaFast + warp_id * kQPerWarp + g;
                const size_t ml_idx = ((size_t) qi * n_head + qh) * num_splits + split_idx;
                store_f32_row_unscaled(part_o + ml_idx * kHeadDim, lane, z);
                if (lane == 0) {
                    part_m[ml_idx] = -FLT_MAX;
                    part_l[ml_idx] = 0.f;
                }
            }
        } else {
            const float z[kElPerLane] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < kQPerWarp; ++g) {
                const int qh = h * kGqaFast + warp_id * kQPerWarp + g;
                store_f32_row_unscaled(attn + ((size_t) qi * n_head + qh) * kHeadDim, lane, z);
            }
        }
        return;
    }

    __shared__ SmemLayout sm;
    load_lut_smem(lut_dev, sm.lut);

    float q_reg[kQPerWarp][kElPerLane];
    float o_reg[kQPerWarp][kElPerLane];
    float m_run[kQPerWarp];
    float l_run[kQPerWarp];
    float ba[kQPerWarp];
    float qk_mean[kQPerWarp];

#pragma unroll
    for (int g = 0; g < kQPerWarp; ++g) {
        const int qh = h * kGqaFast + warp_id * kQPerWarp + g;
        load_q_row(q + ((size_t) qi * n_head + qh) * kHeadDim, lane, q_reg[g]);
#pragma unroll
        for (int k = 0; k < kElPerLane; ++k) o_reg[g][k] = 0.f;
        m_run[g] = -FLT_MAX;
        l_run[g] = 0.f;
        ba[g] = 0.f;
        qk_mean[g] = 0.f;
    }

    // Ensure s_lut is fully visible across all 4 warps before decode loop.
    __syncthreads();

    int cached_j = -1;
    const int32_t* ids_row = ids + (size_t) qi * cap;

    for (int base = split_lo; base < split_hi; base += kTileT) {
        // Uniform classification across all 128 threads via L1-broadcast __ldg (no barrier needed).
        int t_arr[kTileT];
        int j_arr[kTileT];
        int first_mid_j = -1;
        bool uniform_mid = true;

#pragma unroll
        for (int u = 0; u < kTileT; ++u) {
            const int ii = base + u;
            int tu = -1;
            int ju = -2;  // -2 skip, -1 full KV (sink/win), >=0 mid BMS block
            if (ii < split_hi) {
                tu = __ldg(&ids_row[ii]);
                if (tu >= 0 && tu < n_kv) {
                    if (tu < p || tu >= sealed || tu < P) {
                        ju = -1;
                    } else {
                        ju = (tu - P) >> 4;
                        if (first_mid_j < 0) first_mid_j = ju;
                        else if (ju != first_mid_j) uniform_mid = false;
                    }
                } else {
                    tu = -1;
                }
            }
            t_arr[u] = tu;
            j_arr[u] = ju;
        }

        const bool need_mu_load = (first_mid_j >= 0 && uniform_mid && first_mid_j != cached_j);
        if (need_mu_load && cached_j >= 0) {
            // Flush prior BMS block's V-mean contribution once before sm.mu_v is overwritten.
#pragma unroll
            for (int g = 0; g < kQPerWarp; ++g) {
                if (ba[g] != 0.f) {
                    const float b = ba[g];
#pragma unroll
                    for (int k = 0; k < kElPerLane; ++k) o_reg[g][k] += b * sm.mu_v[k][lane];
                    ba[g] = 0.f;
                }
            }
        }

        // Protect previous tile's k_tile/v_tile (and old mu_v on flush) before overwriting.
        if (base > split_lo) __syncthreads();

        // Decode phase: Warp 0/1 also load new BMS means concurrently with trellis decoding.
        if (need_mu_load) {
            const size_t blk_idx = ((size_t) first_mid_j * 2 + h) * rec_bytes;
            if (warp_id == 0) {
                load_mean_warp_to_smem(k_means + blk_idx, mean_bits, lane, sm.mu_k);
            } else if (warp_id == 1) {
                load_mean_warp_to_smem(v_means + blk_idx, mean_bits, lane, sm.mu_v);
            }
        }

        const int t_w = t_arr[warp_id];
        const int j_w = j_arr[warp_id];
        if (j_w >= 0) {
            float tmp[kElPerLane];
            const int t_mid = t_w - P;
            const size_t mv_idx = (size_t) t_mid * 2 + h;
            const size_t blk_idx = ((size_t) j_w * 2 + h) * rec_bytes;

            decode_trellis_warp(k_codes + mv_idx * 128, __ldg(&k_pref[mv_idx]),
                                bf16f(__ldg(&k_scales[mv_idx])), sm.lut, lane, tmp);
            if (!uniform_mid) {
                // Rare unsorted/mixed tile: fold mean directly so sm.mu_* and cached_j stay intact.
                if (j_w == cached_j) {
#pragma unroll
                    for (int k = 0; k < kElPerLane; ++k) tmp[k] += sm.mu_k[k][lane];
                } else {
                    float mtmp[kElPerLane];
                    load_mean_warp(k_means + blk_idx, mean_bits, lane, mtmp);
#pragma unroll
                    for (int k = 0; k < kElPerLane; ++k) tmp[k] += mtmp[k];
                }
            }
#pragma unroll
            for (int k = 0; k < kElPerLane; ++k) sm.k_tile[warp_id][k][lane] = tmp[k];

            decode_trellis_warp(v_codes + mv_idx * 128, __ldg(&v_pref[mv_idx]),
                                bf16f(__ldg(&v_scales[mv_idx])), sm.lut, lane, tmp);
            if (!uniform_mid) {
                if (j_w == cached_j) {
#pragma unroll
                    for (int k = 0; k < kElPerLane; ++k) tmp[k] += sm.mu_v[k][lane];
                } else {
                    float mtmp[kElPerLane];
                    load_mean_warp(v_means + blk_idx, mean_bits, lane, mtmp);
#pragma unroll
                    for (int k = 0; k < kElPerLane; ++k) tmp[k] += mtmp[k];
                }
            }
#pragma unroll
            for (int k = 0; k < kElPerLane; ++k) sm.v_tile[warp_id][k][lane] = tmp[k];
        } else if (j_w == -1) {
            float tmp[kElPerLane];
            const uint16_t* kptr;
            const uint16_t* vptr;
            if (t_w < p) {
                const size_t off = ((size_t) t_w * 2 + h) * kHeadDim;
                kptr = sink_k + off;
                vptr = sink_v + off;
            } else {
                const int slot = (win_mask >= 0) ? (t_w & win_mask) : (t_w % W);
                const size_t off = ((size_t) slot * 2 + h) * kHeadDim;
                kptr = win_k + off;
                vptr = win_v + off;
            }
            load_bf16_vec_warp(kptr, lane, tmp);
#pragma unroll
            for (int k = 0; k < kElPerLane; ++k) sm.k_tile[warp_id][k][lane] = tmp[k];
            load_bf16_vec_warp(vptr, lane, tmp);
#pragma unroll
            for (int k = 0; k < kElPerLane; ++k) sm.v_tile[warp_id][k][lane] = tmp[k];
        }

        __syncthreads();

        if (need_mu_load) {
            cached_j = first_mid_j;
#pragma unroll
            for (int g = 0; g < kQPerWarp; ++g) qk_mean[g] = dot_smem_warp(q_reg[g], sm.mu_k, lane);
        }

        // Softmax phase: each warp updates its 3 Q-heads across the 4 decoded tokens in smem.
#pragma unroll
        for (int u = 0; u < kTileT; ++u) {
            const int ju = j_arr[u];
            if (ju == -2) continue;
            const bool is_cached_mid = (ju >= 0 && uniform_mid);
#pragma unroll
            for (int g = 0; g < kQPerWarp; ++g) {
                const float dot = dot_smem_warp(q_reg[g], sm.k_tile[u], lane);
                const float score = (is_cached_mid ? (qk_mean[g] + dot) : dot) * kAttnScale;
                const float m_old = m_run[g];
                const float m_new = fmaxf(m_old, score);
                const float alpha = (l_run[g] > 0.f) ? expf(m_old - m_new) : 0.f;
                const float w = expf(score - m_new);
                l_run[g] = l_run[g] * alpha + w;
                ba[g] = ba[g] * alpha + (is_cached_mid ? w : 0.f);
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) {
                    o_reg[g][k] = o_reg[g][k] * alpha + w * sm.v_tile[u][k][lane];
                }
                m_run[g] = m_new;
            }
        }
    }

    // Final flush of last active BMS block's V-mean.
    if (cached_j >= 0) {
#pragma unroll
        for (int g = 0; g < kQPerWarp; ++g) {
            if (ba[g] != 0.f) {
                const float b = ba[g];
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) o_reg[g][k] += b * sm.mu_v[k][lane];
            }
        }
    }

    if (USE_SPLIT) {
#pragma unroll
        for (int g = 0; g < kQPerWarp; ++g) {
            const int qh = h * kGqaFast + warp_id * kQPerWarp + g;
            const size_t ml_idx = ((size_t) qi * n_head + qh) * num_splits + split_idx;
            store_f32_row_unscaled(part_o + ml_idx * kHeadDim, lane, o_reg[g]);
            if (lane == 0) {
                part_m[ml_idx] = (l_run[g] > 0.f) ? m_run[g] : -FLT_MAX;
                part_l[ml_idx] = l_run[g];
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < kQPerWarp; ++g) {
            const int qh = h * kGqaFast + warp_id * kQPerWarp + g;
            const float inv = (l_run[g] > 0.f) ? (1.0f / l_run[g]) : 0.f;
            store_f32_row(attn + ((size_t) qi * n_head + qh) * kHeadDim, lane, o_reg[g], inv);
        }
    }
}

// General fallback for non-12 GQA ratios (keeps s_lut, uint32_t trellis decode, and BMS factorization).
// Grid: (n_head_kv = 2, n_q). Block: 128 threads.
__global__ __launch_bounds__(kThreads, 4)
void sealkv_attn_generic_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ sink_k,
    const uint16_t* __restrict__ sink_v, const uint16_t* __restrict__ win_k,
    const uint16_t* __restrict__ win_v, const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ v_codes, const uint8_t* __restrict__ k_pref,
    const uint8_t* __restrict__ v_pref, const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales, const uint8_t* __restrict__ k_means,
    const uint8_t* __restrict__ v_means, const uint16_t* __restrict__ lut_dev,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap, int n_head,
    int group_size, int P, int W, int win_mask, int mean_bits, int rec_bytes,
    const int32_t* __restrict__ committed_len, const int32_t* __restrict__ sealed_end,
    float* __restrict__ attn) {
    const int h = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int lane = (int) threadIdx.x & 31;
    const int warp_id = (int) threadIdx.x >> 5;

    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int width = __ldg(&st[kStepWidth]);
    const int n_kv = __ldg(&st[kStepNKv]);
    const int N = committed_len ? __ldg(committed_len) : n_kv;
    const int sealed = sealed_end ? __ldg(sealed_end) : P;
    const int p = P < N ? P : N;
    int nsel = width < cap ? width : cap;
    if (nsel < 0) nsel = 0;

    if (nsel == 0) {
        const float z[kElPerLane] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int g = warp_id; g < group_size; g += kWarps) {
            const int qh = h * group_size + g;
            store_f32_row_unscaled(attn + ((size_t) qi * n_head + qh) * kHeadDim, lane, z);
        }
        return;
    }

    __shared__ SmemLayout sm;
    load_lut_smem(lut_dev, sm.lut);
    __syncthreads();

    const int32_t* ids_row = ids + (size_t) qi * cap;

    for (int g0 = 0; g0 < group_size; g0 += kWarps) {
        const int g = g0 + warp_id;
        const bool active_q = (g < group_size);
        float q_reg[kElPerLane];
        float o_reg[kElPerLane];
        if (active_q) {
            load_q_row(q + ((size_t) qi * n_head + (h * group_size + g)) * kHeadDim, lane, q_reg);
        }
#pragma unroll
        for (int k = 0; k < kElPerLane; ++k) o_reg[k] = 0.f;
        float m_run = -FLT_MAX;
        float l_run = 0.f;
        float ba = 0.f;
        float qk_mean = 0.f;
        int cached_j = -1;

        for (int base = 0; base < nsel; base += kTileT) {
            int t_arr[kTileT];
            int j_arr[kTileT];
            int first_mid_j = -1;
            bool uniform_mid = true;

#pragma unroll
            for (int u = 0; u < kTileT; ++u) {
                const int ii = base + u;
                int tu = -1;
                int ju = -2;
                if (ii < nsel) {
                    tu = __ldg(&ids_row[ii]);
                    if (tu >= 0 && tu < n_kv) {
                        if (tu < p || tu >= sealed || tu < P) {
                            ju = -1;
                        } else {
                            ju = (tu - P) >> 4;
                            if (first_mid_j < 0) first_mid_j = ju;
                            else if (ju != first_mid_j) uniform_mid = false;
                        }
                    } else {
                        tu = -1;
                    }
                }
                t_arr[u] = tu;
                j_arr[u] = ju;
            }

            const bool need_mu_load = (first_mid_j >= 0 && uniform_mid && first_mid_j != cached_j);
            if (need_mu_load && cached_j >= 0 && active_q && ba != 0.f) {
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) o_reg[k] += ba * sm.mu_v[k][lane];
                ba = 0.f;
            }
            if (base > 0) __syncthreads();

            if (need_mu_load) {
                const size_t blk_idx = ((size_t) first_mid_j * 2 + h) * rec_bytes;
                if (warp_id == 0) load_mean_warp_to_smem(k_means + blk_idx, mean_bits, lane, sm.mu_k);
                else if (warp_id == 1) load_mean_warp_to_smem(v_means + blk_idx, mean_bits, lane, sm.mu_v);
            }

            const int t_w = t_arr[warp_id];
            const int j_w = j_arr[warp_id];
            if (j_w >= 0) {
                float tmp[kElPerLane];
                const int t_mid = t_w - P;
                const size_t mv_idx = (size_t) t_mid * 2 + h;
                const size_t blk_idx = ((size_t) j_w * 2 + h) * rec_bytes;
                decode_trellis_warp(k_codes + mv_idx * 128, __ldg(&k_pref[mv_idx]),
                                    bf16f(__ldg(&k_scales[mv_idx])), sm.lut, lane, tmp);
                if (!uniform_mid) {
                    if (j_w == cached_j) {
#pragma unroll
                        for (int k = 0; k < kElPerLane; ++k) tmp[k] += sm.mu_k[k][lane];
                    } else {
                        float mtmp[kElPerLane];
                        load_mean_warp(k_means + blk_idx, mean_bits, lane, mtmp);
#pragma unroll
                        for (int k = 0; k < kElPerLane; ++k) tmp[k] += mtmp[k];
                    }
                }
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) sm.k_tile[warp_id][k][lane] = tmp[k];

                decode_trellis_warp(v_codes + mv_idx * 128, __ldg(&v_pref[mv_idx]),
                                    bf16f(__ldg(&v_scales[mv_idx])), sm.lut, lane, tmp);
                if (!uniform_mid) {
                    if (j_w == cached_j) {
#pragma unroll
                        for (int k = 0; k < kElPerLane; ++k) tmp[k] += sm.mu_v[k][lane];
                    } else {
                        float mtmp[kElPerLane];
                        load_mean_warp(v_means + blk_idx, mean_bits, lane, mtmp);
#pragma unroll
                        for (int k = 0; k < kElPerLane; ++k) tmp[k] += mtmp[k];
                    }
                }
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) sm.v_tile[warp_id][k][lane] = tmp[k];
            } else if (j_w == -1) {
                float tmp[kElPerLane];
                const uint16_t* kptr;
                const uint16_t* vptr;
                if (t_w < p) {
                    const size_t off = ((size_t) t_w * 2 + h) * kHeadDim;
                    kptr = sink_k + off;
                    vptr = sink_v + off;
                } else {
                    const int slot = (win_mask >= 0) ? (t_w & win_mask) : (t_w % W);
                    const size_t off = ((size_t) slot * 2 + h) * kHeadDim;
                    kptr = win_k + off;
                    vptr = win_v + off;
                }
                load_bf16_vec_warp(kptr, lane, tmp);
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) sm.k_tile[warp_id][k][lane] = tmp[k];
                load_bf16_vec_warp(vptr, lane, tmp);
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) sm.v_tile[warp_id][k][lane] = tmp[k];
            }

            __syncthreads();

            if (need_mu_load) {
                cached_j = first_mid_j;
                if (active_q) qk_mean = dot_smem_warp(q_reg, sm.mu_k, lane);
            }

            if (active_q) {
#pragma unroll
                for (int u = 0; u < kTileT; ++u) {
                    const int ju = j_arr[u];
                    if (ju == -2) continue;
                    const bool is_cached_mid = (ju >= 0 && uniform_mid);
                    const float dot = dot_smem_warp(q_reg, sm.k_tile[u], lane);
                    const float score = (is_cached_mid ? (qk_mean + dot) : dot) * kAttnScale;
                    const float m_new = fmaxf(m_run, score);
                    const float alpha = (l_run > 0.f) ? expf(m_run - m_new) : 0.f;
                    const float w = expf(score - m_new);
                    l_run = l_run * alpha + w;
                    ba = ba * alpha + (is_cached_mid ? w : 0.f);
#pragma unroll
                    for (int k = 0; k < kElPerLane; ++k) {
                        o_reg[k] = o_reg[k] * alpha + w * sm.v_tile[u][k][lane];
                    }
                    m_run = m_new;
                }
            }
        }

        if (active_q) {
            if (cached_j >= 0 && ba != 0.f) {
#pragma unroll
                for (int k = 0; k < kElPerLane; ++k) o_reg[k] += ba * sm.mu_v[k][lane];
            }
            const float inv = (l_run > 0.f) ? (1.0f / l_run) : 0.f;
            store_f32_row(attn + ((size_t) qi * n_head + (h * group_size + g)) * kHeadDim, lane, o_reg, inv);
        }
        if (g0 + kWarps < group_size) __syncthreads();
    }
}

__global__ void sealkv_split_combine_kernel(const float* __restrict__ part_o,
                                            const float* __restrict__ part_m,
                                            const float* __restrict__ part_l, int n_head,
                                            int num_splits, float* __restrict__ attn) {
    const int qh = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const size_t base_ml = ((size_t) qi * n_head + qh) * num_splits;

    __shared__ float s_m[kMaxSplits];
    __shared__ float s_l[kMaxSplits];
    __shared__ float s_w[kMaxSplits];
    __shared__ float s_inv_l;

    if (d < num_splits) {
        s_m[d] = part_m[base_ml + d];
        s_l[d] = part_l[base_ml + d];
    }
    __syncthreads();

    if (d == 0) {
        float mx = -FLT_MAX;
        bool any = false;
        for (int s = 0; s < num_splits; ++s) {
            if (s_l[s] > 0.f) {
                mx = any ? fmaxf(mx, s_m[s]) : s_m[s];
                any = true;
            }
        }
        float l_tot = 0.f;
        if (any) {
            for (int s = 0; s < num_splits; ++s) {
                if (s_l[s] > 0.f) {
                    const float ws = expf(s_m[s] - mx);
                    s_w[s] = ws;
                    l_tot += ws * s_l[s];
                } else {
                    s_w[s] = 0.f;
                }
            }
        } else {
            for (int s = 0; s < num_splits; ++s) s_w[s] = 0.f;
        }
        s_inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.f;
    }
    __syncthreads();

    float acc = 0.f;
    const float inv_l = s_inv_l;
    if (inv_l > 0.f) {
        for (int s = 0; s < num_splits; ++s) {
            const float ws = s_w[s];
            if (ws > 0.f) acc += ws * part_o[(base_ml + s) * kHeadDim + d];
        }
    }
    attn[((size_t) qi * n_head + qh) * kHeadDim + d] = acc * inv_l;
}

}  // namespace

void qsa_sealkv_k4v4_attn(const float* q, const SealKVPool& pool, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* attn, void* stream) {
    qsa_sealkv_k4v4_attn_batch(q, pool, ids, step, cap, s, attn, 1, stream);
}

void qsa_sealkv_k4v4_attn_batch(const float* q, const SealKVPool& pool, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                int n_q, void* stream) {
    struct AttnTiming {
        void* stream;
        bool on;
        explicit AttnTiming(void* st) : stream(st), on(sealkv_timing_enabled()) {
            if (on) sealkv_timing_begin(kSealKvTimeAttn, stream);
        }
        ~AttnTiming() {
            if (on) sealkv_timing_end(kSealKvTimeAttn, stream);
        }
    } timing(stream);
    if (n_q <= 0) return;
    if (s.n_head_kv != 2 || s.head_dim != kHeadDim || s.n_head <= 0 || (s.n_head % s.n_head_kv) != 0) {
        std::fprintf(stderr, "qsa_sealkv_k4v4_attn: unsupported QSA shape (%lld/%lld, dim %lld)\n",
                     (long long) s.n_head, (long long) s.n_head_kv, (long long) s.head_dim);
        return;
    }
    if (pool.params.block != 16) {
        std::fprintf(stderr, "qsa_sealkv_k4v4_attn: SealKV block must be 16 (got %d)\n", pool.params.block);
        return;
    }
    const int rec_bytes = sealkv_mean_record_bytes(pool.params.mean_bits);
    if ((rec_bytes & 3) != 0) {
        std::fprintf(stderr, "qsa_sealkv_k4v4_attn: rec_bytes (%d) must be a multiple of 4\n", rec_bytes);
        return;
    }

    auto* cs = (cudaStream_t) stream;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cs, &cap_st);
    const bool capturing = (cap_st == cudaStreamCaptureStatusActive);

    const int di = current_dev_idx();
    if (!ensure_lut_dev(di, capturing)) return;

    const int W = pool.params.window;
    const int win_mask = (W > 0 && (W & (W - 1)) == 0) ? (W - 1) : -1;
    const int group_size = (int) (s.n_head / s.n_head_kv);

    if (group_size == kGqaFast) {
        // Choose num_splits from launch-time constants (n_q, n_head_kv, cap, SM count) only:
        // CUDA graph safe. The split count follows the card's SM count.
        int num_splits = 1;
        if (cap >= 128) num_splits = sealkv_num_splits(n_q, (int) s.n_head_kv, device_sm_count(di));

        if (num_splits > 1) {
            const size_t n_ml = (size_t) n_q * (size_t) s.n_head * (size_t) num_splits;
            const size_t off_m = (n_ml * kHeadDim + 3u) & ~size_t(3u);
            const size_t off_l = (off_m + n_ml + 3u) & ~size_t(3u);
            const size_t need_bytes = (off_l + n_ml) * sizeof(float);
            if (!ensure_split_buf(di, need_bytes, capturing)) {
                static bool logged_fallback = false;
                if (!logged_fallback) {
                    logged_fallback = true;
                    std::fprintf(stderr,
                                 "qsa_sealkv_k4v4_attn: split scratch missing during capture; "
                                 "num_splits falls back from %d to 1 (n_q=%d cap=%d)\n",
                                 num_splits, n_q, (int) cap);
                }
                num_splits = 1;
            } else {
                static int logged_nq = 0;
                if (capturing && logged_nq != n_q) {
                    logged_nq = n_q;
                    std::fprintf(stderr,
                                 "qsa_sealkv_k4v4_attn: capture uses num_splits=%d n_q=%d cap=%d need=%zu B alloc=%zu B dev=%d\n",
                                 num_splits, n_q, (int) cap, need_bytes, g_part_cap[di], di);
                }
                float* part_o = g_part_buf[di];
                float* part_m = part_o + off_m;
                float* part_l = part_o + off_l;
                dim3 grid((unsigned) s.n_head_kv, (unsigned) n_q, (unsigned) num_splits);
                sealkv_attn_g12_kernel<true><<<grid, kThreads, 0, cs>>>(
                    q, pool.sink_k, pool.sink_v, pool.win_k, pool.win_v, pool.mid_k_codes,
                    pool.mid_v_codes, pool.mid_k_prefix, pool.mid_v_prefix, pool.mid_k_scales,
                    pool.mid_v_scales, pool.mid_k_means, pool.mid_v_means, g_lut_dev[di], ids, steps,
                    (int) cap, (int) s.n_head, pool.params.sink, W, win_mask, pool.params.mean_bits,
                    rec_bytes, pool.committed_len, pool.sealed_end, num_splits, attn, part_o, part_m,
                    part_l);
                dim3 cgrid((unsigned) s.n_head, (unsigned) n_q);
                sealkv_split_combine_kernel<<<cgrid, kHeadDim, 0, cs>>>(part_o, part_m, part_l,
                                                                        (int) s.n_head, num_splits, attn);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess)
                    std::fprintf(stderr, "qsa_sealkv_k4v4_attn: %s\n", cudaGetErrorString(e));
                return;
            }
        }

        dim3 grid((unsigned) s.n_head_kv, (unsigned) n_q);
        sealkv_attn_g12_kernel<false><<<grid, kThreads, 0, cs>>>(
            q, pool.sink_k, pool.sink_v, pool.win_k, pool.win_v, pool.mid_k_codes, pool.mid_v_codes,
            pool.mid_k_prefix, pool.mid_v_prefix, pool.mid_k_scales, pool.mid_v_scales, pool.mid_k_means,
            pool.mid_v_means, g_lut_dev[di], ids, steps, (int) cap, (int) s.n_head, pool.params.sink, W,
            win_mask, pool.params.mean_bits, rec_bytes, pool.committed_len, pool.sealed_end, 1, attn,
            nullptr, nullptr, nullptr);
    } else {
        dim3 grid((unsigned) s.n_head_kv, (unsigned) n_q);
        sealkv_attn_generic_kernel<<<grid, kThreads, 0, cs>>>(
            q, pool.sink_k, pool.sink_v, pool.win_k, pool.win_v, pool.mid_k_codes, pool.mid_v_codes,
            pool.mid_k_prefix, pool.mid_v_prefix, pool.mid_k_scales, pool.mid_v_scales, pool.mid_k_means,
            pool.mid_v_means, g_lut_dev[di], ids, steps, (int) cap, (int) s.n_head, group_size,
            pool.params.sink, W, win_mask, pool.params.mean_bits, rec_bytes, pool.committed_len,
            pool.sealed_end, attn);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "qsa_sealkv_k4v4_attn: %s\n", cudaGetErrorString(e));
}

bool qsa_sealkv_k4v4_prepare(const QsaShapes& s) {
    if (s.n_head_kv != 2 || s.head_dim != kHeadDim || s.n_head <= 0) return true;
    if (!sealkv_ablate_prepare()) return false;
    const int di = current_dev_idx();
    if (!ensure_lut_dev(di, false)) return false;
    const int sm = device_sm_count(di);
    size_t need = 0;
    for (int n_q = 1; n_q <= 20; ++n_q) {
        const int num_splits = sealkv_num_splits(n_q, (int) s.n_head_kv, sm);
        if (num_splits < 2) continue;
        const size_t n_ml = (size_t) n_q * (size_t) s.n_head * (size_t) num_splits;
        const size_t off_m = (n_ml * kHeadDim + 3u) & ~size_t(3u);
        const size_t off_l = (off_m + n_ml + 3u) & ~size_t(3u);
        const size_t bytes = (off_l + n_ml) * sizeof(float);
        if (bytes > need) need = bytes;
    }
    if (need == 0) return true;
    if (!ensure_split_buf(di, need, false)) return false;
    static bool logged_prepare = false;
    if (!logged_prepare) {
        logged_prepare = true;
        const int logged_max_splits = (sm / 2 > kMaxSplits) ? kMaxSplits : (sm / 2);
        std::fprintf(stderr, "qsa_sealkv_k4v4_prepare: dev=%d sm=%d max_splits=%d alloc=%zu B need_max=%zu B\n",
                     di, sm, logged_max_splits, g_part_cap[di], need);
    }
    return true;
}

}  // namespace strata::kernels