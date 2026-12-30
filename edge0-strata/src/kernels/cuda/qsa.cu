// Optimized src/kernels/cuda/qsa.cu for sm_120 (RTX 5080).
// Drop-in replacement preserving all public signatures and exact reference invariants:
// - Decision 1 (topk_512): exact 4-pass 8-bit MSB-to-LSB radix select + single prefix pass
//   (6 passes total instead of 35 uncoalesced binary-lifting passes; identical order_key
//   and ascending-index tie rule; fast identity path when width >= n_kv; zero scratch)
// - Decision 2 (qsa_attend): barrier-free uint4 Split-KV GQA-12 online softmax for
//   head_dim == 256 (fills all 84 SMs on RTX 5080, removes dynamic smem opt-in limit for
//   weights == nullptr); generic fallback coalesces Q*K reads across warps
// - Decision 3: keeps f16_from_f32 / f32_from_f16 (never __float2half)
// - Decision 4: keeps bit-exact sequential IEEE FP64 (__dadd_rn/__dmul_rn/__ddiv_rn/__dsqrt_rn)
//   in indexer_key_append (computed once on thread 0 to stop 4-warp FP64 pipe contention on
//   sm_120) and qsa_index (persistent grid + register-cached q_idx cuts redundant q_idx loads)
// - Safety & multi-GPU fixes: per-device step_scratch + stream-ordered StepPack upload
//   (fixes cross-GPU pointer and stream-0 race), bounds/negative-page guards in kv_gather
//   (prevents illegal memory access on -1 page_table entries), pow2 bit-shift page indexing,
//   and 2D division-free qsa_gate_apply
#include "strata/core/emulate.hpp"
#include "strata/kernels/qsa.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/rope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int THREADS = 128;
constexpr int kMaxDevs = 64;
constexpr int kSm120Sms = 84;
constexpr int kMaxAttendSplits = 64;
constexpr int kTopkThreads = 256;

static_assert(kStepCount > 0 && kStepCount <= 32, "unexpected kStepCount");

struct StepPack {
    int32_t v[kStepCount];
};

void fail(const char* what) {
    std::fprintf(stderr, "qsa: %s\n", what);
    std::exit(1);
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa: %s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_sync(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa: %s (synchronise): %s\n", what, cudaGetErrorString(e));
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

inline int pow2_shift(int n) {
    if (n <= 0 || (n & (n - 1)) != 0) return -1;
    int sh = 0;
    while ((1 << sh) < n) ++sh;
    return sh;
}

inline unsigned grid_for(long long n, int threads) {
    return (unsigned) ((n + threads - 1) / threads);
}

void validate(const QsaShapes& s, const char* who) {
    if (s.n_head <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0 || s.idx_dim <= 0 || s.idx_n_head <= 0 ||
        s.idx_block < 2 || s.page_size < 1) {
        std::fprintf(stderr, "qsa: %s: geometry is not set up\n", who);
        std::exit(1);
    }
    if (s.n_head % s.n_head_kv != 0) {
        std::fprintf(stderr, "qsa: %s: n_head %lld is not a multiple of n_head_kv %lld\n", who,
                     (long long) s.n_head, (long long) s.n_head_kv);
        std::exit(1);
    }
    if (s.head_dim % 4 != 0) {
        std::fprintf(stderr, "qsa: %s: head_dim %lld must be a multiple of 4 (the gather copies uint2)\n", who,
                     (long long) s.head_dim);
        std::exit(1);
    }
    if (s.n_rot <= 0 || s.n_rot % 2 != 0 || s.n_rot > s.head_dim || s.n_rot > s.idx_dim) {
        std::fprintf(stderr, "qsa: %s: n_rot %lld must be even and <= head_dim %lld and idx_dim %lld\n", who,
                     (long long) s.n_rot, (long long) s.head_dim, (long long) s.idx_dim);
        std::exit(1);
    }
    if (s.idx_n_head > 32) {
        std::fprintf(stderr, "qsa: %s: idx_n_head %lld > 32 (one warp per indexer head)\n", who,
                     (long long) s.idx_n_head);
        std::exit(1);
    }
}

__device__ __forceinline__ float h2f(uint16_t bits) { return f32_from_f16(bits); }

__device__ __forceinline__ void unpack_u4_f16(uint4 r, float out[8]) {
    out[0] = h2f((uint16_t) (r.x & 0xFFFFu));
    out[1] = h2f((uint16_t) (r.x >> 16));
    out[2] = h2f((uint16_t) (r.y & 0xFFFFu));
    out[3] = h2f((uint16_t) (r.y >> 16));
    out[4] = h2f((uint16_t) (r.z & 0xFFFFu));
    out[5] = h2f((uint16_t) (r.z >> 16));
    out[6] = h2f((uint16_t) (r.w & 0xFFFFu));
    out[7] = h2f((uint16_t) (r.w >> 16));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Per-device scratch for split-KV attention when weights == nullptr.
float* g_part_buf[kMaxDevs] = {};
size_t g_part_cap[kMaxDevs] = {};

bool ensure_attend_split_buf(int di, size_t need_bytes, bool capturing) {
    if (g_part_cap[di] >= need_bytes) return true;
    if (capturing) return false;
    if (g_part_buf[di] != nullptr) {
        cudaFree(g_part_buf[di]);
        g_part_buf[di] = nullptr;
        g_part_cap[di] = 0;
    }
    float* ptr = nullptr;
    const cudaError_t e = cudaMalloc(&ptr, need_bytes);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa: qsa_attend split scratch cudaMalloc: %s\n", cudaGetErrorString(e));
        return false;
    }
    g_part_buf[di] = ptr;
    g_part_cap[di] = need_bytes;
    return true;
}

// ================= 1. kv_append =================

__global__ void kv_append_vec4_kernel(uint16_t* __restrict__ k_pool, uint16_t* __restrict__ v_pool,
                                      const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                      const float* __restrict__ kcur, const float* __restrict__ vcur,
                                      int kv_heads, int per, int page_size, int page_shift, int page_mask,
                                      KvHostPools host) {
    const long long pos = (long long) __ldg(step + kStepPos);
    if (pos < 0) return;
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= kv_heads * per) return;
    const int h = i / per;
    const int q = i - h * per;

    const float4 kc = __ldg(reinterpret_cast<const float4*>(kcur) + i);
    const float4 vc = __ldg(reinterpret_cast<const float4*>(vcur) + i);
    const uint2 kp = make_uint2((uint32_t) f16_from_f32(kc.x) | ((uint32_t) f16_from_f32(kc.y) << 16),
                                (uint32_t) f16_from_f32(kc.z) | ((uint32_t) f16_from_f32(kc.w) << 16));
    const uint2 vp = make_uint2((uint32_t) f16_from_f32(vc.x) | ((uint32_t) f16_from_f32(vc.y) << 16),
                                (uint32_t) f16_from_f32(vc.z) | ((uint32_t) f16_from_f32(vc.w) << 16));

    const long long p_idx = (page_shift >= 0) ? (pos >> page_shift) : (pos / page_size);
    const long long p_off = (page_shift >= 0) ? (pos & page_mask) : (pos % page_size);
    const long long page = (long long) __ldg(&table[p_idx]);
    if (page >= 0) {
        const long long dst = ((page * kv_heads + h) * page_size + p_off) * (long long) per + q;
        reinterpret_cast<uint2*>(k_pool)[dst] = kp;
        reinterpret_cast<uint2*>(v_pool)[dst] = vp;
    }
    if (host.k_pool != nullptr) {
        const long long dst = ((p_idx * kv_heads + h) * page_size + p_off) * (long long) per + q;
        reinterpret_cast<uint2*>(host.k_pool)[dst] = kp;
        reinterpret_cast<uint2*>(host.v_pool)[dst] = vp;
    }
}

__global__ void kv_append_scalar_kernel(uint16_t* __restrict__ k_pool, uint16_t* __restrict__ v_pool,
                                        const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                        const float* __restrict__ kcur, const float* __restrict__ vcur,
                                        int kv_heads, int head_dim, int page_size, int page_shift,
                                        int page_mask, KvHostPools host) {
    const long long pos = (long long) __ldg(step + kStepPos);
    if (pos < 0) return;
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= kv_heads * head_dim) return;
    const int h = i / head_dim;
    const int d = i - h * head_dim;
    const long long p_idx = (page_shift >= 0) ? (pos >> page_shift) : (pos / page_size);
    const long long p_off = (page_shift >= 0) ? (pos & page_mask) : (pos % page_size);
    const uint16_t kh = f16_from_f32(__ldg(&kcur[i]));
    const uint16_t vh = f16_from_f32(__ldg(&vcur[i]));
    const long long page = (long long) __ldg(&table[p_idx]);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + p_off;
        k_pool[row * head_dim + d] = kh;
        v_pool[row * head_dim + d] = vh;
    }
    if (host.k_pool != nullptr) {
        const long long row = (p_idx * kv_heads + h) * page_size + p_off;
        host.k_pool[row * head_dim + d] = kh;
        host.v_pool[row * head_dim + d] = vh;
    }
}

// ================= 2. indexer_key_append =================

// Bit-exact double pooling & sequential sum-of-squares (Decision 4).
// Running the sequential FP64 loop on thread 0 avoids 4-warp contention on sm_120's
// 2 FP64 units/SM while producing the exact same 64-bit `inv` value for every thread.
__global__ void indexer_key_append_kernel(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                                          int pos_base, const float* __restrict__ w_k_norm, float eps,
                                          float* __restrict__ tail, float* __restrict__ dead,
                                          float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                                          int idx_dim, int r, int n_rot, const float* __restrict__ cos_tab,
                                          const float* __restrict__ sin_tab, const int32_t* __restrict__ mtab) {
    extern __shared__ double s_mean[];  // idx_dim doubles
    __shared__ double s_inv;

    const int d = (int) threadIdx.x;
    const int pos = (int) __ldg(pos_dev);
    const int slot = pos % r;
    const float rf = __ldg(&raw[d]);
    const double raw_d = (double) rf;

    if (slot < r - 1) tail[(size_t) slot * idx_dim + d] = rf;

    if (pos == 0) {
        s_mean[d] = raw_d;
        __syncthreads();
        if (d == 0) {
            double ss = 0.0;
            for (int i = 0; i < idx_dim; ++i) {
                const double v = s_mean[i];
                ss = __dadd_rn(ss, __dmul_rn(v, v));
            }
            s_inv = __ddiv_rn(1.0, __dsqrt_rn(__dadd_rn(__ddiv_rn(ss, (double) idx_dim), (double) eps)));
        }
        __syncthreads();
        float y = (float) (raw_d * s_inv * (double) __ldg(&w_k_norm[d]));
        if (d < n_rot) y *= __ldg(&cos_tab[d % (n_rot / 2)]);
        dead[d] = y;
        pooled[d] = y;
        return;  // r >= 2 guaranteed by validate(), so pos == 0 implies slot == 0 != r - 1
    }

    if (slot != r - 1) return;
    __syncthreads();

    double m = 0.0;
    for (int j = 0; j < r - 1; ++j) m = __dadd_rn(m, (double) tail[(size_t) j * idx_dim + d]);
    m = __dadd_rn(m, raw_d);
    m = __ddiv_rn(m, (double) r);
    s_mean[d] = m;
    __syncthreads();

    if (d == 0) {
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) {
            const double v = s_mean[i];
            ss = __dadd_rn(ss, __dmul_rn(v, v));
        }
        s_inv = __ddiv_rn(1.0, __dsqrt_rn(__dadd_rn(__ddiv_rn(ss, (double) idx_dim), (double) eps)));
    }
    __syncthreads();

    const int b = pos / r;
    pooled[(size_t) b * idx_dim + d] = (float) (m * s_inv * (double) __ldg(&w_k_norm[d]));
    pooled[(size_t) (b + 1) * idx_dim + d] = dead[d];
    if (d == 0) *block_pos = (int32_t) (pos_base + b * r);
    __syncthreads();

    const int half = n_rot / 2;
    if (d < half) {
        float* row = pooled + (size_t) b * idx_dim;
        const size_t toff = (size_t) mrope_pos(mtab, pos_base + b * r, d) * half;
        rope_neox_pair(row[d], row[half + d], __ldg(&cos_tab[toff + d]), __ldg(&sin_tab[toff + d]),
                       row[d], row[half + d]);
    }
}

// ================= 3. qsa_index =================

// Persistent bit-exact FP64 indexer for idx_dim == 128 (enforced by qsa_index_step).
// Each block loads q_idx into registers ONCE and loops over pooled rows with double-buffered
// s_dot[2][32] (1 __syncthreads() per row, zero tail-wave waste, exact IEEE summation order).
__global__ void qsa_index_d128_kernel(const float* __restrict__ pooled,
                                      const float* __restrict__ q_idx, const float* __restrict__ bias,
                                      int idx_n_head, long long r, const int32_t* __restrict__ step,
                                      float* __restrict__ cell_scores) {
    const long long n_bid = (long long) __ldg(step + kStepNBid);
    const long long n_kv = (long long) __ldg(step + kStepNKv);
    if ((long long) blockIdx.x > n_bid) return;

    __shared__ double s_dot[2][32];
    const int wid = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;

    const float* qrow = q_idx + (size_t) wid * 128;
    const double q0 = (double) __ldg(&qrow[lane]);
    const double q1 = (double) __ldg(&qrow[lane + 32]);
    const double q2 = (double) __ldg(&qrow[lane + 64]);
    const double q3 = (double) __ldg(&qrow[lane + 96]);

    const bool align16_scores = (r == 4) && ((reinterpret_cast<uintptr_t>(cell_scores) & 15u) == 0u);
    int par = 0;

    for (long long b = (long long) blockIdx.x; b <= n_bid; b += (long long) gridDim.x) {
        const float* prow = pooled + (size_t) b * 128;
        const float p0 = __ldg(&prow[lane]);
        const float p1 = __ldg(&prow[lane + 32]);
        const float p2 = __ldg(&prow[lane + 64]);
        const float p3 = __ldg(&prow[lane + 96]);

        double acc = 0.0;
        acc = __dadd_rn(acc, __dmul_rn((double) p0, q0));
        acc = __dadd_rn(acc, __dmul_rn((double) p1, q1));
        acc = __dadd_rn(acc, __dmul_rn((double) p2, q2));
        acc = __dadd_rn(acc, __dmul_rn((double) p3, q3));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc = __dadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
        if (lane == 0) s_dot[par][wid] = acc;
        __syncthreads();

        if (threadIdx.x == 0) {
            double score = 0.0;
            for (int h = 0; h < idx_n_head; ++h) {
                const double dv = s_dot[par][h];
                score += (dv > 0.0) ? dv : 0.0;
            }
            if (bias != nullptr) score += (double) __ldg(&bias[b]);
            long long lo = b * r, hi = lo + r;
            if (b == n_bid) hi = n_kv;
            if (hi > n_kv) hi = n_kv;
            float sc = (float) score;
            if (b == n_bid && (n_kv % r) != 0) sc += 1e9f;
            if (align16_scores && (hi - lo) == 4) {
                *reinterpret_cast<float4*>(cell_scores + lo) = make_float4(sc, sc, sc, sc);
            } else {
                for (long long j = lo; j < hi; ++j) cell_scores[j] = sc;
            }
        }
        par ^= 1;
    }
}

// ================= 4. topk_512 =================

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Exact 4-pass 8-bit MSB-to-LSB radix select + single prefix pass + ascending emit.
// Provably produces the identical set as sorting by (score desc, index asc) and taking
// the first `width` elements in ascending index order, with zero scratch memory.
__global__ void topk_kernel(const float* __restrict__ scores, const int32_t* __restrict__ step,
                            int* __restrict__ out_ids) {
    const long long n_kv = (long long) __ldg(step + kStepNKv);
    const long long width = (long long) __ldg(step + kStepWidth);
    const int t = (int) threadIdx.x;

    if (n_kv <= 0 || width <= 0) return;
    if (width >= n_kv) {
        for (long long j = t; j < n_kv; j += kTopkThreads) out_ids[j] = (int) j;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_eq_budget;
    __shared__ int s_a[kTopkThreads];
    __shared__ int s_b[kTopkThreads];

    if (t == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_eq_budget = (int) width;
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;
        s_hist[t] = 0u;
        __syncthreads();

        // Coalesced strided reads across the warp (128 B cache lines).
        for (long long j = t; j < n_kv; j += kTopkThreads) {
            const uint32_t k = order_key(__ldg(&scores[j]));
            if ((k & mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (t == 0) {
            int rem = s_eq_budget;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = (int) s_hist[bin];
                if (c >= rem) {
                    chosen = (uint32_t) bin;
                    break;
                }
                rem -= c;
            }
            s_prefix = prefix | (chosen << shift);
            s_mask = mask | (0xFFu << shift);
            s_eq_budget = rem;
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix;
    const int eq_budget = s_eq_budget;

    const long long chunk = (n_kv + kTopkThreads - 1) / kTopkThreads;
    const long long lo = (long long) t * chunk;
    long long hi = lo + chunk;
    if (hi > n_kv) hi = n_kv;

    int gt = 0, eq = 0;
    for (long long j = lo; j < hi; ++j) {
        const uint32_t k = order_key(__ldg(&scores[j]));
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();

    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < kTopkThreads; ++i) {
            const int g = s_a[i];
            const int e = s_b[i];
            int eq_take = eq_budget - ae;
            if (eq_take < 0) eq_take = 0;
            if (eq_take > e) eq_take = e;
            s_a[i] = ag;  // exclusive write offset of selected elements before chunk i
            s_b[i] = ae;  // exclusive count of == thr elements before chunk i (off_eq)
            ag += g + eq_take;
            ae += e;
        }
    }
    __syncthreads();

    int w = s_a[t];
    int e = s_b[t];
    for (long long j = lo; j < hi; ++j) {
        const uint32_t k = order_key(__ldg(&scores[j]));
        if (k > thr) {
            out_ids[w++] = (int) j;
        } else if (k == thr && e < eq_budget) {
            ++e;
            out_ids[w++] = (int) j;
        }
    }
}

// ================= 5. kv_gather =================

// Fast path for Edge0 QSA geometry (kv_heads == 2, head_dim == 256, 16-byte aligned).
// 1 block = 256 threads = 4 tokens x 2 warps/token (1 warp = 32 uint4 = 512 B = 1 head row).
// Zero integer divisions/modulos, guards negative cell/page (-1) by emitting zeros.
__global__ void kv_gather_g2_d256_kernel(const uint16_t* __restrict__ k_pool,
                                         const uint16_t* __restrict__ v_pool,
                                         const int32_t* __restrict__ table,
                                         const int32_t* __restrict__ ids,
                                         const int32_t* __restrict__ step, int page_size, int page_shift,
                                         int page_mask, uint16_t* __restrict__ k_scratch,
                                         uint16_t* __restrict__ v_scratch) {
    long long n_ids = (long long) __ldg(step + kStepWidth);
    if (n_ids < 0) n_ids = 0;
    const int tok_in_blk = (int) threadIdx.x >> 6;  // 0..3
    const int sub = (int) threadIdx.x & 63;         // 0..63
    const int h = sub >> 5;                         // 0..1
    const int q = sub & 31;                         // 0..31 (32 uint4 = 512 B)
    const long long id = (long long) blockIdx.x * 4 + tok_in_blk;
    if (id >= n_ids) return;

    const long long dst = (id * 2 + h) * 32 + q;
    const int cell = __ldg(&ids[id]);
    if (cell < 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(k_scratch)[dst] = z;
        reinterpret_cast<uint4*>(v_scratch)[dst] = z;
        return;
    }
    const long long p_idx = (page_shift >= 0) ? ((long long) cell >> page_shift) : ((long long) cell / page_size);
    const long long p_off = (page_shift >= 0) ? ((long long) cell & page_mask) : ((long long) cell % page_size);
    const long long page = (long long) __ldg(&table[p_idx]);
    if (page < 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(k_scratch)[dst] = z;
        reinterpret_cast<uint4*>(v_scratch)[dst] = z;
        return;
    }
    const long long src = ((page * 2 + h) * page_size + p_off) * 32 + q;
    reinterpret_cast<uint4*>(k_scratch)[dst] = __ldg(reinterpret_cast<const uint4*>(k_pool) + src);
    reinterpret_cast<uint4*>(v_scratch)[dst] = __ldg(reinterpret_cast<const uint4*>(v_pool) + src);
}

// Generic uint2 gather (head_dim % 4 == 0). No 64-bit division; guards cell < 0 and page < 0.
__global__ void kv_gather_generic_kernel(const uint16_t* __restrict__ k_pool,
                                         const uint16_t* __restrict__ v_pool,
                                         const int32_t* __restrict__ table,
                                         const int32_t* __restrict__ ids,
                                         const int32_t* __restrict__ step, int kv_heads, int per,
                                         int page_size, int page_shift, int page_mask,
                                         uint16_t* __restrict__ k_scratch,
                                         uint16_t* __restrict__ v_scratch) {
    long long n_ids = (long long) __ldg(step + kStepWidth);
    if (n_ids < 0) n_ids = 0;
    const int row_vec = kv_heads * per;
    for (long long id = (long long) blockIdx.x; id < n_ids; id += (long long) gridDim.x) {
        const int cell = __ldg(&ids[id]);
        long long page = -1;
        long long p_off = 0;
        if (cell >= 0) {
            const long long p_idx =
                (page_shift >= 0) ? ((long long) cell >> page_shift) : ((long long) cell / page_size);
            p_off = (page_shift >= 0) ? ((long long) cell & page_mask) : ((long long) cell % page_size);
            page = (long long) __ldg(&table[p_idx]);
        }
        for (int idx = (int) threadIdx.x; idx < row_vec; idx += (int) blockDim.x) {
            const int h = idx / per;
            const int q = idx - h * per;
            const long long dst = (id * kv_heads + h) * (long long) per + q;
            if (page < 0) {
                const uint2 z = make_uint2(0u, 0u);
                reinterpret_cast<uint2*>(k_scratch)[dst] = z;
                reinterpret_cast<uint2*>(v_scratch)[dst] = z;
            } else {
                const long long src = ((page * kv_heads + h) * page_size + p_off) * (long long) per + q;
                reinterpret_cast<uint2*>(k_scratch)[dst] = __ldg(reinterpret_cast<const uint2*>(k_pool) + src);
                reinterpret_cast<uint2*>(v_scratch)[dst] = __ldg(reinterpret_cast<const uint2*>(v_pool) + src);
            }
        }
    }
}

// ================= 6. qsa_attend =================

// Barrier-free online softmax with Split-KV + GQA-12 sharing for head_dim == 256.
// Grid: (n_head_kv, num_splits). Block: 128 threads (4 warps x 3 Q-heads = 12 Q-heads/KV-head).
// 1 warp = 32 lanes x 8 contiguous halfs (1 coalesced uint4 LDG.E.128 per K/V row).
template <bool USE_SPLIT>
__global__ __launch_bounds__(128, 4)
void qsa_attend_g12_online_kernel(const float* __restrict__ q,
                                  const uint16_t* __restrict__ k_scratch,
                                  const uint16_t* __restrict__ v_scratch,
                                  const int32_t* __restrict__ step, int n_head, int n_head_kv,
                                  int num_splits, float* __restrict__ attn, float* __restrict__ part_o,
                                  float* __restrict__ part_m, float* __restrict__ part_l) {
    const int kv_h = (int) blockIdx.x;
    const int split_idx = USE_SPLIT ? (int) blockIdx.y : 0;
    const int lane = (int) threadIdx.x & 31;
    const int wid = (int) threadIdx.x >> 5;

    int n_ids = __ldg(step + kStepWidth);
    if (n_ids < 0) n_ids = 0;

    int split_lo = 0;
    int split_hi = n_ids;
    if (USE_SPLIT) {
        const int per_split = (n_ids + num_splits - 1) / num_splits;
        split_lo = split_idx * per_split;
        split_hi = split_lo + per_split;
        if (split_hi > n_ids) split_hi = n_ids;
    }

    if (split_lo >= split_hi) {
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int qh = kv_h * 12 + wid * 3 + g;
            if (USE_SPLIT) {
                const size_t ml_idx = (size_t) qh * num_splits + split_idx;
                float4* dst4 = reinterpret_cast<float4*>(part_o + ml_idx * 256);
                dst4[lane * 2] = z;
                dst4[lane * 2 + 1] = z;
                if (lane == 0) {
                    part_m[ml_idx] = -FLT_MAX;
                    part_l[ml_idx] = 0.f;
                }
            } else {
                float4* dst4 = reinterpret_cast<float4*>(attn + (size_t) qh * 256);
                dst4[lane * 2] = z;
                dst4[lane * 2 + 1] = z;
            }
        }
        return;
    }

    float q_reg[3][8];
    float o_reg[3][8];
    float m_run[3];
    float l_run[3];

#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = kv_h * 12 + wid * 3 + g;
        const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) qh * 256);
        const float4 a = __ldg(&q4[lane * 2]);
        const float4 b = __ldg(&q4[lane * 2 + 1]);
        q_reg[g][0] = a.x; q_reg[g][1] = a.y; q_reg[g][2] = a.z; q_reg[g][3] = a.w;
        q_reg[g][4] = b.x; q_reg[g][5] = b.y; q_reg[g][6] = b.z; q_reg[g][7] = b.w;
#pragma unroll
        for (int k = 0; k < 8; ++k) o_reg[g][k] = 0.f;
        m_run[g] = -FLT_MAX;
        l_run[g] = 0.f;
    }

    const uint4* __restrict__ k4 = reinterpret_cast<const uint4*>(k_scratch);
    const uint4* __restrict__ v4 = reinterpret_cast<const uint4*>(v_scratch);

#pragma unroll 1
    for (int j = split_lo; j < split_hi; ++j) {
        const size_t kv_off = ((size_t) j * n_head_kv + kv_h) * 32u + (size_t) lane;
        const uint4 k_raw = __ldg(&k4[kv_off]);
        const uint4 v_raw = __ldg(&v4[kv_off]);

        float kf[8];
        unpack_u4_f16(k_raw, kf);

        float a_arr[3];
        float w_arr[3];
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc = fmaf(q_reg[g][k], kf[k], acc);
            const float score = warp_sum(acc) * 0.0625f;  // 1 / sqrt(256), exact
            const float m_old = m_run[g];
            const float m_new = fmaxf(m_old, score);
            const float alpha = (l_run[g] > 0.f) ? expf(m_old - m_new) : 0.f;
            const float w = expf(score - m_new);
            l_run[g] = l_run[g] * alpha + w;
            m_run[g] = m_new;
            a_arr[g] = alpha;
            w_arr[g] = w;
        }

        float vf[8];
        unpack_u4_f16(v_raw, vf);

#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const float alpha = a_arr[g];
            const float w = w_arr[g];
#pragma unroll
            for (int k = 0; k < 8; ++k) o_reg[g][k] = fmaf(w, vf[k], o_reg[g][k] * alpha);
        }
    }

#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = kv_h * 12 + wid * 3 + g;
        if (USE_SPLIT) {
            const size_t ml_idx = (size_t) qh * num_splits + split_idx;
            float4* dst4 = reinterpret_cast<float4*>(part_o + ml_idx * 256);
            dst4[lane * 2] = make_float4(o_reg[g][0], o_reg[g][1], o_reg[g][2], o_reg[g][3]);
            dst4[lane * 2 + 1] = make_float4(o_reg[g][4], o_reg[g][5], o_reg[g][6], o_reg[g][7]);
            if (lane == 0) {
                part_m[ml_idx] = (l_run[g] > 0.f) ? m_run[g] : -FLT_MAX;
                part_l[ml_idx] = l_run[g];
            }
        } else {
            const float inv = (l_run[g] > 0.f) ? (1.0f / l_run[g]) : 0.f;
            float4* dst4 = reinterpret_cast<float4*>(attn + (size_t) qh * 256);
            dst4[lane * 2] = make_float4(o_reg[g][0] * inv, o_reg[g][1] * inv, o_reg[g][2] * inv,
                                         o_reg[g][3] * inv);
            dst4[lane * 2 + 1] = make_float4(o_reg[g][4] * inv, o_reg[g][5] * inv, o_reg[g][6] * inv,
                                             o_reg[g][7] * inv);
        }
    }
    (void) n_head;
}

__global__ void qsa_attend_combine_kernel(const float* __restrict__ part_o,
                                          const float* __restrict__ part_m,
                                          const float* __restrict__ part_l, int num_splits,
                                          float* __restrict__ attn) {
    const int qh = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    const size_t base_ml = (size_t) qh * num_splits;

    __shared__ float s_m[kMaxAttendSplits];
    __shared__ float s_l[kMaxAttendSplits];
    __shared__ float s_w[kMaxAttendSplits];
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
            if (ws > 0.f) acc += ws * part_o[(base_ml + s) * 256 + d];
        }
    }
    attn[(size_t) qh * 256 + d] = acc * inv_l;
}

// Generic / explicit-weights fallback. Fixes uncoalesced Q*K reads: one warp cooperates
// on each cell j with coalesced reads across dims instead of stride-(kv*head_dim) per warp.
__global__ void qsa_attend_generic_kernel(const float* __restrict__ q,
                                          const uint16_t* __restrict__ k_scratch,
                                          const uint16_t* __restrict__ v_scratch,
                                          const int32_t* __restrict__ step, int n_head, int n_head_kv,
                                          int head_dim, float* __restrict__ attn,
                                          float* __restrict__ weights) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    extern __shared__ float s_w[];
    float* red = s_w;
    float* w = s_w + 32;
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (n_ids <= 0) {
        for (int i = d; i < head_dim; i += (int) blockDim.x) attn[(size_t) h * head_dim + i] = 0.0f;
        return;
    }
    const int kv = h / (n_head / n_head_kv);
    const float scale = 1.0f / sqrtf((float) head_dim);
    const int lane = d & 31, wid = d >> 5, nwarp = (int) ((blockDim.x + 31) >> 5);
    const float* qrow = q + (size_t) h * head_dim;

    for (long long j = wid; j < n_ids; j += nwarp) {
        const uint16_t* krow = k_scratch + (j * n_head_kv + kv) * head_dim;
        float acc = 0.0f;
        for (int i = lane; i < head_dim; i += 32) acc = fmaf(h2f(__ldg(&krow[i])), __ldg(&qrow[i]), acc);
        acc = warp_sum(acc);
        if (lane == 0) w[j] = acc * scale;
    }
    __syncthreads();

    float mx = -FLT_MAX;
    for (long long j = d; j < n_ids; j += (int) blockDim.x) mx = fmaxf(mx, w[j]);
    mx = warp_max(mx);
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        mx = (lane < nwarp) ? red[lane] : -FLT_MAX;
        mx = warp_max(mx);
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();

    float sum = 0.0f;
    for (long long j = d; j < n_ids; j += (int) blockDim.x) {
        const float e = expf(w[j] - mx);
        w[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < nwarp) ? red[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) red[0] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    const float inv = red[0];
    __syncthreads();

    for (int i = d; i < head_dim; i += (int) blockDim.x) {
        float acc = 0.0f;
        for (long long j = 0; j < n_ids; ++j) {
            acc = fmaf(w[j], h2f(__ldg(&v_scratch[(j * n_head_kv + kv) * head_dim + i])), acc);
        }
        attn[(size_t) h * head_dim + i] = acc * inv;
    }
    if (weights != nullptr) {
        for (long long j = d; j < n_ids; j += (int) blockDim.x) {
            weights[(size_t) h * n_ids + j] = w[j] * inv;
        }
    }
}

// ================= 7. qsa_gate_apply =================

template <bool TO_F16>
__global__ void qsa_gate_apply_2d_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                         int head_dim, void* __restrict__ out) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= head_dim) return;
    const int h = (int) blockIdx.y;
    const size_t idx = (size_t) h * head_dim + d;
    const double g = (double) __ldg(&q_full[((size_t) h * 2 * head_dim) + head_dim + d]);
    const double sig = 1.0 / (1.0 + exp(-g));
    const float y = (float) ((double) __ldg(&attn[idx]) * sig);
    if (TO_F16) reinterpret_cast<uint16_t*>(out)[idx] = f16_from_f32(y);
    else reinterpret_cast<float*>(out)[idx] = y;
}

template <bool TO_F16>
__global__ void qsa_gate_apply_1d_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                         int n_head, int head_dim, void* __restrict__ out) {
    const long long i = (long long) blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= (long long) n_head * head_dim) return;
    const int h = (int) (i / head_dim), d = (int) (i % head_dim);
    const double g = (double) __ldg(&q_full[((size_t) h * 2 * head_dim) + head_dim + d]);
    const double sig = 1.0 / (1.0 + exp(-g));
    const float y = (float) ((double) __ldg(&attn[i]) * sig);
    if (TO_F16) reinterpret_cast<uint16_t*>(out)[i] = f16_from_f32(y);
    else reinterpret_cast<float*>(out)[i] = y;
}

// ================= Per-device step upload helper =================

__global__ void set_step_kernel(int32_t* __restrict__ dst, StepPack p) {
    const int i = (int) threadIdx.x;
    if (i < kStepCount) dst[i] = p.v[i];
}

int32_t* step_scratch(bool capturing) {
    static int32_t* d_step[kMaxDevs] = {};
    const int di = current_dev_idx();
    if (d_step[di] == nullptr) {
        if (capturing) return nullptr;
        if (cudaMalloc(&d_step[di], qsa_step_bytes()) != cudaSuccess) {
            std::fprintf(stderr, "qsa: step upload: cudaMalloc failed\n");
            std::exit(1);
        }
    }
    return d_step[di];
}

const int32_t* step_upload_raw(const int32_t* h_step, void* stream) {
    int32_t* d = step_scratch(is_capturing(stream));
    if (d == nullptr) fail("step upload: device buffer not initialized before CUDA graph capture");
    StepPack p{};
    for (int i = 0; i < kStepCount; ++i) p.v[i] = h_step[i];
    set_step_kernel<<<1, kStepCount, 0, (cudaStream_t) stream>>>(d, p);
    check_launch("step_upload");
    return d;
}

const int32_t* step_upload(int64_t pos, int64_t n_kv_hint, const QsaShapes& s, void* stream) {
    int32_t h[kStepCount];
    qsa_step_fill(h, pos, s);
    if (n_kv_hint >= 0 && n_kv_hint != (int64_t) h[kStepNKv]) {
        std::fprintf(stderr, "qsa: step upload: n_kv %lld disagrees with pos+1 = %d\n", (long long) n_kv_hint,
                     h[kStepNKv]);
        std::exit(1);
    }
    return step_upload_raw(h, stream);
}

const int32_t* step_upload_width(int64_t width, const QsaShapes& s, void* stream) {
    int32_t h[kStepCount];
    for (int i = 0; i < kStepCount; ++i) h[i] = 0;
    h[kStepWidth] = (int32_t) width;
    (void) s;
    return step_upload_raw(h, stream);
}

}  // namespace

// ================= THE CAPTURABLE ENTRY POINTS =================

void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append");
    if (step == nullptr) fail("kv_append: step is null");
    const int page_shift = pow2_shift((int) s.page_size);
    const int page_mask = (page_shift >= 0) ? ((int) s.page_size - 1) : 0;
    const KvHostPools hp = host ? *host : KvHostPools{};
    const bool align_vec4 = ((reinterpret_cast<uintptr_t>(kcur) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(vcur) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(k_pool) & 7u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(v_pool) & 7u) == 0u) &&
                            (hp.k_pool == nullptr ||
                             (((reinterpret_cast<uintptr_t>(hp.k_pool) & 7u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(hp.v_pool) & 7u) == 0u)));
    if (align_vec4) {
        const int per = (int) (s.head_dim / 4);
        const long long n = s.n_head_kv * per;
        kv_append_vec4_kernel<<<grid_for(n, THREADS), THREADS, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, step, kcur, vcur, (int) s.n_head_kv, per, (int) s.page_size,
            page_shift, page_mask, hp);
    } else {
        const long long n = s.n_head_kv * s.head_dim;
        kv_append_scalar_kernel<<<grid_for(n, THREADS), THREADS, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, page_shift, page_mask, hp);
    }
    check_launch("kv_append");
    if (stream == nullptr) check_sync("kv_append");
}

void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* cell_scores, void* stream) {
    validate(s, "qsa_index");
    if (step == nullptr) fail("qsa_index: step is null");
    // Indexer keys stay FP32 pooled rows (idx_dim 128). They are never SealKV/trellis codes.
    if (!s.idx_is_fp32) fail("qsa_index: indexer pooled keys must stay FP32");
    if (s.idx_dim != 128) fail("qsa_index: indexer dim must stay 128 (not KV_SEALKV_K4V4)");
    if (pooled == nullptr) fail("qsa_index: pooled is null");
    if (max_blocks <= 0) fail("qsa_index: max_blocks must be positive");
    const int threads = 32 * (int) s.idx_n_head;
    int b_per_sm = 1024 / threads;
    if (b_per_sm < 1) b_per_sm = 1;
    if (b_per_sm > 8) b_per_sm = 8;
    const int64_t grid_cap = (int64_t) kSm120Sms * b_per_sm;
    const unsigned grid = (unsigned) ((max_blocks < grid_cap) ? max_blocks : grid_cap);
    qsa_index_d128_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(
        pooled, q_idx, bias, (int) s.idx_n_head, s.idx_block, step, cell_scores);
    check_launch("qsa_index");
    if (stream == nullptr) check_sync("qsa_index");
}

void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                   int32_t* ids, void* stream) {
    validate(s, "topk_512");
    if (step == nullptr) fail("topk_512: step is null");
    const int64_t width_max = qsa_selection_width(kTopkMaxCells, s);
    if (cap < width_max) {
        std::fprintf(stderr, "qsa: topk_512: cap %lld < the largest possible selection width %lld\n",
                     (long long) cap, (long long) width_max);
        std::exit(1);
    }
    topk_kernel<<<1, kTopkThreads, 0, (cudaStream_t) stream>>>(cell_scores, step, ids);
    check_launch("topk_512");
    if (stream == nullptr) check_sync("topk_512");
}

void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                    const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                    uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather");
    if (step == nullptr) fail("kv_gather: step is null");
    if (max_ids <= 0) return;
    const int page_shift = pow2_shift((int) s.page_size);
    const int page_mask = (page_shift >= 0) ? ((int) s.page_size - 1) : 0;
    const bool fast_g2_d256 = (s.n_head_kv == 2) && (s.head_dim == 256) &&
                              ((reinterpret_cast<uintptr_t>(k_pool) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(v_pool) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(k_scratch) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(v_scratch) & 15u) == 0u);
    if (fast_g2_d256) {
        kv_gather_g2_d256_kernel<<<grid_for(max_ids, 4), 256, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, ids, step, (int) s.page_size, page_shift, page_mask,
            k_scratch, v_scratch);
    } else {
        const int per = (int) (s.head_dim / 4);
        const int row_vec = (int) s.n_head_kv * per;
        const int threads = std::min(256, std::max(32, (row_vec + 31) & ~31));
        const unsigned grid = (unsigned) ((max_ids < 65535) ? max_ids : 65535);
        kv_gather_generic_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(
            k_pool, v_pool, page_table, ids, step, (int) s.n_head_kv, per, (int) s.page_size,
            page_shift, page_mask, k_scratch, v_scratch);
    }
    check_launch("kv_gather");
    if (stream == nullptr) check_sync("kv_gather");
}

static size_t attend_split_bytes(const QsaShapes& s, int num_splits) {
    const size_t n_ml = (size_t) s.n_head * (size_t) num_splits;
    const size_t off_m = (n_ml * 256u + 3u) & ~size_t(3u);
    const size_t off_l = (off_m + n_ml + 3u) & ~size_t(3u);
    return (off_l + n_ml) * sizeof(float);
}

static int attend_split_count(const QsaShapes& s) {
    if (s.n_head_kv <= 0 || s.n_head_kv >= 42) return 1;
    int num_splits = (kSm120Sms + (int) s.n_head_kv - 1) / (int) s.n_head_kv;
    if (num_splits > kMaxAttendSplits) num_splits = kMaxAttendSplits;
    if (num_splits < 2) num_splits = 1;
    return num_splits;
}

bool qsa_attend_prepare(const QsaShapes& s) {
    const int num_splits = attend_split_count(s);
    if (num_splits <= 1) return true;
    return ensure_attend_split_buf(current_dev_idx(), attend_split_bytes(s, num_splits), false);
}

void qsa_attend_step(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch,
                     const int32_t* step, int64_t max_ids, const QsaShapes& s, float* attn, float* weights,
                     void* stream) {
    validate(s, "qsa_attend");
    if (step == nullptr) fail("qsa_attend: step is null");
    if (max_ids <= 0) fail("qsa_attend: max_ids must be positive");

    const bool fast_g12 = (weights == nullptr) && (s.head_dim == 256) &&
                          ((s.n_head / s.n_head_kv) == 12) &&
                          ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(k_scratch) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(v_scratch) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(attn) & 15u) == 0u);
    if (fast_g12) {
        const bool capturing = is_capturing(stream);
        const int di = current_dev_idx();
        int num_splits = 1;
        if (max_ids >= 256 && s.n_head_kv < 42) {
            num_splits = (kSm120Sms + (int) s.n_head_kv - 1) / (int) s.n_head_kv;
            if (num_splits > kMaxAttendSplits) num_splits = kMaxAttendSplits;
            if (num_splits < 2) num_splits = 1;
        }
        if (num_splits > 1) {
            const size_t n_ml = (size_t) s.n_head * (size_t) num_splits;
            const size_t off_m = (n_ml * 256u + 3u) & ~size_t(3u);
            const size_t off_l = (off_m + n_ml + 3u) & ~size_t(3u);
            const size_t need_bytes = (off_l + n_ml) * sizeof(float);
            // Capture cannot cudaMalloc. A warmup prepare (or an earlier non-capture attend) must have
            // allocated g_part_buf; otherwise stay on the single-split kernel.
            if (!ensure_attend_split_buf(di, need_bytes, capturing)) {
                static bool logged_fallback = false;
                if (!logged_fallback) {
                    logged_fallback = true;
                    std::fprintf(stderr,
                                 "qsa_attend: split scratch missing during capture; "
                                 "num_splits falls back from %d to 1\n",
                                 num_splits);
                }
                num_splits = 1;
            } else {
                float* part_o = g_part_buf[di];
                float* part_m = part_o + off_m;
                float* part_l = part_o + off_l;
                dim3 grid((unsigned) s.n_head_kv, (unsigned) num_splits);
                qsa_attend_g12_online_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    q, k_scratch, v_scratch, step, (int) s.n_head, (int) s.n_head_kv, num_splits,
                    attn, part_o, part_m, part_l);
                qsa_attend_combine_kernel<<<(unsigned) s.n_head, 256, 0, (cudaStream_t) stream>>>(
                    part_o, part_m, part_l, num_splits, attn);
                check_launch("qsa_attend");
                if (stream == nullptr) check_sync("qsa_attend");
                return;
            }
        }
        dim3 grid((unsigned) s.n_head_kv, 1);
        qsa_attend_g12_online_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
            q, k_scratch, v_scratch, step, (int) s.n_head, (int) s.n_head_kv, 1, attn,
            nullptr, nullptr, nullptr);
        check_launch("qsa_attend");
        if (stream == nullptr) check_sync("qsa_attend");
        return;
    }

    const size_t smem = (size_t) (max_ids + 32) * sizeof(float);
    static size_t s_configured_dev[kMaxDevs] = {};
    const int cur_dev = current_dev_idx();
    size_t& s_configured = s_configured_dev[cur_dev];
    if (smem > s_configured) {
        int dev = 0, max_shared = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        max_shared = strata::smem_optin_of(max_shared);
        if ((int) smem > max_shared) {
            std::fprintf(stderr, "qsa: qsa_attend: max_ids %lld needs %zu B of shared, over the %d B limit\n",
                         (long long) max_ids, smem, max_shared);
            std::exit(1);
        }
        const cudaError_t e = cudaFuncSetAttribute(qsa_attend_generic_kernel,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa: qsa_attend: shared opt-in: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        s_configured = smem;
    }
    const int bdim = std::min(1024, (int) ((s.head_dim + 31) & ~31));
    qsa_attend_generic_kernel<<<(unsigned) s.n_head, (unsigned) bdim, smem, (cudaStream_t) stream>>>(
        q, k_scratch, v_scratch, step, (int) s.n_head, (int) s.n_head_kv, (int) s.head_dim, attn, weights);
    check_launch("qsa_attend");
    if (stream == nullptr) check_sync("qsa_attend");
}

// ================= host entry points =================

void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s) {
    if (host_step == nullptr) return;
    if (pos < 0) fail("qsa_step_fill: pos < 0");
    const int64_t n_kv = pos + 1;
    host_step[kStepPos] = (int32_t) pos;
    host_step[kStepNKv] = (int32_t) n_kv;
    host_step[kStepNBid] = (int32_t) (n_kv / s.idx_block);
    host_step[kStepWidth] = (int32_t) qsa_selection_width(n_kv, s);
}

void kv_append(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos,
               const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (pos < 0) {
        validate(s, "kv_append");
        fail("kv_append: pos < 0");
    }
    kv_append_step(k_pool, v_pool, page_table, step_upload(pos, -1, s, stream), kcur, vcur, s, stream);
}

void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm,
                        float eps, const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream) {
    validate(s, "indexer_key_append");
    if (pos_dev == nullptr) fail("indexer_key_append: pos_dev is null");
    if (b.tail == nullptr || b.dead == nullptr || b.pooled == nullptr || b.block_pos == nullptr)
        fail("indexer_key_append: the indexer buffers are not all set (tail/dead/pooled/block_pos)");
    const int threads = (int) s.idx_dim;
    const size_t smem = (size_t) s.idx_dim * sizeof(double);
    indexer_key_append_kernel<<<1, threads, smem, (cudaStream_t) stream>>>(
        raw, pos_dev, (int) pos_base, w_k_norm, eps, b.tail, b.dead, b.pooled, b.block_pos, (int) s.idx_dim,
        (int) s.idx_block, (int) s.n_rot, cos_tab, sin_tab, mrope_table());
    check_launch("indexer_key_append");
    if (stream == nullptr) check_sync("indexer_key_append");
}

void qsa_index(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias, const QsaShapes& s,
               int64_t n_kv, float* cell_scores, void* stream) {
    validate(s, "qsa_index");
    if (n_bid < 0 || n_kv <= 0) fail("qsa_index: n_bid < 0 or n_kv <= 0");
    if ((n_kv / s.idx_block) != n_bid) {
        std::fprintf(stderr, "qsa: qsa_index: n_bid %lld is not n_kv %lld / r %lld\n", (long long) n_bid,
                     (long long) n_kv, (long long) s.idx_block);
        std::exit(1);
    }
    qsa_index_step(pooled, q_idx, bias, s, step_upload(n_kv - 1, n_kv, s, stream), n_bid + 1, cell_scores,
                   stream);
}

void topk_512(const float* cell_scores, int64_t n_kv, const QsaShapes& s, int64_t cap, int32_t* ids,
              void* stream) {
    validate(s, "topk_512");
    if (n_kv <= 0) return;
    if (n_kv > kTopkMaxCells) {
        std::fprintf(stderr, "qsa: topk_512: n_kv %lld > kTopkMaxCells %lld (one block; phase 3 replaces this)\n",
                     (long long) n_kv, (long long) kTopkMaxCells);
        std::exit(1);
    }
    topk_512_step(cell_scores, s, cap, step_upload(n_kv - 1, n_kv, s, stream), ids, stream);
}

void kv_gather(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids,
               int64_t n_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather");
    if (n_ids <= 0) return;
    kv_gather_step(k_pool, v_pool, page_table, ids, step_upload_width(n_ids, s, stream), n_ids, s, k_scratch,
                   v_scratch, stream);
}

void qsa_attend(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, int64_t n_ids,
                const QsaShapes& s, float* attn, float* weights, void* stream) {
    validate(s, "qsa_attend");
    if (n_ids < 0) fail("qsa_attend: n_ids < 0");
    if (n_ids == 0) {
        qsa_attend_step(q, k_scratch, v_scratch, step_upload_width(0, s, stream),
                        qsa_selection_width(kTopkMaxCells, s), s, attn, weights, stream);
        return;
    }
    qsa_attend_step(q, k_scratch, v_scratch, step_upload_width(n_ids, s, stream), n_ids, s, attn, weights,
                    stream);
}

void qsa_gate_apply_f32(const float* attn, const float* q_full, const QsaShapes& s, float* out, void* stream) {
    validate(s, "qsa_gate_apply_f32");
    if (s.n_head <= 65535) {
        dim3 grid(grid_for(s.head_dim, 128), (unsigned) s.n_head);
        qsa_gate_apply_2d_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
            attn, q_full, (int) s.head_dim, out);
    } else {
        const long long n = s.n_head * s.head_dim;
        qsa_gate_apply_1d_kernel<false><<<grid_for(n, 256), 256, 0, (cudaStream_t) stream>>>(
            attn, q_full, (int) s.n_head, (int) s.head_dim, out);
    }
    check_launch("qsa_gate_apply_f32");
    if (stream == nullptr) check_sync("qsa_gate_apply_f32");
}

void qsa_gate_apply(const float* attn, const float* q_full, const QsaShapes& s, uint16_t* out, void* stream) {
    validate(s, "qsa_gate_apply");
    if (s.n_head <= 65535) {
        dim3 grid(grid_for(s.head_dim, 128), (unsigned) s.n_head);
        qsa_gate_apply_2d_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
            attn, q_full, (int) s.head_dim, out);
    } else {
        const long long n = s.n_head * s.head_dim;
        qsa_gate_apply_1d_kernel<true><<<grid_for(n, 256), 256, 0, (cudaStream_t) stream>>>(
            attn, q_full, (int) s.n_head, (int) s.head_dim, out);
    }
    check_launch("qsa_gate_apply");
    if (stream == nullptr) check_sync("qsa_gate_apply");
}

}  // namespace strata::kernels