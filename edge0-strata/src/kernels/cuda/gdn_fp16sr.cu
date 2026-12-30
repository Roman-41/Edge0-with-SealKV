// Optimized deterministic stochastic rounding for GDN recurrent state (sm_86 / sm_89 / sm_120).
// Drop-in replacement for src/kernels/cuda/gdn_fp16sr.cu. conv_state stays fp32.
//
// Key fixes over the initial implementation:
// - Division-free IEEE 754 bitwise SR for normal FP16 (|x| in [2^-14, 65504)):
//   exact 13-bit fractional rounding without float div or double cvt round-trip;
//   magnitude-symmetric across signs, zero noise on exact values (including ±0.0),
//   clamps ±Inf and overflow strictly to ±65504.0, preserves canonical quiet NaN
// - Exact unbiased subnormal FP16 path (0 < |x| < 2^-14) using 24-bit uniform u
//   in [2^-24, 1.0] (zero noise on exact subnormals and avoids inflating tiny
//   values < 2^-48)
// - Vectorized 128-bit LDG.E.128 / STG.E.128 kernels (vec8 for store/load,
//   vec4 for in-place apply) with alignment-safe vec4/scalar fallbacks and
//   in-kernel tail handling
// - Fused in-place apply_fp16sr_kernel removes g_half_scratch (no lazy
//   cudaMalloc/cudaFree, 100% CUDA-graph safe, 1 launch instead of 2,
//   6 MiB instead of 9 MiB global traffic per 48x128x128 layer state)
// - Atomic g_fp16sr flag, precomputed (layer, pos) hash seed, and launch error checks
#include "strata/kernels/gdn_fp16sr.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace strata::kernels {
namespace {

std::atomic<bool> g_fp16sr{false};
constexpr int kMaxDevs = 64;
float* g_scratch[kMaxDevs] = {};
int64_t g_scratch_n[kMaxDevs] = {};
int g_layer = 0;
int g_pos = 0;
bool g_stats_on = false;
unsigned long long* g_clip = nullptr;
unsigned long long* g_nan = nullptr;
unsigned long long g_unaligned = 0;
unsigned long long g_neg_pos = 0;
int g_min_pos = 0x7fffffff;
int g_max_pos = -1;
int g_seen_layer_pos[64] = {};

__global__ void clip_scan_kernel(const float* src, int64_t n, unsigned long long* clip,
                                 unsigned long long* nan_count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = src[i];
    if (!isfinite(x)) atomicAdd(nan_count, 1ull);
    else if (fabsf(x) >= 65504.0f) atomicAdd(clip, 1ull);
}

int current_dev_idx() {
    int dev = 0;
    cudaGetDevice(&dev);
    return (dev >= 0 && dev < kMaxDevs) ? dev : 0;
}

constexpr int kVecThreads = 128;
constexpr int kScalarThreads = 256;

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gdn_fp16sr: %s: %s\n", what, cudaGetErrorString(e));
    }
}

__host__ __device__ __forceinline__ uint32_t make_base_seed(int layer, int pos) {
    return ((uint32_t) pos * 0x85EBCA6Bu) ^ ((uint32_t) layer * 0xC2B2AE35u);
}

// Identical mix to original sr_hash(layer, elem_idx, pos).
__device__ __forceinline__ uint32_t sr_hash_seeded(uint32_t base_seed, uint32_t elem_idx) {
    uint32_t h = (elem_idx * 0x9E3779B9u) ^ base_seed;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ uint16_t f32_to_f16_sr_bits(float x, uint32_t base_seed,
                                                       uint32_t elem_idx) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    // Exact zeros: skip hash, zero noise, preserve sign bit.
    if (abs_bits == 0u) return (uint16_t) sign;

    // Overflow / ±Inf -> clamp to ±65504.0 (0x7BFF); preserve NaN as canonical qNaN.
    if (abs_bits >= 0x477FE000u) {
        return (abs_bits > 0x7F800000u) ? (uint16_t) 0x7E00u : (uint16_t) (sign | 0x7BFFu);
    }

    const uint32_t h = sr_hash_seeded(base_seed, elem_idx);

    // Normal FP16 range: [2^-14, 65504.0).
    // Exactly 13 mantissa bits are discarded, so abs_bits + (h >> 19) is
    // division-free, mathematically unbiased, and exact at binade boundaries.
    if (abs_bits >= 0x38800000u) {
        const uint32_t rounded_abs = abs_bits + (h >> 19);
        return (uint16_t) (sign | ((rounded_abs - 0x38000000u) >> 13));
    }

    // Subnormal FP16 range: (0, 2^-14).
    // Scaling by 2^24 maps every FP16 subnormal to an exact integer in [0, 1023];
    // carrying from 1023 produces 0x0400 (2^-14, smallest normal FP16).
    // u in [2^-24, 1.0] guarantees zero noise on exact subnormals (frac == 0)
    // and avoids inflating values < 2^-48.
    const float y = __uint_as_float(abs_bits) * 16777216.0f;
    const float k_fl = floorf(y);
    const float frac = y - k_fl;
    const float u = (float) ((h >> 8) + 1u) * (1.0f / 16777216.0f);
    const uint32_t mag = (uint32_t) k_fl + ((u <= frac) ? 1u : 0u);
    return (uint16_t) (sign | mag);
}

__device__ __forceinline__ float2 unpack_h2(uint32_t packed) {
    __half2 hh;
    std::memcpy(&hh, &packed, sizeof(hh));
    return __half22float2(hh);
}

// ---------- store: FP32 -> FP16SR ----------

__global__ void store_vec8_kernel(__half* __restrict__ dst, const float* __restrict__ src,
                                  int64_t n_vec, int64_t n_elem, uint32_t base_seed) {
    const int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n_vec) {
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
        const float4 a = __ldg(&src4[v * 2]);
        const float4 b = __ldg(&src4[v * 2 + 1]);
        const uint32_t i0 = (uint32_t) (v * 8);

        const uint32_t p0 = (uint32_t) f32_to_f16_sr_bits(a.x, base_seed, i0) |
                            ((uint32_t) f32_to_f16_sr_bits(a.y, base_seed, i0 + 1u) << 16);
        const uint32_t p1 = (uint32_t) f32_to_f16_sr_bits(a.z, base_seed, i0 + 2u) |
                            ((uint32_t) f32_to_f16_sr_bits(a.w, base_seed, i0 + 3u) << 16);
        const uint32_t p2 = (uint32_t) f32_to_f16_sr_bits(b.x, base_seed, i0 + 4u) |
                            ((uint32_t) f32_to_f16_sr_bits(b.y, base_seed, i0 + 5u) << 16);
        const uint32_t p3 = (uint32_t) f32_to_f16_sr_bits(b.z, base_seed, i0 + 6u) |
                            ((uint32_t) f32_to_f16_sr_bits(b.w, base_seed, i0 + 7u) << 16);

        reinterpret_cast<uint4*>(dst)[v] = make_uint4(p0, p1, p2, p3);
    } else if (v == n_vec) {
        uint16_t* __restrict__ dst16 = reinterpret_cast<uint16_t*>(dst);
        for (int64_t i = n_vec * 8; i < n_elem; ++i) {
            dst16[i] = f32_to_f16_sr_bits(__ldg(&src[i]), base_seed, (uint32_t) i);
        }
    }
}

__global__ void store_vec4_kernel(__half* __restrict__ dst, const float* __restrict__ src,
                                  int64_t n_vec, int64_t n_elem, uint32_t base_seed) {
    const int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n_vec) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(src) + v);
        const uint32_t i0 = (uint32_t) (v * 4);
        const uint32_t p0 = (uint32_t) f32_to_f16_sr_bits(a.x, base_seed, i0) |
                            ((uint32_t) f32_to_f16_sr_bits(a.y, base_seed, i0 + 1u) << 16);
        const uint32_t p1 = (uint32_t) f32_to_f16_sr_bits(a.z, base_seed, i0 + 2u) |
                            ((uint32_t) f32_to_f16_sr_bits(a.w, base_seed, i0 + 3u) << 16);
        reinterpret_cast<uint2*>(dst)[v] = make_uint2(p0, p1);
    } else if (v == n_vec) {
        uint16_t* __restrict__ dst16 = reinterpret_cast<uint16_t*>(dst);
        for (int64_t i = n_vec * 4; i < n_elem; ++i) {
            dst16[i] = f32_to_f16_sr_bits(__ldg(&src[i]), base_seed, (uint32_t) i);
        }
    }
}

__global__ void store_scalar_kernel(__half* __restrict__ dst, const float* __restrict__ src,
                                    int64_t n_elem, uint32_t base_seed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elem) return;
    reinterpret_cast<uint16_t*>(dst)[i] =
        f32_to_f16_sr_bits(__ldg(&src[i]), base_seed, (uint32_t) i);
}

// ---------- load: FP16 -> FP32 ----------

__global__ void load_vec8_kernel(float* __restrict__ dst, const __half* __restrict__ src,
                                 int64_t n_vec, int64_t n_elem) {
    const int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n_vec) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src) + v);
        const float2 f0 = unpack_h2(raw.x);
        const float2 f1 = unpack_h2(raw.y);
        const float2 f2 = unpack_h2(raw.z);
        const float2 f3 = unpack_h2(raw.w);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        dst4[v * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst4[v * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else if (v == n_vec) {
        for (int64_t i = n_vec * 8; i < n_elem; ++i) {
            dst[i] = __half2float(__ldg(&src[i]));
        }
    }
}

__global__ void load_vec4_kernel(float* __restrict__ dst, const __half* __restrict__ src,
                                 int64_t n_vec, int64_t n_elem) {
    const int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n_vec) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src) + v);
        const float2 f0 = unpack_h2(raw.x);
        const float2 f1 = unpack_h2(raw.y);
        reinterpret_cast<float4*>(dst)[v] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (v == n_vec) {
        for (int64_t i = n_vec * 4; i < n_elem; ++i) {
            dst[i] = __half2float(__ldg(&src[i]));
        }
    }
}

__global__ void load_scalar_kernel(float* __restrict__ dst, const __half* __restrict__ src,
                                   int64_t n_elem) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elem) return;
    dst[i] = __half2float(__ldg(&src[i]));
}

// ---------- fused in-place apply: FP32 -> FP16SR -> FP32 (zero scratch) ----------

__global__ void apply_fp16sr_vec4_kernel(float* data, int64_t n_vec, int64_t n_elem,
                                         uint32_t base_seed) {
    const int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n_vec) {
        float4* data4 = reinterpret_cast<float4*>(data);
        const float4 x = data4[v];
        const uint32_t i0 = (uint32_t) (v * 4);
        const uint32_t p0 = (uint32_t) f32_to_f16_sr_bits(x.x, base_seed, i0) |
                            ((uint32_t) f32_to_f16_sr_bits(x.y, base_seed, i0 + 1u) << 16);
        const uint32_t p1 = (uint32_t) f32_to_f16_sr_bits(x.z, base_seed, i0 + 2u) |
                            ((uint32_t) f32_to_f16_sr_bits(x.w, base_seed, i0 + 3u) << 16);
        const float2 f0 = unpack_h2(p0);
        const float2 f1 = unpack_h2(p1);
        data4[v] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (v == n_vec) {
        for (int64_t i = n_vec * 4; i < n_elem; ++i) {
            const uint16_t bits = f32_to_f16_sr_bits(data[i], base_seed, (uint32_t) i);
            data[i] = __half2float(__ushort_as_half(bits));
        }
    }
}

__global__ void apply_fp16sr_scalar_kernel(float* data, int64_t n_elem, uint32_t base_seed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elem) return;
    const uint16_t bits = f32_to_f16_sr_bits(data[i], base_seed, (uint32_t) i);
    data[i] = __half2float(__ushort_as_half(bits));
}

}  // namespace

void gdn_set_fp16sr(bool enabled) {
    g_fp16sr.store(enabled, std::memory_order_relaxed);
    if (enabled) (void) gdn_fp16sr_scratch(128 * 48 * 128);
}
bool gdn_fp16sr() { return g_fp16sr.load(std::memory_order_relaxed); }

float* gdn_fp16sr_scratch(int64_t n_elem) {
    if (n_elem <= 0) return nullptr;
    const int di = current_dev_idx();
    if (g_scratch[di] && g_scratch_n[di] >= n_elem) return g_scratch[di];
    if (g_scratch[di]) cudaFree(g_scratch[di]);
    g_scratch[di] = nullptr;
    g_scratch_n[di] = 0;
    if (cudaMalloc(&g_scratch[di], (size_t) n_elem * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "gdn_fp16sr: scratch cudaMalloc failed (dev %d)\n", di);
        g_scratch[di] = nullptr;
        return nullptr;
    }
    g_scratch_n[di] = n_elem;
    return g_scratch[di];
}

void gdn_fp16sr_bind(int layer, int abs_pos) {
    g_layer = layer;
    g_pos = abs_pos;
}
int gdn_fp16sr_layer() { return g_layer; }
int gdn_fp16sr_pos() { return g_pos; }

void gdn_state_store_fp16sr(void* half_state, const float* fp32_state, int64_t n_elem, int layer,
                            int abs_pos, void* stream) {
    if (!half_state || !fp32_state || n_elem <= 0) return;
    if (g_stats_on) {
        const uintptr_t src_a = reinterpret_cast<uintptr_t>(fp32_state);
        const uintptr_t dst_a = reinterpret_cast<uintptr_t>(half_state);
        if ((src_a & 15u) != 0u || (dst_a & 1u) != 0u) ++g_unaligned;
        if (abs_pos < 0) ++g_neg_pos;
        if (abs_pos < g_min_pos) g_min_pos = abs_pos;
        if (abs_pos > g_max_pos) g_max_pos = abs_pos;
        if (layer >= 0 && layer < 64 && g_seen_layer_pos[layer] == 0) {
            g_seen_layer_pos[layer] = 1;
            std::fprintf(stderr, "gdn_fp16sr bind layer=%d pos0=%d src_align=%llu dst_align=%llu\n", layer,
                         abs_pos, (unsigned long long) (src_a & 15u), (unsigned long long) (dst_a & 15u));
        }
        const int blocks = (int) ((n_elem + 255) / 256);
        clip_scan_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(fp32_state, n_elem, g_clip, g_nan);
    }
    auto* cs = (cudaStream_t) stream;
    const uint32_t base_seed = make_base_seed(layer, abs_pos);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(fp32_state);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(half_state);

    if ((src_addr & 15u) == 0u && (dst_addr & 15u) == 0u) {
        const int64_t n_vec = n_elem >> 3;
        const int64_t work = n_vec + ((n_elem & 7) ? 1 : 0);
        const int blocks = (int) ((work + kVecThreads - 1) / kVecThreads);
        store_vec8_kernel<<<blocks, kVecThreads, 0, cs>>>(
            reinterpret_cast<__half*>(half_state), fp32_state, n_vec, n_elem, base_seed);
    } else if ((src_addr & 15u) == 0u && (dst_addr & 7u) == 0u) {
        const int64_t n_vec = n_elem >> 2;
        const int64_t work = n_vec + ((n_elem & 3) ? 1 : 0);
        const int blocks = (int) ((work + kVecThreads - 1) / kVecThreads);
        store_vec4_kernel<<<blocks, kVecThreads, 0, cs>>>(
            reinterpret_cast<__half*>(half_state), fp32_state, n_vec, n_elem, base_seed);
    } else {
        const int blocks = (int) ((n_elem + kScalarThreads - 1) / kScalarThreads);
        store_scalar_kernel<<<blocks, kScalarThreads, 0, cs>>>(
            reinterpret_cast<__half*>(half_state), fp32_state, n_elem, base_seed);
    }
    check_launch("store_fp16sr");
}

void gdn_state_load_fp16sr(float* fp32_state, const void* half_state, int64_t n_elem, void* stream) {
    if (!fp32_state || !half_state || n_elem <= 0) return;
    auto* cs = (cudaStream_t) stream;
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(half_state);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(fp32_state);

    if ((src_addr & 15u) == 0u && (dst_addr & 15u) == 0u) {
        const int64_t n_vec = n_elem >> 3;
        const int64_t work = n_vec + ((n_elem & 7) ? 1 : 0);
        const int blocks = (int) ((work + kVecThreads - 1) / kVecThreads);
        load_vec8_kernel<<<blocks, kVecThreads, 0, cs>>>(
            fp32_state, reinterpret_cast<const __half*>(half_state), n_vec, n_elem);
    } else if ((src_addr & 7u) == 0u && (dst_addr & 15u) == 0u) {
        const int64_t n_vec = n_elem >> 2;
        const int64_t work = n_vec + ((n_elem & 3) ? 1 : 0);
        const int blocks = (int) ((work + kVecThreads - 1) / kVecThreads);
        load_vec4_kernel<<<blocks, kVecThreads, 0, cs>>>(
            fp32_state, reinterpret_cast<const __half*>(half_state), n_vec, n_elem);
    } else {
        const int blocks = (int) ((n_elem + kScalarThreads - 1) / kScalarThreads);
        load_scalar_kernel<<<blocks, kScalarThreads, 0, cs>>>(
            fp32_state, reinterpret_cast<const __half*>(half_state), n_elem);
    }
    check_launch("load_fp16sr");
}

void gdn_fp16sr_enable_stats() {
    if (g_stats_on) return;
    if (cudaMalloc(&g_clip, sizeof(unsigned long long)) != cudaSuccess) return;
    if (cudaMalloc(&g_nan, sizeof(unsigned long long)) != cudaSuccess) return;
    cudaMemset(g_clip, 0, sizeof(unsigned long long));
    cudaMemset(g_nan, 0, sizeof(unsigned long long));
    g_stats_on = true;
}

void gdn_fp16sr_report_stats() {
    if (!g_stats_on) return;
    unsigned long long clip = 0, nan_count = 0;
    cudaMemcpy(&clip, g_clip, sizeof(clip), cudaMemcpyDeviceToHost);
    cudaMemcpy(&nan_count, g_nan, sizeof(nan_count), cudaMemcpyDeviceToHost);
    std::fprintf(stderr,
                 "gdn_fp16sr stats: clip_or_ge_65504=%llu nan=%llu unaligned_ptr=%llu neg_pos=%llu "
                 "pos_range=[%d,%d]\n",
                 clip, nan_count, g_unaligned, g_neg_pos, g_min_pos == 0x7fffffff ? -1 : g_min_pos,
                 g_max_pos);
}

void gdn_state_apply_fp16sr(float* fp32_state, int64_t n_elem, int layer, int abs_pos, void* stream) {
    if (!g_fp16sr.load(std::memory_order_relaxed) || !fp32_state || n_elem <= 0) return;
    auto* cs = (cudaStream_t) stream;
    const uint32_t base_seed = make_base_seed(layer, abs_pos);
    if ((reinterpret_cast<uintptr_t>(fp32_state) & 15u) == 0u) {
        const int64_t n_vec = n_elem >> 2;
        const int64_t work = n_vec + ((n_elem & 3) ? 1 : 0);
        const int blocks = (int) ((work + kVecThreads - 1) / kVecThreads);
        apply_fp16sr_vec4_kernel<<<blocks, kVecThreads, 0, cs>>>(fp32_state, n_vec, n_elem,
                                                                 base_seed);
    } else {
        const int blocks = (int) ((n_elem + kScalarThreads - 1) / kScalarThreads);
        apply_fp16sr_scalar_kernel<<<blocks, kScalarThreads, 0, cs>>>(fp32_state, n_elem,
                                                                      base_seed);
    }
    check_launch("apply_fp16sr");
}

}  // namespace strata::kernels