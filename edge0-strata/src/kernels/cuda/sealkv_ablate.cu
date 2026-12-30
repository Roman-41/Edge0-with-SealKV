// Diagnostic mixed attention: one of K or V stays INT8, the other stays SealKV.
#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "kv_sealkv_codebook.inc"

namespace strata::kernels {
namespace {

constexpr int kHeadDim = 256;
constexpr int kMaxDevs = 64;
int g_ablate = 0;
uint16_t* g_lut[kMaxDevs] = {};

__device__ __forceinline__ float bf16f(uint16_t x) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = x;
    return __bfloat162float(b);
}

__device__ __forceinline__ float f16f(uint16_t x) {
    return __half2float(__ushort_as_half(x));
}

__device__ void decode_mid(const uint8_t* codes, uint8_t prefix, float scale, const uint16_t* lut, int d,
                           float& out) {
    // State at dim d uses the 258-nibble stream [prefix | codes].
    auto nib = [&](int i) -> int {
        if (i < 2) {
            const int p0 = prefix & 0xF;
            const int p1 = prefix >> 4;
            return i == 0 ? p0 : p1;
        }
        const int j = i - 2;
        const uint8_t b = codes[j >> 1];
        return (j & 1) ? (b >> 4) : (b & 0xF);
    };
    const int state = (nib(d) << 8) | (nib(d + 1) << 4) | nib(d + 2);
    out = f16f(lut[state]) * scale;
}

__device__ float mean_at(const uint8_t* rec, int mean_bits, int d) {
    const float m = bf16f((uint16_t) rec[0] | ((uint16_t) rec[1] << 8));
    if (mean_bits == 8) return m * ((float) rec[4 + d] - 128.f) / 128.f;
    const uint8_t b = rec[4 + (d >> 1)];
    const int u = (d & 1) ? (b >> 4) : (b & 0xF);
    return m * ((float) u - 8.f) / 8.f;
}

__device__ float load_sealkv_side(const SealKVPool& pool, bool value, int t, int h, int d, const uint16_t* lut) {
    const int P = pool.params.sink;
    const int W = pool.params.window;
    const int N = pool.committed_len ? *pool.committed_len : 0;
    const int sealed = pool.sealed_end ? *pool.sealed_end : P;
    const int p = P < N ? P : N;
    if (t < p || t >= sealed || t < P) {
        const uint16_t* base;
        if (t < p) base = value ? pool.sink_v : pool.sink_k;
        else base = value ? pool.win_v : pool.win_k;
        const int slot = t < p ? t : (t % W);
        return bf16f(base[((size_t) slot * 2 + h) * kHeadDim + d]);
    }
    const int t_mid = t - P;
    const int j = t_mid >> 4;
    const int rec = pool.params.mean_bits == 4 ? 144 : 272;
    const uint8_t* means = value ? pool.mid_v_means : pool.mid_k_means;
    const uint8_t* codes = value ? pool.mid_v_codes : pool.mid_k_codes;
    const uint8_t* pref = value ? pool.mid_v_prefix : pool.mid_k_prefix;
    const uint16_t* scales = value ? pool.mid_v_scales : pool.mid_k_scales;
    const size_t mv = (size_t) t_mid * 2 + h;
    float z = 0.f;
    decode_mid(codes + mv * 128, pref[mv], bf16f(scales[mv]), lut, d, z);
    return mean_at(means + ((size_t) j * 2 + h) * rec, pool.params.mean_bits, d) + z;
}

__device__ float load_int8_side(const int8_t* q, const uint16_t* scale, const int32_t* page_table, int t, int h,
                                int d, int page_size) {
    const int page = page_table[t / page_size];
    if (page < 0) return 0.f;
    const long long row = ((long long) page * 2 + h) * page_size + (t % page_size);
    const float s = f16f(scale[row * (kHeadDim / 64) + (d / 64)]);
    return (float) q[row * kHeadDim + d] * s;
}

__global__ void sealkv_ablate_attn_kernel(const float* __restrict__ q, SealKVPool pool, const int8_t* __restrict__ k_q,
                                         const int8_t* __restrict__ v_q, const uint16_t* __restrict__ k_scale,
                                         const uint16_t* __restrict__ v_scale, const int32_t* __restrict__ page_table,
                                         const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap,
                                         int n_head, int page_size, int ablate, const uint16_t* __restrict__ lut,
                                         float* __restrict__ attn) {
    const int qh = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int h = qh / (n_head / 2);
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int width = st[kStepWidth];
    const int n_kv = st[kStepNKv];
    int nsel = width < cap ? width : cap;
    if (nsel < 0) nsel = 0;

    const float qd = q[((size_t) qi * n_head + qh) * kHeadDim + d];
    float m = -1.0e30f;
    float l = 0.f;
    float o = 0.f;
    const float scale = 0.0625f;
    __shared__ float red[256];

    for (int i = 0; i < nsel; ++i) {
        const int t = ids[(size_t) qi * cap + i];
        if (t < 0 || t >= n_kv) continue;
        float kv;
        if (ablate == 1) kv = load_int8_side(k_q, k_scale, page_table, t, h, d, page_size);
        else kv = load_sealkv_side(pool, false, t, h, d, lut);
        red[d] = qd * kv;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (d < off) red[d] += red[d + off];
            __syncthreads();
        }
        const float score = red[0] * scale;
        float vv;
        if (ablate == 2) vv = load_int8_side(v_q, v_scale, page_table, t, h, d, page_size);
        else vv = load_sealkv_side(pool, true, t, h, d, lut);
        const float m2 = fmaxf(m, score);
        const float alpha = (m > -1.0e29f) ? expf(m - m2) : 0.f;
        const float w = expf(score - m2);
        o = o * alpha + w * vv;
        l = l * alpha + w;
        m = m2;
        __syncthreads();
    }
    attn[((size_t) qi * n_head + qh) * kHeadDim + d] = (l > 0.f) ? (o / l) : 0.f;
}

int dev_idx() {
    int dev = 0;
    cudaGetDevice(&dev);
    return (dev >= 0 && dev < kMaxDevs) ? dev : 0;
}

bool ensure_lut(bool capturing) {
    const int di = dev_idx();
    if (g_lut[di]) return true;
    if (capturing) {
        std::fprintf(stderr, "sealkv ablate: LUT missing during capture\n");
        return false;
    }
    if (cudaMalloc(&g_lut[di], sizeof(kSealKVCodebookF16)) != cudaSuccess ||
        cudaMemcpy(g_lut[di], kSealKVCodebookF16, sizeof(kSealKVCodebookF16), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "sealkv ablate: LUT upload failed\n");
        return false;
    }
    return true;
}

}  // namespace

void sealkv_set_ablate(int mode) { g_ablate = mode; }
int sealkv_ablate() { return g_ablate; }

bool sealkv_ablate_prepare() {
    if (g_ablate == 0) return true;
    return ensure_lut(false);
}

void qsa_sealkv_ablate_attn_batch(const float* q, const SealKVPool& pool, const int8_t* k_q, const int8_t* v_q,
                                  const uint16_t* k_scale, const uint16_t* v_scale, const int32_t* page_table,
                                  const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                  float* attn, int n_q, void* stream) {
    if (n_q <= 0 || g_ablate == 0) return;
    auto* cs = (cudaStream_t) stream;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(cs, &cap_st);
    if (!ensure_lut(cap_st == cudaStreamCaptureStatusActive)) return;
    dim3 grid((unsigned) s.n_head, (unsigned) n_q);
    sealkv_ablate_attn_kernel<<<grid, kHeadDim, 0, cs>>>(
        q, pool, k_q, v_q, k_scale, v_scale, page_table, ids, steps, (int) cap, (int) s.n_head, (int) s.page_size,
        g_ablate, g_lut[dev_idx()], attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "sealkv ablate attn: %s\n", cudaGetErrorString(e));
}

}  // namespace strata::kernels
