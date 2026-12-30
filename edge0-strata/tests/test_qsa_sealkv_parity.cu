// Gate 2: fused SealKV attention vs dequantized FP32 reference on synthetic pools.
#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/kv_sealkv_codec.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::kernels;

static int g_fail = 0;

static float bf16f(uint16_t x) {
    __nv_bfloat16 b;
    std::memcpy(&b, &x, 2);
    return __bfloat162float(b);
}

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

static void fail_case(const std::string& name, const std::string& detail) {
    std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), detail.c_str());
    ++g_fail;
}

static void ok_case(const std::string& name, const std::string& detail) {
    std::printf("ok   %s  %s\n", name.c_str(), detail.c_str());
}

static float mean_at(const uint8_t* rec, int mean_bits, int d) {
    const float m = bf16f((uint16_t) rec[0] | ((uint16_t) rec[1] << 8));
    if (mean_bits == 8) return m * ((float) rec[4 + d] - 128.f) / 128.f;
    const uint8_t b = rec[4 + (d >> 1)];
    const int u = (d & 1) ? (b >> 4) : (b & 0xF);
    return m * ((float) u - 8.f) / 8.f;
}

static void reconstruct_kv(const SealKVPool& pool, int N, std::vector<float>& K, std::vector<float>& V) {
    const auto& p = pool.params;
    const int rec = sealkv_mean_record_bytes(p.mean_bits);
    const int sealed = pool.host_sealed;
    const int P = p.sink < N ? p.sink : N;
    K.assign((size_t) N * 2 * 256, 0.f);
    V.assign((size_t) N * 2 * 256, 0.f);

    std::vector<uint16_t> sinkk((size_t) p.sink * 2 * 256), sinkv(sinkk.size());
    std::vector<uint16_t> wink((size_t) p.window * 2 * 256), winv(wink.size());
    ck(cudaMemcpy(sinkk.data(), pool.sink_k, sinkk.size() * 2, cudaMemcpyDeviceToHost), "sinkk");
    ck(cudaMemcpy(sinkv.data(), pool.sink_v, sinkv.size() * 2, cudaMemcpyDeviceToHost), "sinkv");
    ck(cudaMemcpy(wink.data(), pool.win_k, wink.size() * 2, cudaMemcpyDeviceToHost), "wink");
    ck(cudaMemcpy(winv.data(), pool.win_v, winv.size() * 2, cudaMemcpyDeviceToHost), "winv");

    const int n_mid = sealed > p.sink ? sealed - p.sink : 0;
    std::vector<float> kres, vres;
    std::vector<uint16_t> ksc, vsc;
    std::vector<uint8_t> kmean, vmean;
    if (n_mid > 0) {
        const int nvec = n_mid * 2;
        uint8_t *dc = nullptr, *dp = nullptr;
        float* dout = nullptr;
        ck(cudaMalloc(&dc, (size_t) nvec * 128), "dc");
        ck(cudaMalloc(&dp, (size_t) nvec), "dp");
        ck(cudaMalloc(&dout, (size_t) nvec * 256 * 4), "dout");
        std::vector<uint8_t> codes((size_t) nvec * 128), pref((size_t) nvec);
        ck(cudaMemcpy(codes.data(), pool.mid_k_codes, codes.size(), cudaMemcpyDeviceToHost), "kcodes");
        ck(cudaMemcpy(pref.data(), pool.mid_k_prefix, pref.size(), cudaMemcpyDeviceToHost), "kpref");
        ck(cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice), "kcodesH");
        ck(cudaMemcpy(dp, pref.data(), pref.size(), cudaMemcpyHostToDevice), "kprefH");
        sealkv::decode_trellis_batch(dc, dp, nvec, dout, nullptr);
        kres.resize((size_t) nvec * 256);
        ck(cudaMemcpy(kres.data(), dout, kres.size() * 4, cudaMemcpyDeviceToHost), "kres");
        ck(cudaMemcpy(codes.data(), pool.mid_v_codes, codes.size(), cudaMemcpyDeviceToHost), "vcodes");
        ck(cudaMemcpy(pref.data(), pool.mid_v_prefix, pref.size(), cudaMemcpyDeviceToHost), "vpref");
        ck(cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice), "vcodesH");
        ck(cudaMemcpy(dp, pref.data(), pref.size(), cudaMemcpyHostToDevice), "vprefH");
        sealkv::decode_trellis_batch(dc, dp, nvec, dout, nullptr);
        vres.resize((size_t) nvec * 256);
        ck(cudaMemcpy(vres.data(), dout, vres.size() * 4, cudaMemcpyDeviceToHost), "vres");
        cudaFree(dc);
        cudaFree(dp);
        cudaFree(dout);
        ksc.resize((size_t) nvec);
        vsc.resize((size_t) nvec);
        ck(cudaMemcpy(ksc.data(), pool.mid_k_scales, ksc.size() * 2, cudaMemcpyDeviceToHost), "ksc");
        ck(cudaMemcpy(vsc.data(), pool.mid_v_scales, vsc.size() * 2, cudaMemcpyDeviceToHost), "vsc");
        const int nblk = (n_mid + p.block - 1) / p.block;
        kmean.resize((size_t) nblk * 2 * rec);
        vmean.resize(kmean.size());
        ck(cudaMemcpy(kmean.data(), pool.mid_k_means, kmean.size(), cudaMemcpyDeviceToHost), "kmean");
        ck(cudaMemcpy(vmean.data(), pool.mid_v_means, vmean.size(), cudaMemcpyDeviceToHost), "vmean");
    }

    for (int t = 0; t < N; ++t) {
        for (int h = 0; h < 2; ++h) {
            float* kd = K.data() + ((size_t) t * 2 + h) * 256;
            float* vd = V.data() + ((size_t) t * 2 + h) * 256;
            if (t < P || t >= sealed || t < p.sink) {
                const uint16_t* ks;
                const uint16_t* vs;
                if (t < P) {
                    ks = sinkk.data() + ((size_t) t * 2 + h) * 256;
                    vs = sinkv.data() + ((size_t) t * 2 + h) * 256;
                } else {
                    const int slot = t % p.window;
                    ks = wink.data() + ((size_t) slot * 2 + h) * 256;
                    vs = winv.data() + ((size_t) slot * 2 + h) * 256;
                }
                for (int d = 0; d < 256; ++d) {
                    kd[d] = bf16f(ks[d]);
                    vd[d] = bf16f(vs[d]);
                }
            } else {
                const int t_mid = t - p.sink;
                const int j = t_mid / p.block;
                const uint8_t* kr = kmean.data() + ((size_t) j * 2 + h) * rec;
                const uint8_t* vr = vmean.data() + ((size_t) j * 2 + h) * rec;
                const float ka = bf16f(ksc[(size_t) t_mid * 2 + h]);
                const float va = bf16f(vsc[(size_t) t_mid * 2 + h]);
                const float* kdec = kres.data() + ((size_t) t_mid * 2 + h) * 256;
                const float* vdec = vres.data() + ((size_t) t_mid * 2 + h) * 256;
                for (int d = 0; d < 256; ++d) {
                    kd[d] = mean_at(kr, p.mean_bits, d) + ka * kdec[d];
                    vd[d] = mean_at(vr, p.mean_bits, d) + va * vdec[d];
                }
            }
        }
    }
}

static void ref_attend(const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V,
                       const std::vector<int32_t>& ids, int nsel, int N, std::vector<float>& out) {
    out.assign(24 * 256, 0.f);
    const float scale = 0.0625f;
    for (int qh = 0; qh < 24; ++qh) {
        const int kv = qh / 12;
        std::vector<float> sc;
        std::vector<int> live;
        float mx = -1e30f;
        for (int i = 0; i < nsel; ++i) {
            const int t = ids[(size_t) i];
            if (t < 0 || t >= N) continue;
            float s = 0.f;
            const float* q = Q.data() + (size_t) qh * 256;
            const float* k = K.data() + ((size_t) t * 2 + kv) * 256;
            for (int d = 0; d < 256; ++d) s += q[d] * k[d];
            s *= scale;
            sc.push_back(s);
            live.push_back(t);
            if (s > mx) mx = s;
        }
        if (live.empty()) continue;
        float l = 0.f;
        std::vector<float> w(sc.size());
        for (size_t i = 0; i < sc.size(); ++i) {
            w[i] = std::exp(sc[i] - mx);
            l += w[i];
        }
        float* o = out.data() + (size_t) qh * 256;
        for (size_t i = 0; i < live.size(); ++i) {
            const float* v = V.data() + ((size_t) live[i] * 2 + kv) * 256;
            const float wi = w[i] / l;
            for (int d = 0; d < 256; ++d) o[d] += wi * v[d];
        }
    }
}

struct Case {
    int N = 0;
    int mean_bits = 8;
    int cap = 0;
    std::vector<int32_t> ids;
    int width = 0;
    const char* tag = "";
};

static void run_case(const Case& c) {
    SealKVParams p;
    p.mean_bits = c.mean_bits;
    const int max_ctx = c.N < 512 ? 512 : c.N;
    void* base = nullptr;
    ck(cudaMalloc(&base, sealkv_pool_bytes(max_ctx, p)), "pool");
    SealKVPool pool;
    sealkv_pool_bind(pool, base, max_ctx, 0, p);
    sealkv_pool_zero(pool, nullptr);

    std::vector<float> K((size_t) c.N * 2 * 256), V((size_t) c.N * 2 * 256), Q(24 * 256);
    for (size_t i = 0; i < K.size(); ++i) {
        K[i] = std::sin(0.001f * (float) i);
        V[i] = std::cos(0.0013f * (float) i);
    }
    for (int i = 0; i < 24 * 256; ++i) Q[i] = std::sin(0.002f * (float) i);

    float *dK = nullptr, *dV = nullptr, *dQ = nullptr, *dA = nullptr;
    int32_t *dIds = nullptr, *dStep = nullptr;
    ck(cudaMalloc(&dK, K.size() * 4), "dK");
    ck(cudaMalloc(&dV, V.size() * 4), "dV");
    ck(cudaMalloc(&dQ, Q.size() * 4), "dQ");
    ck(cudaMalloc(&dA, 24 * 256 * 4), "dA");
    ck(cudaMalloc(&dIds, (size_t) c.cap * 4), "dIds");
    ck(cudaMalloc(&dStep, kStepCount * 4), "dStep");
    ck(cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice), "V");
    ck(cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice), "Q");

    sealkv_append_span(pool, dK, dV, 0, c.N, nullptr);
    sealkv_set_committed(pool, c.N, nullptr);
    sealkv_seal_ready(pool, nullptr, nullptr);
    sealkv_sync_host(pool);
    int expect_sealed = p.sink;
    while (expect_sealed + p.block <= c.N - p.seal_dist) expect_sealed += p.block;

    sealkv_rotate_q(dQ, 24, 0, nullptr);
    std::vector<float> Qr(24 * 256);
    ck(cudaMemcpy(Qr.data(), dQ, Qr.size() * 4, cudaMemcpyDeviceToHost), "Qr");

    std::vector<int32_t> ids = c.ids;
    ids.resize((size_t) c.cap, -1);
    std::vector<int32_t> step(kStepCount, 0);
    step[kStepPos] = c.N - 1;
    step[kStepNKv] = c.N;
    step[kStepNBid] = c.N / 4;
    step[kStepWidth] = c.width;
    ck(cudaMemcpy(dIds, ids.data(), (size_t) c.cap * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(dStep, step.data(), kStepCount * 4, cudaMemcpyHostToDevice), "step");

    qsa_sealkv_k4v4_attn(dQ, pool, dIds, dStep, c.cap, qsa_real_shapes(), dA, nullptr);
    ck(cudaDeviceSynchronize(), "attn");
    std::vector<float> A(24 * 256);
    ck(cudaMemcpy(A.data(), dA, A.size() * 4, cudaMemcpyDeviceToHost), "A");

    std::vector<float> Kr, Vr, ref;
    reconstruct_kv(pool, c.N, Kr, Vr);
    ref_attend(Qr, Kr, Vr, ids, c.width, c.N, ref);

    float max_abs = 0.f, num = 0.f, den = 0.f;
    bool finite = true;
    for (int i = 0; i < 24 * 256; ++i) {
        finite = finite && std::isfinite(A[(size_t) i]) && std::isfinite(ref[(size_t) i]);
        const float e = std::fabs(A[(size_t) i] - ref[(size_t) i]);
        if (e > max_abs) max_abs = e;
        num += e;
        den += std::fabs(ref[(size_t) i]);
    }
    const float rel = num / (den > 1e-12f ? den : 1e-12f);
    const bool split = c.cap >= 128;
    char detail[256];
    std::snprintf(detail, sizeof detail,
                  "N=%d mean_bits=%d cap=%d width=%d split=%d sealed=%d max_abs=%.3e rel=%.3e", c.N,
                  c.mean_bits, c.cap, c.width, (int) split, pool.host_sealed, max_abs, rel);
    const std::string name = std::string(c.tag) + " N=" + std::to_string(c.N) +
                             " mean_bits=" + std::to_string(c.mean_bits) + " cap=" + std::to_string(c.cap);
    if (!finite || pool.host_sealed != expect_sealed || pool.host_committed != c.N || !(max_abs < 5e-3f) ||
        !(rel < 1e-3f)) {
        fail_case(name, detail);
    } else {
        ok_case(name, detail);
    }

    cudaFree(base);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dQ);
    cudaFree(dA);
    cudaFree(dIds);
    cudaFree(dStep);
}

static std::vector<int32_t> dense_ids(int N) {
    const int width = (int) qsa_selection_width(N, qsa_real_shapes());
    std::vector<int32_t> ids((size_t) width);
    for (int i = 0; i < width; ++i) ids[(size_t) i] = i < N ? i : -1;
    return ids;
}

static std::vector<int32_t> partial_unsorted_ids(int N) {
    std::vector<int32_t> ids;
    const int blk0 = (N >= 272) ? 128 : 0;
    const int blk1 = std::min(N, blk0 + 16);
    for (int t = blk1 - 1; t >= blk0; t -= 2) ids.push_back(t);
    if (N > 1) ids.push_back(0);
    if (N > 20) ids.push_back(N - 1);
    return ids;
}

static int expected_splits(int n_q) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    int sm = 84;
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.multiProcessorCount > 0)
        sm = prop.multiProcessorCount;
    const int total_kv_q = n_q * 2;
    int max_splits = sm / 2;
    if (max_splits > 128) max_splits = 128;
    if (max_splits < 2 || total_kv_q >= max_splits) return 1;
    int num_splits = (sm + total_kv_q - 1) / total_kv_q;
    if (num_splits > max_splits) num_splits = max_splits;
    if (num_splits < 2) num_splits = 1;
    return num_splits;
}

static void run_verify_window(int n_q, int mean_bits, bool partial) {
    const int N = 512;
    SealKVParams p;
    p.mean_bits = mean_bits;
    const int max_ctx = 512;
    void* base = nullptr;
    ck(cudaMalloc(&base, sealkv_pool_bytes(max_ctx, p)), "pool");
    ck(cudaMemset(base, 0, sealkv_pool_bytes(max_ctx, p)), "pool0");
    SealKVPool pool;
    sealkv_pool_bind(pool, base, max_ctx, 0, p);
    sealkv_pool_zero(pool, nullptr);

    std::vector<float> K((size_t) N * 2 * 256), V((size_t) N * 2 * 256), Q((size_t) n_q * 24 * 256);
    for (size_t i = 0; i < K.size(); ++i) {
        K[i] = std::sin(0.001f * (float) i);
        V[i] = std::cos(0.0013f * (float) i);
    }
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = std::sin(0.002f * (float) i + 0.01f * (float) (i % 24));

    float *dK = nullptr, *dV = nullptr, *dQ = nullptr, *dA = nullptr, *dA1 = nullptr;
    int32_t *dIds = nullptr, *dSteps = nullptr, *dIds1 = nullptr, *dStep1 = nullptr;
    const int cap = 512;
    ck(cudaMalloc(&dK, K.size() * 4), "dK");
    ck(cudaMalloc(&dV, V.size() * 4), "dV");
    ck(cudaMalloc(&dQ, Q.size() * 4), "dQ");
    ck(cudaMalloc(&dA, Q.size() * 4), "dA");
    ck(cudaMalloc(&dA1, (size_t) 24 * 256 * 4), "dA1");
    ck(cudaMalloc(&dIds, (size_t) n_q * cap * 4), "dIds");
    ck(cudaMalloc(&dSteps, (size_t) n_q * kStepCount * 4), "dSteps");
    ck(cudaMalloc(&dIds1, (size_t) cap * 4), "dIds1");
    ck(cudaMalloc(&dStep1, kStepCount * 4), "dStep1");
    ck(cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice), "V");
    ck(cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice), "Q");

    sealkv_append_span(pool, dK, dV, 0, N, nullptr);
    sealkv_set_committed(pool, N, nullptr);
    sealkv_seal_ready(pool, nullptr, nullptr);
    sealkv_sync_host(pool);
    if (!qsa_sealkv_k4v4_prepare(qsa_real_shapes())) {
        std::fprintf(stderr, "prepare failed\n");
        std::exit(2);
    }

    for (int qi = 0; qi < n_q; ++qi) sealkv_rotate_q(dQ + (size_t) qi * 24 * 256, 24, 0, nullptr);
    std::vector<float> Qr(Q.size());
    ck(cudaMemcpy(Qr.data(), dQ, Qr.size() * 4, cudaMemcpyDeviceToHost), "Qr");

    std::vector<int32_t> ids((size_t) n_q * cap, -1), steps((size_t) n_q * kStepCount, 0);
    std::vector<int> widths(n_q), nkvs(n_q);
    for (int qi = 0; qi < n_q; ++qi) {
        const int pos = N - n_q + qi;
        const int n_kv = pos + 1;
        const int width = (int) qsa_selection_width(n_kv, qsa_real_shapes());
        widths[qi] = width;
        nkvs[qi] = n_kv;
        steps[(size_t) qi * kStepCount + kStepPos] = pos;
        steps[(size_t) qi * kStepCount + kStepNKv] = n_kv;
        steps[(size_t) qi * kStepCount + kStepNBid] = n_kv / 4;
        steps[(size_t) qi * kStepCount + kStepWidth] = width;
        int32_t* row = ids.data() + (size_t) qi * cap;
        if (!partial) {
            for (int i = 0; i < width; ++i) row[i] = i < n_kv ? i : -1;
            // Future cells of the same verify window must be ignored by the causal n_kv bound.
            if (qi + 1 < n_q && width < cap) row[width] = n_kv;
        } else {
            int w = 0;
            const int blk0 = 128;
            const int blk1 = std::min(n_kv, blk0 + 16);
            for (int t = blk1 - 1; t >= blk0 && w < width; t -= 2) row[w++] = t;
            if (n_kv > 1 && w < width) row[w++] = 0;
            if (n_kv > 20 && w < width) row[w++] = n_kv - 1;
            if (qi + 1 < n_q && w < width) row[w++] = n_kv;  // future, must drop
            widths[qi] = w;
            steps[(size_t) qi * kStepCount + kStepWidth] = w;
        }
    }
    ck(cudaMemcpy(dIds, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(dSteps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "steps");

    qsa_sealkv_k4v4_attn_batch(dQ, pool, dIds, dSteps, cap, qsa_real_shapes(), dA, n_q, nullptr);
    ck(cudaDeviceSynchronize(), "batch");
    std::vector<float> Ab(Q.size());
    ck(cudaMemcpy(Ab.data(), dA, Ab.size() * 4, cudaMemcpyDeviceToHost), "Ab");

    std::vector<float> Kr, Vr;
    reconstruct_kv(pool, N, Kr, Vr);

    float max_abs = 0.f, max_vs_single = 0.f, num = 0.f, den = 0.f;
    bool finite = true;
    for (int qi = 0; qi < n_q; ++qi) {
        ck(cudaMemcpy(dIds1, ids.data() + (size_t) qi * cap, (size_t) cap * 4, cudaMemcpyHostToDevice), "ids1");
        ck(cudaMemcpy(dStep1, steps.data() + (size_t) qi * kStepCount, kStepCount * 4, cudaMemcpyHostToDevice),
           "step1");
        qsa_sealkv_k4v4_attn(dQ + (size_t) qi * 24 * 256, pool, dIds1, dStep1, cap, qsa_real_shapes(), dA1,
                             nullptr);
        ck(cudaDeviceSynchronize(), "single");
        std::vector<float> A1(24 * 256);
        ck(cudaMemcpy(A1.data(), dA1, A1.size() * 4, cudaMemcpyDeviceToHost), "A1");

        std::vector<int32_t> row(ids.begin() + (size_t) qi * cap, ids.begin() + (size_t) qi * cap + cap);
        std::vector<float> ref;
        ref_attend(std::vector<float>(Qr.begin() + (size_t) qi * 24 * 256, Qr.begin() + (size_t) (qi + 1) * 24 * 256),
                   Kr, Vr, row, widths[qi], nkvs[qi], ref);
        for (int i = 0; i < 24 * 256; ++i) {
            const float got = Ab[(size_t) qi * 24 * 256 + i];
            finite = finite && std::isfinite(got) && std::isfinite(ref[(size_t) i]);
            const float e = std::fabs(got - ref[(size_t) i]);
            if (e > max_abs) max_abs = e;
            const float es = std::fabs(got - A1[(size_t) i]);
            if (es > max_vs_single) max_vs_single = es;
            num += e;
            den += std::fabs(ref[(size_t) i]);
        }
    }
    const float rel = num / (den > 1e-12f ? den : 1e-12f);
    char detail[320];
    std::snprintf(detail, sizeof detail,
                  "n_q=%d mean_bits=%d partial=%d splits=%d sealed=%d max_abs=%.3e vs_single=%.3e rel=%.3e", n_q,
                  mean_bits, (int) partial, expected_splits(n_q), pool.host_sealed, max_abs, max_vs_single, rel);
    const std::string name = std::string("verify-window n_q=") + std::to_string(n_q) +
                             " mean_bits=" + std::to_string(mean_bits) + (partial ? " partial" : " dense");
    if (!finite || !(max_abs < 5e-3f) || !(rel < 1e-3f) || !(max_vs_single < 1e-5f) || pool.host_committed != N) {
        fail_case(name, detail);
    } else {
        ok_case(name, detail);
    }

    cudaFree(base);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dQ);
    cudaFree(dA);
    cudaFree(dA1);
    cudaFree(dIds);
    cudaFree(dSteps);
    cudaFree(dIds1);
    cudaFree(dStep1);
}

static void run_draft_reject() {
    const int N = 400;
    const int draft = 3;
    SealKVParams p;
    p.mean_bits = 8;
    const int max_ctx = 512;
    void* base_a = nullptr;
    void* base_b = nullptr;
    ck(cudaMalloc(&base_a, sealkv_pool_bytes(max_ctx, p)), "pa");
    ck(cudaMalloc(&base_b, sealkv_pool_bytes(max_ctx, p)), "pb");
    ck(cudaMemset(base_a, 0, sealkv_pool_bytes(max_ctx, p)), "za");
    ck(cudaMemset(base_b, 0, sealkv_pool_bytes(max_ctx, p)), "zb");
    SealKVPool rejected, clean;
    sealkv_pool_bind(rejected, base_a, max_ctx, 0, p);
    sealkv_pool_bind(clean, base_b, max_ctx, 0, p);
    sealkv_pool_zero(rejected, nullptr);
    sealkv_pool_zero(clean, nullptr);

    std::vector<float> K((size_t) (N + draft) * 2 * 256), V(K.size()), K2(K.size()), V2(K.size());
    for (size_t i = 0; i < K.size(); ++i) {
        K[i] = std::sin(0.003f * (float) i);
        V[i] = std::cos(0.004f * (float) i);
        K2[i] = std::sin(0.005f * (float) i + 1.f);
        V2[i] = std::cos(0.006f * (float) i + 1.f);
    }
    float *dK = nullptr, *dV = nullptr, *dK2 = nullptr, *dV2 = nullptr;
    ck(cudaMalloc(&dK, K.size() * 4), "dK");
    ck(cudaMalloc(&dV, V.size() * 4), "dV");
    ck(cudaMalloc(&dK2, K2.size() * 4), "dK2");
    ck(cudaMalloc(&dV2, V2.size() * 4), "dV2");
    ck(cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice), "V");
    ck(cudaMemcpy(dK2, K2.data(), K2.size() * 4, cudaMemcpyHostToDevice), "K2");
    ck(cudaMemcpy(dV2, V2.data(), V2.size() * 4, cudaMemcpyHostToDevice), "V2");

    auto fill_prefix = [&](SealKVPool& pool) {
        sealkv_append_span(pool, dK, dV, 0, N, nullptr);
        sealkv_set_committed(pool, N, nullptr);
        sealkv_seal_ready(pool, nullptr, nullptr);
    };
    fill_prefix(rejected);
    fill_prefix(clean);

    sealkv_append_span(rejected, dK + (size_t) N * 512, dV + (size_t) N * 512, N, draft, nullptr);
    sealkv_set_committed(rejected, N + draft, nullptr);
    sealkv_seal_ready(rejected, nullptr, nullptr);
    sealkv_rollback(rejected, N, nullptr);
    sealkv_sync_host(rejected);

    // Rejected drafts must not advance sealed_end, and a later accepted span overwrites their window slots.
    sealkv_append_span(rejected, dK2 + (size_t) N * 512, dV2 + (size_t) N * 512, N, draft, nullptr);
    sealkv_set_committed(rejected, N + draft, nullptr);
    sealkv_seal_ready(rejected, nullptr, nullptr);
    sealkv_append_span(clean, dK2 + (size_t) N * 512, dV2 + (size_t) N * 512, N, draft, nullptr);
    sealkv_set_committed(clean, N + draft, nullptr);
    sealkv_seal_ready(clean, nullptr, nullptr);
    sealkv_sync_host(rejected);
    sealkv_sync_host(clean);

    std::vector<float> Kr, Vr, Kc, Vc;
    reconstruct_kv(rejected, N + draft, Kr, Vr);
    reconstruct_kv(clean, N + draft, Kc, Vc);
    float mx = 0.f;
    for (size_t i = 0; i < Kr.size(); ++i) {
        mx = std::fmax(mx, std::fabs(Kr[i] - Kc[i]));
        mx = std::fmax(mx, std::fabs(Vr[i] - Vc[i]));
    }

    std::vector<uint16_t> win_r((size_t) p.window * 2 * 256), win_c(win_r.size());
    ck(cudaMemcpy(win_r.data(), rejected.win_k, win_r.size() * 2, cudaMemcpyDeviceToHost), "wr");
    ck(cudaMemcpy(win_c.data(), clean.win_k, win_c.size() * 2, cudaMemcpyDeviceToHost), "wc");
    int win_mism = 0;
    for (int t = 0; t < draft; ++t) {
        const int slot = (N + t) % p.window;
        for (int d = 0; d < 2 * 256; ++d) {
            if (win_r[(size_t) slot * 2 * 256 + d] != win_c[(size_t) slot * 2 * 256 + d]) ++win_mism;
        }
    }

    char detail[256];
    std::snprintf(detail, sizeof detail,
                  "committed=%d sealed=%d/%d recon_max=%.3e win_mism=%d", rejected.host_committed,
                  rejected.host_sealed, clean.host_sealed, mx, win_mism);
    if (rejected.host_committed != N + draft || rejected.host_sealed != clean.host_sealed || mx > 0.f ||
        win_mism != 0 || rejected.host_committed - rejected.host_sealed > p.window) {
        fail_case("draft-reject overwrite", detail);
    } else {
        ok_case("draft-reject overwrite", detail);
    }

    cudaFree(base_a);
    cudaFree(base_b);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dK2);
    cudaFree(dV2);
}

int main() {
    sealkv::codec_init();
    const int Ns[] = {1, 15, 16, 128, 272, 512, 2051};
    const int bits[] = {4, 8};
    for (int mean_bits : bits) {
        for (int N : Ns) {
            const int width = (int) qsa_selection_width(N, qsa_real_shapes());
            {
                Case c;
                c.N = N;
                c.mean_bits = mean_bits;
                c.cap = width;
                c.ids = dense_ids(N);
                c.width = width;
                c.tag = "dense";
                run_case(c);
            }
            {
                Case c;
                c.N = N;
                c.mean_bits = mean_bits;
                c.cap = width < 128 ? 128 : width;
                c.ids = dense_ids(N);
                c.width = width;
                c.tag = "dense-cap128";
                run_case(c);
            }
            {
                Case c;
                c.N = N;
                c.mean_bits = mean_bits;
                c.ids = partial_unsorted_ids(N);
                c.width = (int) c.ids.size();
                c.cap = c.width < 128 ? 128 : c.width;
                c.tag = "partial-unsorted";
                run_case(c);
            }
        }
    }
    for (int mean_bits : bits) {
        for (int n_q : {2, 3, 4, 5}) {
            run_verify_window(n_q, mean_bits, false);
            run_verify_window(n_q, mean_bits, true);
        }
    }
    run_draft_reject();
    std::printf(g_fail ? "FAILED %d\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
