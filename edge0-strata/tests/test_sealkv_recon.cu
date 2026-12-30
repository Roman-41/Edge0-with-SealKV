// Reconstruct sealed KV and compare fused attention against a dense FP32 reference.
#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/kv_sealkv_codec.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::kernels;

static float bf16f(uint16_t x) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = x;
    return __bfloat162float(b);
}

int main() {
    const int N = 280;
    SealKVParams p;
    const int max_ctx = 512;
    void* base = nullptr;
    cudaMalloc(&base, sealkv_pool_bytes(max_ctx, p));
    SealKVPool pool;
    sealkv_pool_bind(pool, base, max_ctx, 0, p);
    sealkv_pool_zero(pool, nullptr);

    std::vector<float> K((size_t) N * 2 * 256), V((size_t) N * 2 * 256), Q(24 * 256);
    for (size_t i = 0; i < K.size(); ++i) {
        K[i] = std::sin(0.01f * (float) i);
        V[i] = std::cos(0.013f * (float) i);
    }
    for (int i = 0; i < 24 * 256; ++i) Q[i] = std::sin(0.017f * (float) i);

    float *dK, *dV, *dQ, *dA;
    cudaMalloc(&dK, K.size() * 4);
    cudaMalloc(&dV, V.size() * 4);
    cudaMalloc(&dQ, Q.size() * 4);
    cudaMalloc(&dA, 24 * 256 * 4);
    cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice);

    // Prefill-style chunks of 64, then seal, matching the engine.
    for (int p0 = 0; p0 < N; p0 += 64) {
        const int T = (p0 + 64 <= N) ? 64 : (N - p0);
        sealkv_append_span(pool, dK + (size_t) p0 * 2 * 256, dV + (size_t) p0 * 2 * 256, p0, T, nullptr);
        sealkv_set_committed(pool, p0 + T, nullptr);
        sealkv_seal_ready(pool, nullptr, nullptr);
    }
    sealkv_sync_host(pool);
    std::printf("committed=%d sealed=%d\n", pool.host_committed, pool.host_sealed);

    // Reconstruct rotated K/V for head 0 into host buffers.
    std::vector<float> Kr((size_t) N * 256), Vr((size_t) N * 256);
    std::vector<uint16_t> sinkk(128 * 2 * 256), wink(256 * 2 * 256);
    cudaMemcpy(sinkk.data(), pool.sink_k, sinkk.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(wink.data(), pool.win_k, wink.size() * 2, cudaMemcpyDeviceToHost);

    auto load_bf16_row = [&](const std::vector<uint16_t>& buf, int row, int head, float* out) {
        for (int d = 0; d < 256; ++d) out[d] = bf16f(buf[((size_t) row * 2 + head) * 256 + d]);
    };

    float max_k_err = 0.f, max_v_err = 0.f;
    std::vector<float> Krot((size_t) N * 2 * 256), Vrot((size_t) N * 2 * 256);
    {
        float *rk, *rv;
        cudaMalloc(&rk, Krot.size() * 4);
        cudaMalloc(&rv, Vrot.size() * 4);
        for (int t = 0; t < N; ++t) {
            for (int h = 0; h < 2; ++h) {
                sealkv::rht256_cuda(dK + ((size_t) t * 2 + h) * 256, rk + ((size_t) t * 2 + h) * 256, 1, 0, h, 0,
                                    false, nullptr);
                sealkv::rht256_cuda(dV + ((size_t) t * 2 + h) * 256, rv + ((size_t) t * 2 + h) * 256, 1, 0, h, 1,
                                    false, nullptr);
            }
        }
        cudaMemcpy(Krot.data(), rk, Krot.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(Vrot.data(), rv, Vrot.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(rk);
        cudaFree(rv);
    }
    for (int t = 0; t < N; ++t) {
        float* kdst = Kr.data() + (size_t) t * 256;
        float* vdst = Vr.data() + (size_t) t * 256;
        if (t < p.sink) {
            load_bf16_row(sinkk, t, 0, kdst);
            std::vector<uint16_t> sinkv(128 * 2 * 256);
            cudaMemcpy(sinkv.data(), pool.sink_v, sinkv.size() * 2, cudaMemcpyDeviceToHost);
            load_bf16_row(sinkv, t, 0, vdst);
        } else if (t < pool.host_sealed) {
            const int t_mid = t - p.sink;
            const int j = t_mid / 16;
            uint8_t rec[272];
            cudaMemcpy(rec, pool.mid_k_means + ((size_t) j * 2 + 0) * 272, 272, cudaMemcpyDeviceToHost);
            const float m = bf16f((uint16_t) rec[0] | ((uint16_t) rec[1] << 8));
            uint8_t codes[128], pref = 0;
            uint16_t sc = 0;
            cudaMemcpy(codes, pool.mid_k_codes + ((size_t) t_mid * 2 + 0) * 128, 128, cudaMemcpyDeviceToHost);
            cudaMemcpy(&pref, pool.mid_k_prefix + (size_t) t_mid * 2 + 0, 1, cudaMemcpyDeviceToHost);
            cudaMemcpy(&sc, pool.mid_k_scales + (size_t) t_mid * 2 + 0, 2, cudaMemcpyDeviceToHost);
            uint8_t *dc, *dp;
            float* dout;
            cudaMalloc(&dc, 128);
            cudaMalloc(&dp, 1);
            cudaMalloc(&dout, 256 * 4);
            cudaMemcpy(dc, codes, 128, cudaMemcpyHostToDevice);
            cudaMemcpy(dp, &pref, 1, cudaMemcpyHostToDevice);
            sealkv::decode_trellis_batch(dc, dp, 1, dout, nullptr);
            std::vector<float> r(256);
            cudaMemcpy(r.data(), dout, 256 * 4, cudaMemcpyDeviceToHost);
            const float a = bf16f(sc);
            for (int d = 0; d < 256; ++d) kdst[d] = m * ((float) rec[4 + d] - 128.f) / 128.f + a * r[d];
            cudaFree(dc);
            cudaFree(dp);
            cudaFree(dout);

            cudaMemcpy(rec, pool.mid_v_means + ((size_t) j * 2 + 0) * 272, 272, cudaMemcpyDeviceToHost);
            const float mv = bf16f((uint16_t) rec[0] | ((uint16_t) rec[1] << 8));
            cudaMemcpy(codes, pool.mid_v_codes + ((size_t) t_mid * 2 + 0) * 128, 128, cudaMemcpyDeviceToHost);
            cudaMemcpy(&pref, pool.mid_v_prefix + (size_t) t_mid * 2 + 0, 1, cudaMemcpyDeviceToHost);
            cudaMemcpy(&sc, pool.mid_v_scales + (size_t) t_mid * 2 + 0, 2, cudaMemcpyDeviceToHost);
            cudaMalloc(&dc, 128);
            cudaMalloc(&dp, 1);
            cudaMalloc(&dout, 256 * 4);
            cudaMemcpy(dc, codes, 128, cudaMemcpyHostToDevice);
            cudaMemcpy(dp, &pref, 1, cudaMemcpyHostToDevice);
            sealkv::decode_trellis_batch(dc, dp, 1, dout, nullptr);
            cudaMemcpy(r.data(), dout, 256 * 4, cudaMemcpyDeviceToHost);
            const float av = bf16f(sc);
            for (int d = 0; d < 256; ++d) vdst[d] = mv * ((float) rec[4 + d] - 128.f) / 128.f + av * r[d];
            cudaFree(dc);
            cudaFree(dp);
            cudaFree(dout);
        } else {
            load_bf16_row(wink, t % p.window, 0, kdst);
            std::vector<uint16_t> winv(256 * 2 * 256);
            cudaMemcpy(winv.data(), pool.win_v, winv.size() * 2, cudaMemcpyDeviceToHost);
            load_bf16_row(winv, t % p.window, 0, vdst);
        }
        for (int d = 0; d < 256; ++d) {
            const float ek = std::fabs(kdst[d] - Krot[((size_t) t * 2 + 0) * 256 + d]);
            const float ev = std::fabs(vdst[d] - Vrot[((size_t) t * 2 + 0) * 256 + d]);
            if (ek > max_k_err) max_k_err = ek;
            if (ev > max_v_err) max_v_err = ev;
        }
    }
    std::printf("recon vs rotated KV: max_k=%.6g max_v=%.6g\n", max_k_err, max_v_err);
    std::printf("t128 K orig");
    for (int d = 0; d < 8; ++d) std::printf(" %.4f", Krot[((size_t) 128 * 2) * 256 + d]);
    std::printf("\nt128 K recon");
    for (int d = 0; d < 8; ++d) std::printf(" %.4f", Kr[128 * 256 + d]);
    std::printf("\nt10 K orig");
    for (int d = 0; d < 8; ++d) std::printf(" %.4f", Krot[((size_t) 10 * 2) * 256 + d]);
    std::printf("\nt10 K sink");
    for (int d = 0; d < 8; ++d) std::printf(" %.4f", Kr[10 * 256 + d]);
    std::printf("\n");
    {
        uint16_t sc = 0;
        uint8_t rec[272];
        cudaMemcpy(&sc, pool.mid_k_scales + 0, 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(rec, pool.mid_k_means, 272, cudaMemcpyDeviceToHost);
        std::printf("block0 k scale=%.6g mean_m=%.6g u0=%d\n", bf16f(sc),
                    bf16f((uint16_t) rec[0] | ((uint16_t) rec[1] << 8)), (int) rec[4]);
        double se = 0, so = 0;
        for (int t = 128; t < 144; ++t)
            for (int d = 0; d < 256; ++d) {
                const double o = Krot[((size_t) t * 2) * 256 + d];
                const double r = Kr[(size_t) t * 256 + d];
                se += (r - o) * (r - o);
                so += o * o;
            }
        std::printf("sealed K rel_rms=%.6g\n", std::sqrt(se / so));
    }

    // Rotate Q heads that share KV head 0 (q heads 0..11).
    cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice);
    sealkv_rotate_q(dQ, 24, 0, nullptr);
    std::vector<float> Qr(24 * 256);
    cudaMemcpy(Qr.data(), dQ, Qr.size() * 4, cudaMemcpyDeviceToHost);

    const int cap = (int) qsa_selection_width(N, qsa_real_shapes());
    std::vector<int32_t> ids(cap), step(kStepCount, 0);
    step[kStepPos] = N - 1;
    step[kStepNKv] = N;
    step[kStepNBid] = N / 4;
    step[kStepWidth] = cap;
    for (int i = 0; i < cap; ++i) ids[i] = i < N ? i : -1;
    int32_t *dIds, *dStep;
    cudaMalloc(&dIds, cap * 4);
    cudaMalloc(&dStep, kStepCount * 4);
    cudaMemcpy(dIds, ids.data(), cap * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dStep, step.data(), kStepCount * 4, cudaMemcpyHostToDevice);
    qsa_sealkv_k4v4_attn(dQ, pool, dIds, dStep, cap, qsa_real_shapes(), dA, nullptr);
    std::vector<float> Af(24 * 256);
    cudaMemcpy(Af.data(), dA, Af.size() * 4, cudaMemcpyDeviceToHost);

    // Dense reference for q head 0 vs reconstructed KV of kv head 0.
    const float scale = 1.f / std::sqrt(256.f);
    std::vector<float> scores(N), ref(256, 0.f);
    float m = -1e30f;
    for (int t = 0; t < N; ++t) {
        float s = 0.f;
        for (int d = 0; d < 256; ++d) s += Qr[d] * Kr[(size_t) t * 256 + d];
        scores[t] = s * scale;
        if (scores[t] > m) m = scores[t];
    }
    float l = 0.f;
    for (int t = 0; t < N; ++t) {
        const float w = std::exp(scores[t] - m);
        l += w;
        for (int d = 0; d < 256; ++d) ref[d] += w * Vr[(size_t) t * 256 + d];
    }
    float max_abs = 0.f, rms = 0.f;
    for (int d = 0; d < 256; ++d) {
        ref[d] /= l;
        const float e = std::fabs(Af[d] - ref[d]);
        if (e > max_abs) max_abs = e;
        rms += e * e;
    }
    rms = std::sqrt(rms / 256.f);
    std::printf("fused vs recon attn: max_abs=%.6g rms=%.6g\n", max_abs, rms);
    const bool ok = max_abs < 5e-3f;
    std::printf(ok ? "ALL PASSED\n" : "FAILED\n");
    return ok ? 0 : 1;
}
