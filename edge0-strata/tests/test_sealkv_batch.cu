#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/qsa.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace strata::kernels;

int main() {
    const int N = 272, nq = 16;
    SealKVParams p;
    void* base = nullptr;
    cudaMalloc(&base, sealkv_pool_bytes(512, p));
    SealKVPool pool;
    sealkv_pool_bind(pool, base, 512, 0, p);
    sealkv_pool_zero(pool, nullptr);
    std::vector<float> K((size_t) N * 512), V((size_t) N * 512), Q((size_t) nq * 24 * 256);
    for (size_t i = 0; i < K.size(); ++i) {
        K[i] = std::sin(0.01f * i);
        V[i] = std::cos(0.013f * i);
    }
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = std::sin(0.017f * i);
    float *dK, *dV, *dQ, *dA1, *dAb;
    cudaMalloc(&dK, K.size() * 4);
    cudaMalloc(&dV, V.size() * 4);
    cudaMalloc(&dQ, Q.size() * 4);
    cudaMalloc(&dA1, Q.size() * 4);
    cudaMalloc(&dAb, Q.size() * 4);
    cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice);
    for (int p0 = 0; p0 < N; p0 += 64) {
        int T = p0 + 64 <= N ? 64 : N - p0;
        sealkv_append_span(pool, dK + p0 * 512, dV + p0 * 512, p0, T, nullptr);
        sealkv_set_committed(pool, p0 + T, nullptr);
        sealkv_seal_ready(pool, nullptr, nullptr);
    }
    for (int i = 0; i < nq; ++i) sealkv_rotate_q(dQ + i * 24 * 256, 24, 0, nullptr);
    const int cap = (int) qsa_selection_width(N, qsa_real_shapes());
    std::vector<int32_t> ids((size_t) nq * cap), steps((size_t) nq * kStepCount);
    for (int q = 0; q < nq; ++q) {
        int pos = N - nq + q;
        steps[q * kStepCount + kStepPos] = pos;
        steps[q * kStepCount + kStepNKv] = pos + 1;
        steps[q * kStepCount + kStepNBid] = (pos + 1) / 4;
        steps[q * kStepCount + kStepWidth] = (int) qsa_selection_width(pos + 1, qsa_real_shapes());
        int w = steps[q * kStepCount + kStepWidth];
        for (int i = 0; i < cap; ++i) ids[q * cap + i] = i < w ? i : -1;
    }
    int32_t *dIds, *dSteps;
    cudaMalloc(&dIds, ids.size() * 4);
    cudaMalloc(&dSteps, steps.size() * 4);
    cudaMemcpy(dIds, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSteps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice);
    qsa_sealkv_k4v4_attn_batch(dQ, pool, dIds, dSteps, cap, qsa_real_shapes(), dAb, nq, nullptr);
    for (int q = 0; q < nq; ++q)
        qsa_sealkv_k4v4_attn(dQ + q * 24 * 256, pool, dIds + q * cap, dSteps + q * kStepCount, cap,
                             qsa_real_shapes(), dA1 + q * 24 * 256, nullptr);
    std::vector<float> A1(Q.size()), Ab(Q.size());
    cudaMemcpy(A1.data(), dA1, A1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(Ab.data(), dAb, Ab.size() * 4, cudaMemcpyDeviceToHost);
    float mx = 0;
    for (size_t i = 0; i < A1.size(); ++i) mx = std::fmax(mx, std::fabs(A1[i] - Ab[i]));
    std::printf("batch vs single max_abs=%.6g sealed=%d\n", mx, pool.host_sealed);
    return mx < 1e-5f ? 0 : 1;
}
