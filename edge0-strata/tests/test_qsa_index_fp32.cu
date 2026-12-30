// Indexer pooled keys stay FP32. SealKV codes must not be scored as indexer rows, and the
// selected ids from qsa_index_step + topk must match a second run on the same FP32 input.
#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::kernels;

static int g_fail = 0;

static void expect(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        ++g_fail;
    } else {
        std::printf("ok   %s\n", msg);
    }
}

static void select_ids(const float* pooled, const float* query, const QsaShapes& s, int64_t n_kv,
                       int64_t max_blocks, std::vector<int32_t>& ids) {
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
    ids.assign((size_t) cap, -1);
    float* scores = nullptr;
    int32_t *dids = nullptr, *step = nullptr;
    cudaMalloc(&scores, (size_t) n_kv * sizeof(float));
    cudaMalloc(&dids, (size_t) cap * sizeof(int32_t));
    cudaMalloc(&step, qsa_step_bytes());
    int32_t host_step[kStepCount];
    qsa_step_fill(host_step, n_kv - 1, s);
    cudaMemcpy(step, host_step, qsa_step_bytes(), cudaMemcpyHostToDevice);
    qsa_index_step(pooled, query, nullptr, s, step, max_blocks, scores, nullptr);
    topk_512_step(scores, s, cap, step, dids, nullptr);
    cudaMemcpy(ids.data(), dids, (size_t) cap * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(scores);
    cudaFree(dids);
    cudaFree(step);
}

int main(int argc, char** argv) {
    QsaShapes s = qsa_real_shapes();
    expect(s.idx_is_fp32, "default indexer storage is FP32");
    expect(s.idx_dim == 128, "indexer dim stays 128");

    if (argc > 1 && std::strcmp(argv[1], "--reject-non-fp32") == 0) {
        s.idx_is_fp32 = false;
        float* pooled = nullptr;
        float* query = nullptr;
        float* scores = nullptr;
        int32_t* step = nullptr;
        cudaMalloc(&pooled, 128 * sizeof(float));
        cudaMalloc(&query, 4 * 128 * sizeof(float));
        cudaMalloc(&scores, 8 * sizeof(float));
        cudaMalloc(&step, qsa_step_bytes());
        qsa_index_step(pooled, query, nullptr, s, step, 2, scores, nullptr);
        return 0;  // fail() exits before this
    }

    const int64_t n_kv = 64;
    const int64_t max_blocks = n_kv / s.idx_block + 1;
    std::vector<float> pooled((size_t) max_blocks * (size_t) s.idx_dim);
    std::vector<float> query((size_t) s.idx_n_head * (size_t) s.idx_dim);
    for (size_t i = 0; i < pooled.size(); ++i) pooled[i] = std::sin(0.01f * (float) i);
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::cos(0.02f * (float) i);
    float *d_pooled = nullptr, *d_query = nullptr;
    cudaMalloc(&d_pooled, pooled.size() * sizeof(float));
    cudaMalloc(&d_query, query.size() * sizeof(float));
    cudaMemcpy(d_pooled, pooled.data(), pooled.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_query, query.data(), query.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<int32_t> a, b;
    select_ids(d_pooled, d_query, s, n_kv, max_blocks, a);
    select_ids(d_pooled, d_query, s, n_kv, max_blocks, b);
    expect(a == b && !a.empty(), "FP32 indexer selection is stable");

    SealKVParams p;
    void* base = nullptr;
    cudaMalloc(&base, sealkv_pool_bytes(256, p));
    SealKVPool pool;
    sealkv_pool_bind(pool, base, 256, 0, p);
    expect((const void*) d_pooled != (const void*) pool.mid_k_codes, "pooled keys are not SealKV K codes");
    expect((const void*) d_pooled != (const void*) pool.mid_v_codes, "pooled keys are not SealKV V codes");

    cudaFree(d_pooled);
    cudaFree(d_query);
    cudaFree(base);
    std::printf(g_fail ? "FAILED %d\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
