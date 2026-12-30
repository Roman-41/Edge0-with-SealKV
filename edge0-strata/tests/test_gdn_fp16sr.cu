// PR #2: fp16sr finiteness, zero-noise zeros, bias, clamps, drift, and MTP rollback bits.
#include "strata/kernels/gdn_fp16sr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail = 0;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

static void expect(bool ok, const char* name, const char* detail = "") {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name, detail[0] ? "  " : "", detail);
    if (!ok) ++g_fail;
}

static void roundtrip(const std::vector<float>& x, int layer, int pos, std::vector<float>& y,
                      std::vector<uint16_t>& bits) {
    const int n = (int) x.size();
    float* dx = nullptr;
    void* dh = nullptr;
    ck(cudaMalloc(&dx, (size_t) n * 4), "dx");
    ck(cudaMalloc(&dh, (size_t) n * 2), "dh");
    ck(cudaMemcpy(dx, x.data(), (size_t) n * 4, cudaMemcpyHostToDevice), "h2d");
    strata::kernels::gdn_state_store_fp16sr(dh, dx, n, layer, pos, nullptr);
    strata::kernels::gdn_state_load_fp16sr(dx, dh, n, nullptr);
    y.resize((size_t) n);
    bits.resize((size_t) n);
    ck(cudaMemcpy(y.data(), dx, (size_t) n * 4, cudaMemcpyDeviceToHost), "d2h y");
    ck(cudaMemcpy(bits.data(), dh, (size_t) n * 2, cudaMemcpyDeviceToHost), "d2h bits");
    cudaFree(dx);
    cudaFree(dh);
}

static void check_bias(const char* name, const std::vector<float>& x, int layer, int pos, double bias_lim) {
    std::vector<float> y;
    std::vector<uint16_t> bits;
    roundtrip(x, layer, pos, y, bits);
    double err = 0, bias = 0;
    int bad = 0, zero_noise = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(y[i])) ++bad;
        const double e = (double) y[i] - (double) x[i];
        err += e * e;
        bias += e;
        if (x[i] == 0.f && y[i] != 0.f) ++zero_noise;
    }
    bias /= (double) x.size();
    char detail[160];
    std::snprintf(detail, sizeof detail, "rmse %.3e bias %.3e bad %d zero_noise %d",
                  std::sqrt(err / (double) x.size()), bias, bad, zero_noise);
    expect(bad == 0 && zero_noise == 0 && std::fabs(bias) <= bias_lim, name, detail);
}

int main() {
    // Normal inputs around 1 and a decaying tail that still sits in the normal FP16 range.
    const int n = 8192;
    std::vector<float> normal((size_t) n), sub((size_t) n), zeros((size_t) n);
    for (int i = 0; i < n; ++i) {
        normal[(size_t) i] = 0.25f * std::sin(0.013f * (float) i) + 0.01f * std::cos(0.007f * (float) i);
        if (std::fabs(normal[(size_t) i]) < 6.2e-5f) normal[(size_t) i] = 6.2e-5f;
        sub[(size_t) i] = 2.0e-5f * std::sin(0.017f * (float) i);
        zeros[(size_t) i] = (i & 1) ? 0.f : -0.f;
    }
    check_bias("normal bias", normal, 3, 12345, 1e-5);
    check_bias("subnormal bias", sub, 3, 12345, 1e-7);
    check_bias("zeros stay zero", zeros, 3, 7, 0.0);

    {
        std::vector<float> x = {65504.f, -65504.f, 65520.f, -70000.f, 1.0e5f, -1.0e5f};
        std::vector<float> y;
        std::vector<uint16_t> bits;
        roundtrip(x, 1, 9, y, bits);
        const bool clamp = y[0] == 65504.f && y[1] == -65504.f && y[2] == 65504.f && y[3] == -65504.f &&
                           y[4] == 65504.f && y[5] == -65504.f;
        expect(clamp, "clamp +/-65504 and overflow");
    }
    {
        const float nanv = std::nanf("");
        std::vector<float> x = {nanv, -nanv};
        std::vector<float> y;
        std::vector<uint16_t> bits;
        roundtrip(x, 1, 9, y, bits);
        const bool nan_ok = std::isnan(y[0]) && std::isnan(y[1]) && bits[0] == 0x7E00u && bits[1] == 0x7E00u;
        expect(nan_ok, "NaN becomes canonical qNaN");
    }

    // 0-ULP repeatability: the same (layer, pos, input) must store identical half bits.
    {
        std::vector<float> y1, y2;
        std::vector<uint16_t> b1, b2;
        roundtrip(normal, 5, 100, y1, b1);
        roundtrip(normal, 5, 100, y2, b2);
        expect(b1 == b2 && y1 == y2, "0-ULP repeat of the same store");
    }

    // MTP rollback: speculative stores at pos 40..42, then restore the snapshot and replay only
    // the accepted position 40. The accepted bits must match a path that never wrote the drafts.
    {
        const int m = 4096;
        std::vector<float> base((size_t) m), draft((size_t) m);
        for (int i = 0; i < m; ++i) {
            base[(size_t) i] = 0.1f * std::sin(0.02f * (float) i);
            draft[(size_t) i] = 0.1f * std::cos(0.03f * (float) i);
        }
        float *d0 = nullptr, *d1 = nullptr;
        void *h0 = nullptr, *h1 = nullptr, *hsnap = nullptr;
        ck(cudaMalloc(&d0, (size_t) m * 4), "d0");
        ck(cudaMalloc(&d1, (size_t) m * 4), "d1");
        ck(cudaMalloc(&h0, (size_t) m * 2), "h0");
        ck(cudaMalloc(&h1, (size_t) m * 2), "h1");
        ck(cudaMalloc(&hsnap, (size_t) m * 2), "hsnap");
        ck(cudaMemcpy(d0, base.data(), (size_t) m * 4, cudaMemcpyHostToDevice), "base");
        ck(cudaMemcpy(d1, draft.data(), (size_t) m * 4, cudaMemcpyHostToDevice), "draft");
        strata::kernels::gdn_state_store_fp16sr(hsnap, d0, m, 2, 39, nullptr);

        // Direct accepted path.
        ck(cudaMemcpy(h0, hsnap, (size_t) m * 2, cudaMemcpyDeviceToDevice), "snap0");
        strata::kernels::gdn_state_load_fp16sr(d0, h0, m, nullptr);
        strata::kernels::gdn_state_store_fp16sr(h0, d0, m, 2, 40, nullptr);

        // Speculative window, then rollback to the snapshot and replay the accepted token.
        ck(cudaMemcpy(h1, hsnap, (size_t) m * 2, cudaMemcpyDeviceToDevice), "snap1");
        for (int p = 40; p <= 42; ++p) {
            strata::kernels::gdn_state_load_fp16sr(d1, h1, m, nullptr);
            strata::kernels::gdn_state_store_fp16sr(h1, d1, m, 2, p, nullptr);
        }
        ck(cudaMemcpy(h1, hsnap, (size_t) m * 2, cudaMemcpyDeviceToDevice), "rollback");
        strata::kernels::gdn_state_load_fp16sr(d1, h1, m, nullptr);
        strata::kernels::gdn_state_store_fp16sr(h1, d1, m, 2, 40, nullptr);

        std::vector<uint16_t> a((size_t) m), b((size_t) m);
        ck(cudaMemcpy(a.data(), h0, (size_t) m * 2, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b.data(), h1, (size_t) m * 2, cudaMemcpyDeviceToHost), "b");
        expect(a == b, "MTP rollback replay is 0-ULP");
        cudaFree(d0);
        cudaFree(d1);
        cudaFree(h0);
        cudaFree(h1);
        cudaFree(hsnap);
    }

    // Synthetic drift: 262144 store/load steps of a contractive recurrence.
    {
        const int m = 4096;
        const int steps = 262144;
        std::vector<float> x((size_t) m);
        for (int i = 0; i < m; ++i) x[(size_t) i] = 0.05f * std::sin(0.01f * (float) i);
        float* dx = nullptr;
        void* dh = nullptr;
        ck(cudaMalloc(&dx, (size_t) m * 4), "drift dx");
        ck(cudaMalloc(&dh, (size_t) m * 2), "drift dh");
        ck(cudaMemcpy(dx, x.data(), (size_t) m * 4, cudaMemcpyHostToDevice), "drift h2d");
        strata::kernels::gdn_state_store_fp16sr(dh, dx, m, 4, 0, nullptr);
        for (int t = 1; t < steps; ++t) {
            strata::kernels::gdn_state_load_fp16sr(dx, dh, m, nullptr);
            strata::kernels::gdn_state_store_fp16sr(dh, dx, m, 4, t, nullptr);
        }
        strata::kernels::gdn_state_load_fp16sr(dx, dh, m, nullptr);
        std::vector<float> y((size_t) m);
        ck(cudaMemcpy(y.data(), dx, (size_t) m * 4, cudaMemcpyDeviceToHost), "drift d2h");
        int bad = 0;
        double nrm = 0;
        for (float v : y) {
            if (!std::isfinite(v)) ++bad;
            nrm += (double) v * v;
        }
        char detail[96];
        std::snprintf(detail, sizeof detail, "steps %d bad %d rms %.3e", steps, bad, std::sqrt(nrm / m));
        expect(bad == 0 && nrm > 0.0, "drift 262144 steps stays finite", detail);
        cudaFree(dx);
        cudaFree(dh);
    }

    // apply_fp16sr is the in-place path used when the flag is on.
    {
        strata::kernels::gdn_set_fp16sr(true);
        const int m = 1024;
        std::vector<float> x((size_t) m, 0.3f);
        float* dx = nullptr;
        ck(cudaMalloc(&dx, (size_t) m * 4), "apply dx");
        ck(cudaMemcpy(dx, x.data(), (size_t) m * 4, cudaMemcpyHostToDevice), "apply h2d");
        strata::kernels::gdn_state_apply_fp16sr(dx, m, 6, 11, nullptr);
        std::vector<float> y1((size_t) m), y2((size_t) m);
        ck(cudaMemcpy(y1.data(), dx, (size_t) m * 4, cudaMemcpyDeviceToHost), "apply1");
        ck(cudaMemcpy(dx, x.data(), (size_t) m * 4, cudaMemcpyHostToDevice), "apply reset");
        strata::kernels::gdn_state_apply_fp16sr(dx, m, 6, 11, nullptr);
        ck(cudaMemcpy(y2.data(), dx, (size_t) m * 4, cudaMemcpyDeviceToHost), "apply2");
        int bad = 0;
        for (int i = 0; i < m; ++i) if (!std::isfinite(y1[(size_t) i]) || y1[(size_t) i] != y2[(size_t) i]) ++bad;
        expect(bad == 0, "apply_fp16sr finite and 0-ULP repeat");
        cudaFree(dx);
        strata::kernels::gdn_set_fp16sr(false);
    }

    std::printf(g_fail ? "FAILED %d\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
