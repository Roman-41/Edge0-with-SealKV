// Gate 1: SealKV codec unit tests.
#include "strata/kernels/kv_sealkv_codec.hpp"
#include "strata/kernels/kv_sealkv.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::kernels::sealkv;

static int g_fail = 0;

static bool load_npy(const char* path, std::vector<char>& raw, std::vector<int>& shape, char& kind) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    unsigned char ver[2];
    f.read((char*) ver, 2);
    unsigned short hlen = 0;
    f.read((char*) &hlen, 2);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    kind = hdr.find("f4") != std::string::npos ? 'f' : 'u';
    auto p = hdr.find('(');
    auto q = hdr.find(')');
    std::string sh = hdr.substr(p + 1, q - p - 1);
    shape.clear();
    int cur = 0;
    bool in = false;
    for (char c : sh) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (c - '0');
            in = true;
        } else if (in) {
            shape.push_back(cur);
            cur = 0;
            in = false;
        }
    }
    raw.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

static bool open_donor_npy(std::vector<char>& zraw, std::vector<char>& craw, std::vector<int>& zs,
                           std::vector<int>& cs) {
    const char* zpaths[] = {"build_z.npy", "../build_z.npy", "edge0-strata/build_z.npy"};
    const char* cpaths[] = {"build_codes.npy", "../build_codes.npy", "edge0-strata/build_codes.npy"};
    char zk = 0, ck = 0;
    for (int i = 0; i < 3; ++i) {
        if (load_npy(zpaths[i], zraw, zs, zk) && load_npy(cpaths[i], craw, cs, ck)) return true;
    }
    return false;
}

static void expect(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        ++g_fail;
    } else {
        std::printf("ok   %s\n", msg);
    }
}

int main() {
    codec_init();
    std::printf("kCodebookStd = %.9f\n", codebook_std());
    expect(std::fabs(codebook_std() - 1.0979158878f) < 1e-6f, "codebook std from fp16 LUT");

    // RHT orthogonality
    for (int layer = 0; layer < 12; ++layer) {
        for (int h = 0; h < 2; ++h) {
            for (int kv = 0; kv < 2; ++kv) {
                std::vector<float> x(256), y(256), z(256);
                for (int d = 0; d < 256; ++d) x[d] = std::sin(0.01f * (d + 1) * (layer + 1) + h + kv);
                float *dx, *dy, *dz;
                cudaMalloc(&dx, 256 * 4);
                cudaMalloc(&dy, 256 * 4);
                cudaMalloc(&dz, 256 * 4);
                cudaMemcpy(dx, x.data(), 256 * 4, cudaMemcpyHostToDevice);
                rht256_cuda(dx, dy, 1, layer, h, kv, false, nullptr);
                rht256_cuda(dy, dz, 1, layer, h, kv, true, nullptr);
                cudaMemcpy(z.data(), dz, 256 * 4, cudaMemcpyDeviceToHost);
                float mx = 0.f;
                for (int d = 0; d < 256; ++d) mx = std::fmax(mx, std::fabs(z[d] - x[d]));
                char buf[128];
                std::snprintf(buf, sizeof(buf), "RHT ortho layer %d head %d kv %d max %.3e", layer, h, kv, mx);
                expect(mx < 1e-5f, buf);
                cudaFree(dx);
                cudaFree(dy);
                cudaFree(dz);
            }
        }
    }

    // Encode/decode roundtrip including t=0,1,254,255; zero vector; finite
    const int T = 8;
    std::vector<float> z((size_t) T * 256);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < 256; ++d) z[t * 256 + d] = (t == 0) ? 0.f : std::sin(0.02f * (t * 256 + d));
    float* dz;
    uint8_t *codes, *pref;
    float* rec;
    cudaMalloc(&dz, z.size() * 4);
    cudaMalloc(&codes, T * 128);
    cudaMalloc(&pref, T);
    cudaMalloc(&rec, z.size() * 4);
    cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice);
    std::vector<uint8_t> ws(encode_workspace_bytes(T));
    void* dws;
    cudaMalloc(&dws, ws.size());
    encode_trellis_batch(dz, T, codes, pref, dws, nullptr);
    decode_trellis_batch(codes, pref, T, rec, nullptr);
    std::vector<float> href(z.size());
    cudaMemcpy(href.data(), rec, z.size() * 4, cudaMemcpyDeviceToHost);
    bool finite = true;
    for (float v : href) finite = finite && std::isfinite(v);
    expect(finite, "decode finite");
    // zero row stays near zero
    float zmax = 0.f;
    for (int d = 0; d < 256; ++d) zmax = std::fmax(zmax, std::fabs(href[d]));
    expect(zmax < 0.2f, "zero vector decode bounded");

    // second encode must match first (determinism)
    uint8_t *codes2, *pref2;
    cudaMalloc(&codes2, T * 128);
    cudaMalloc(&pref2, T);
    encode_trellis_batch(dz, T, codes2, pref2, dws, nullptr);
    std::vector<uint8_t> c1(T * 128), c2(T * 128), p1(T), p2(T);
    cudaMemcpy(c1.data(), codes, c1.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(c2.data(), codes2, c2.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(p1.data(), pref, T, cudaMemcpyDeviceToHost);
    cudaMemcpy(p2.data(), pref2, T, cudaMemcpyDeviceToHost);
    expect(c1 == c2 && p1 == p2, "encode deterministic / bitwise stable");

    // Donor goldens are unit-scale trellis inputs. BMS scale m is applied before this
    // encode, so a match here is independent of the mean dequant m*(u-128)/128.
    std::vector<char> zraw, craw;
    std::vector<int> zs, cs;
    if (!open_donor_npy(zraw, craw, zs, cs) || zs.empty()) {
        expect(false, "donor npy files present for trellis-kv bitwise check");
    } else {
        const int Td = zs[0];
        float* dz_d;
        uint8_t *codes_d, *pref_d;
        cudaMalloc(&dz_d, zraw.size());
        cudaMalloc(&codes_d, (size_t) Td * 128);
        cudaMalloc(&pref_d, (size_t) Td);
        cudaMemcpy(dz_d, zraw.data(), zraw.size(), cudaMemcpyHostToDevice);
        void* dws_d;
        cudaMalloc(&dws_d, encode_workspace_bytes(Td));
        encode_trellis_batch(dz_d, Td, codes_d, pref_d, dws_d, nullptr);
        std::vector<uint8_t> hc((size_t) Td * 128), hp((size_t) Td);
        cudaMemcpy(hc.data(), codes_d, hc.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(hp.data(), pref_d, hp.size(), cudaMemcpyDeviceToHost);
        int mism = 0;
        const uint8_t* gold = (const uint8_t*) craw.data();
        for (int t = 0; t < Td; ++t) {
            if (hp[t] != gold[t * 129 + 0]) ++mism;
            for (int b = 0; b < 128; ++b)
                if (hc[t * 128 + b] != gold[t * 129 + 1 + b]) ++mism;
        }
        char buf[96];
        std::snprintf(buf, sizeof(buf), "bitwise match trellis-kv (%d vectors, mism %d)", Td, mism);
        expect(mism == 0, buf);
        cudaFree(dz_d);
        cudaFree(codes_d);
        cudaFree(pref_d);
        cudaFree(dws_d);
    }

    strata::kernels::SealKVParams prm;
    expect(strata::kernels::sealkv_validate_params(prm) == nullptr, "default SealKV params valid");
    prm.seal_dist = 16;
    expect(strata::kernels::sealkv_validate_params(prm) != nullptr, "reject seal_dist too small");

    std::printf(g_fail ? "FAILED %d\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
