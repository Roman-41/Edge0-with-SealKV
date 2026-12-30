// Bit-compare CUDA encode against trellis-kv numpy goldens saved as .npy (optional).
#include "strata/kernels/kv_sealkv_codec.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

// Minimal .npy reader for little-endian f32 / u8 C-order arrays.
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

int main() {
    std::vector<char> zraw, craw;
    std::vector<int> zs, cs;
    char zk, ck;
    if (!load_npy("build_z.npy", zraw, zs, zk) || !load_npy("build_codes.npy", craw, cs, ck)) {
        std::fprintf(stderr, "skip: donor npy files missing\n");
        return 77;
    }
    const int T = zs[0];
    strata::kernels::sealkv::codec_init();
    float* dz;
    uint8_t *codes, *pref;
    cudaMalloc(&dz, zraw.size());
    cudaMalloc(&codes, T * 128);
    cudaMalloc(&pref, T);
    cudaMemcpy(dz, zraw.data(), zraw.size(), cudaMemcpyHostToDevice);
    void* ws;
    cudaMalloc(&ws, strata::kernels::sealkv::encode_workspace_bytes(T));
    strata::kernels::sealkv::encode_trellis_batch(dz, T, codes, pref, ws, nullptr);
    std::vector<uint8_t> hc(T * 128), hp(T);
    cudaMemcpy(hc.data(), codes, hc.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hp.data(), pref, T, cudaMemcpyDeviceToHost);
    // donor packed layout: byte0 = prefix, bytes 1..128 = symbols (129 B)
    int mism = 0;
    const uint8_t* gold = (const uint8_t*) craw.data();
    for (int t = 0; t < T; ++t) {
        if (hp[t] != gold[t * 129 + 0]) ++mism;
        for (int b = 0; b < 128; ++b)
            if (hc[t * 128 + b] != gold[t * 129 + 1 + b]) ++mism;
    }
    std::printf(mism ? "FAIL donor mismatches %d\n" : "ok   bitwise match trellis-kv (%d vectors)\n",
                mism ? mism : T);
    return mism ? 1 : 0;
}
