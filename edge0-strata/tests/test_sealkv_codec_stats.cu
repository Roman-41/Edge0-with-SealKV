// Codec statistics on dumped Edge0 K/V rows, Gaussian controls, and BMS outliers.
#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/kv_sealkv_codec.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;
using namespace strata::kernels::sealkv;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

static float bf16_round(float x) {
    const __nv_bfloat16 b = __float2bfloat16(x);
    return __bfloat162float(b);
}

struct Moments {
    double mean = 0, std = 0, skew = 0, kurt = 0;
    double p99 = 0, p999 = 0, p9999 = 0;
    double outside = 0;
    int n = 0;
};

static Moments moments_of(std::vector<float> x, float cb_min, float cb_max) {
    Moments m;
    m.n = (int) x.size();
    if (m.n == 0) return m;
    double s = 0;
    int out = 0;
    for (float v : x) {
        s += v;
        if (v < cb_min || v > cb_max) ++out;
    }
    m.mean = s / m.n;
    double m2 = 0, m3 = 0, m4 = 0;
    for (float v : x) {
        const double d = v - m.mean;
        m2 += d * d;
        m3 += d * d * d;
        m4 += d * d * d * d;
    }
    m2 /= m.n;
    m3 /= m.n;
    m4 /= m.n;
    m.std = std::sqrt(std::max(m2, 0.0));
    if (m.std > 1e-12) {
        m.skew = m3 / (m.std * m.std * m.std);
        m.kurt = m4 / (m2 * m2) - 3.0;
    }
    std::sort(x.begin(), x.end());
    auto q = [&](double p) {
        const double idx = p * (m.n - 1);
        const int i = (int) idx;
        const int j = std::min(i + 1, m.n - 1);
        const double f = idx - i;
        return (1.0 - f) * x[(size_t) i] + f * x[(size_t) j];
    };
    // tails: use absolute quantile of |x|
    std::vector<float> ax(x.size());
    for (size_t i = 0; i < x.size(); ++i) ax[i] = std::fabs(x[i]);
    std::sort(ax.begin(), ax.end());
    auto qa = [&](double p) {
        const double idx = p * (m.n - 1);
        const int i = (int) idx;
        return (double) ax[(size_t) i];
    };
    m.p99 = qa(0.99);
    m.p999 = qa(0.999);
    m.p9999 = qa(0.9999);
    m.outside = (double) out / m.n;
    (void) q;
    return m;
}

struct Acc {
    double sse = 0, sst = 0, rel_num = 0, rel_den = 0;
    double m_sum = 0, m_max = 0;
    int m_n = 0;
    int clip = 0, u_n = 0;
    int rows = 0;
    std::vector<float> residual;
    std::vector<int> hist;  // decoded state occupancy, filled separately
};

static void acc_row(Acc& a, const float* x, const float* y) {
    double num = 0, den = 0, sse = 0, sst = 0, mean = 0;
    for (int d = 0; d < 256; ++d) mean += x[d];
    mean /= 256.0;
    for (int d = 0; d < 256; ++d) {
        const double e = (double) y[d] - x[d];
        sse += e * e;
        sst += ((double) x[d] - mean) * ((double) x[d] - mean);
        num += std::fabs(e);
        den += std::fabs((double) x[d]);
    }
    a.sse += sse;
    a.sst += sst;
    a.rel_num += num;
    a.rel_den += den;
    a.rows += 1;
}

struct DumpRec {
    int layer = 0, pos0 = 0, T = 0;
    std::vector<float> k, v;
};

static bool load_dump(const char* path, std::vector<DumpRec>& out, int max_tokens_per_layer) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<int> seen(16, 0);
    while (f) {
        char magic[4];
        f.read(magic, 4);
        if (!f) break;
        if (std::memcmp(magic, "SKV1", 4) != 0) return false;
        DumpRec r;
        f.read((char*) &r.layer, 4);
        f.read((char*) &r.pos0, 4);
        f.read((char*) &r.T, 4);
        if (!f || r.T <= 0 || r.T > 8192 || r.layer < 0 || r.layer >= 16) return false;
        const size_t n = (size_t) r.T * 2 * 256;
        r.k.resize(n);
        r.v.resize(n);
        f.read((char*) r.k.data(), (std::streamsize) (n * 4));
        f.read((char*) r.v.data(), (std::streamsize) (n * 4));
        if (!f) return false;
        if (seen[(size_t) r.layer] >= max_tokens_per_layer) continue;
        const int keep = std::min(r.T, max_tokens_per_layer - seen[(size_t) r.layer]);
        if (keep < r.T) {
            r.k.resize((size_t) keep * 2 * 256);
            r.v.resize((size_t) keep * 2 * 256);
            r.T = keep;
        }
        seen[(size_t) r.layer] += r.T;
        out.push_back(std::move(r));
    }
    return !out.empty();
}

static void rotate_rows(const std::vector<float>& src, int T, int layer, int is_value, std::vector<float>& dst) {
    dst.resize(src.size());
    float *ds = nullptr, *dd = nullptr;
    ck(cudaMalloc(&ds, src.size() * 4), "rs");
    ck(cudaMalloc(&dd, src.size() * 4), "rd");
    ck(cudaMemcpy(ds, src.data(), src.size() * 4, cudaMemcpyHostToDevice), "rsc");
    for (int h = 0; h < 2; ++h) {
        std::vector<float> hin((size_t) T * 256), hout((size_t) T * 256);
        for (int t = 0; t < T; ++t)
            std::memcpy(hin.data() + (size_t) t * 256, src.data() + ((size_t) t * 2 + h) * 256, 256 * 4);
        float *a = nullptr, *b = nullptr;
        ck(cudaMalloc(&a, hin.size() * 4), "a");
        ck(cudaMalloc(&b, hout.size() * 4), "b");
        ck(cudaMemcpy(a, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice), "ac");
        rht256_cuda(a, b, T, layer, h, is_value, false, nullptr);
        ck(cudaMemcpy(hout.data(), b, hout.size() * 4, cudaMemcpyDeviceToHost), "bc");
        for (int t = 0; t < T; ++t)
            std::memcpy(dst.data() + ((size_t) t * 2 + h) * 256, hout.data() + (size_t) t * 256, 256 * 4);
        cudaFree(a);
        cudaFree(b);
    }
    cudaFree(ds);
    cudaFree(dd);
}

static void encode_decode(const std::vector<float>& z, std::vector<float>& rec) {
    const int nvec = (int) z.size() / 256;
    rec.assign(z.size(), 0.f);
    if (nvec <= 0) return;
    float *dz = nullptr, *dr = nullptr;
    uint8_t *codes = nullptr, *pref = nullptr;
    void* ws = nullptr;
    ck(cudaMalloc(&dz, z.size() * 4), "dz");
    ck(cudaMalloc(&dr, z.size() * 4), "dr");
    ck(cudaMalloc(&codes, (size_t) nvec * 128), "codes");
    ck(cudaMalloc(&pref, (size_t) nvec), "pref");
    ck(cudaMalloc(&ws, encode_workspace_bytes(nvec)), "ws");
    ck(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "zc");
    encode_trellis_batch(dz, nvec, codes, pref, ws, nullptr);
    decode_trellis_batch(codes, pref, nvec, dr, nullptr);
    ck(cudaMemcpy(rec.data(), dr, rec.size() * 4, cudaMemcpyDeviceToHost), "rc");
    cudaFree(dz);
    cudaFree(dr);
    cudaFree(codes);
    cudaFree(pref);
    cudaFree(ws);
}

// Seal one side (K or V) of rotated rows. fp32_mean skips BMS quantization.
static void seal_side(const std::vector<float>& rot, int T, bool fp32_mean, float alpha, float cb_std, Acc& acc,
                      std::vector<float>& recon) {
    recon.assign(rot.size(), 0.f);
    const int nblk = T / 16;
    std::vector<float> z_all;
    std::vector<float> muhat_all, scale_all;
    z_all.reserve((size_t) nblk * 16 * 2 * 256);
    for (int h = 0; h < 2; ++h) {
        for (int b = 0; b < nblk; ++b) {
            float mu[256];
            float maxabs = 1e-6f;
            for (int d = 0; d < 256; ++d) {
                double s = 0;
                for (int t = 0; t < 16; ++t) s += rot[((size_t) (b * 16 + t) * 2 + h) * 256 + d];
                mu[d] = (float) (s / 16.0);
                maxabs = std::fmax(maxabs, std::fabs(mu[d]));
            }
            const float m = bf16_round(maxabs * (128.f / 127.f));
            acc.m_sum += m;
            acc.m_max = std::max(acc.m_max, (double) m);
            acc.m_n += 1;
            float muhat[256];
            for (int d = 0; d < 256; ++d) {
                int u = (int) std::nearbyint(mu[d] / m * 128.f + 128.f);
                if (u < 0) u = 0;
                if (u > 255) u = 255;
                if (u == 0 || u == 255) acc.clip += 1;
                acc.u_n += 1;
                muhat[d] = fp32_mean ? mu[d] : (m * ((float) u - 128.f) / 128.f);
            }
            for (int t = 0; t < 16; ++t) {
                float e[256];
                double ss = 0;
                for (int d = 0; d < 256; ++d) {
                    e[d] = rot[((size_t) (b * 16 + t) * 2 + h) * 256 + d] - muhat[d];
                    ss += (double) e[d] * e[d];
                }
                float rho = (float) std::sqrt(ss / 256.0);
                if (!(rho > 1e-6f)) rho = 1e-6f;
                const float scale = bf16_round(alpha * rho / cb_std);
                for (int d = 0; d < 256; ++d) {
                    const float r = (scale > 0.f) ? (e[d] / scale) : 0.f;
                    z_all.push_back(r);
                    acc.residual.push_back(r);
                    muhat_all.push_back(muhat[d]);
                    scale_all.push_back(scale);
                }
            }
        }
    }
    std::vector<float> dec;
    encode_decode(z_all, dec);
    // z_all order: h, block, t, d  -- reconstruct into [T,2,256]
    size_t zi = 0;
    for (int h = 0; h < 2; ++h) {
        for (int b = 0; b < nblk; ++b) {
            for (int t = 0; t < 16; ++t) {
                float y[256];
                const float* x = rot.data() + ((size_t) (b * 16 + t) * 2 + h) * 256;
                for (int d = 0; d < 256; ++d) {
                    y[d] = muhat_all[zi] + scale_all[zi] * dec[zi];
                    ++zi;
                }
                std::memcpy(recon.data() + ((size_t) (b * 16 + t) * 2 + h) * 256, y, 256 * 4);
                acc_row(acc, x, y);
            }
        }
    }
}

static void print_acc(const char* tag, const Acc& a, float cb_min, float cb_max) {
    const double mse = a.rows ? a.sse / (a.rows * 256.0) : 0;
    const double sqnr = (a.sse > 0 && a.sst > 0) ? 10.0 * std::log10(a.sst / a.sse) : 0;
    const double rel = a.rel_den > 0 ? a.rel_num / a.rel_den : 0;
    const Moments mo = moments_of(a.residual, cb_min, cb_max);
    std::printf("%s rows=%d rel_err=%.6g sqnr=%.3f mse=%.6g m_mean=%.5g m_max=%.5g clip=%.5g "
                "r_mean=%.4g r_std=%.4g skew=%.4g kurt=%.4g p99=%.4g p999=%.4g p9999=%.4g outside=%.5g\n",
                tag, a.rows, rel, sqnr, mse, a.m_n ? a.m_sum / a.m_n : 0, a.m_max,
                a.u_n ? (double) a.clip / a.u_n : 0, mo.mean, mo.std, mo.skew, mo.kurt, mo.p99, mo.p999, mo.p9999,
                mo.outside);
}

static void fill_gauss(std::vector<float>& x, int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    x.resize((size_t) n);
    for (float& v : x) v = nd(rng);
}

int main(int argc, char** argv) {
    codec_init();
    const char* dump = nullptr;
    const char* cb_path = nullptr;
    int max_tok = 2048;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!std::strcmp(argv[i], "--codebook") && i + 1 < argc) cb_path = argv[++i];
        else if (!std::strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tok = std::atoi(argv[++i]);
    }

    std::vector<float> codebook(4096);
    {
        std::ifstream f("D:/Edge0-QTIP/vendor/trellis-kv/trellis_kv/codebooks/lloyd_kv12a.f32", std::ios::binary);
        if (f) f.read((char*) codebook.data(), 4096 * 4);
    }
    float cb_min = codebook[0], cb_max = codebook[0];
    for (float v : codebook) {
        cb_min = std::min(cb_min, v);
        cb_max = std::max(cb_max, v);
    }
    if (cb_path) {
        std::ifstream f(cb_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "cannot read codebook %s\n", cb_path);
            return 2;
        }
        f.read((char*) codebook.data(), 4096 * 4);
        codec_upload_codebook(codebook.data());
        cb_min = codebook[0];
        cb_max = codebook[0];
        for (float v : codebook) {
            cb_min = std::min(cb_min, v);
            cb_max = std::max(cb_max, v);
        }
        std::printf("codebook %s min=%.5g max=%.5g\n", cb_path, cb_min, cb_max);
    } else {
        std::printf("codebook lloyd_kv12a min=%.5g max=%.5g std=%.9g\n", cb_min, cb_max, codebook_std());
    }

    // Synthetic BMS outlier: 15 quiet channels and one spike inside a 16-token block.
    {
        const int T = 16;
        std::vector<float> K((size_t) T * 2 * 256, 0.f), V(K.size(), 0.f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 2; ++h) {
                for (int d = 0; d < 256; ++d) {
                    K[((size_t) t * 2 + h) * 256 + d] = 0.01f * std::sin(0.1f * (t + d));
                    V[((size_t) t * 2 + h) * 256 + d] = 0.01f * std::cos(0.1f * (t + d));
                }
                K[((size_t) t * 2 + h) * 256 + 7] = (t == 0) ? 40.f : 0.02f;
            }
        }
        Acc ak, av;
        std::vector<float> rk, rv;
        seal_side(K, T, false, 1.f, codebook_std(), ak, rk);
        seal_side(V, T, false, 1.f, codebook_std(), av, rv);
        print_acc("synth-outlier-K", ak, cb_min, cb_max);
        print_acc("synth-outlier-V", av, cb_min, cb_max);
    }

    // Gaussian control, same length as a residual row, unit std.
    {
        std::vector<float> g;
        fill_gauss(g, 4096 * 256, 123);
        // Treat as already-normalized residuals: encode directly.
        std::vector<float> rec;
        encode_decode(g, rec);
        Acc a;
        for (int r = 0; r < 4096; ++r) acc_row(a, g.data() + (size_t) r * 256, rec.data() + (size_t) r * 256);
        a.residual = g;
        print_acc("gauss-N01-direct", a, cb_min, cb_max);
    }

    if (!dump) {
        std::printf("no --dump; synthetic and Gaussian controls only\n");
        return 0;
    }
    std::vector<DumpRec> recs;
    if (!load_dump(dump, recs, max_tok)) {
        std::fprintf(stderr, "failed to read dump %s\n", dump);
        return 2;
    }
    std::printf("loaded %zu dump records from %s\n", recs.size(), dump);

    Acc all_k, all_v, all_k_fp32, all_v_fp32;
    for (const DumpRec& r : recs) {
        if (r.pos0 < 128) continue;  // sink stays bf16; mid starts at 128
        const int T = (r.T / 16) * 16;
        if (T < 16) continue;
        std::vector<float> krot, vrot, krec, vrec;
        rotate_rows(r.k, r.T, r.layer, 0, krot);
        rotate_rows(r.v, r.T, r.layer, 1, vrot);
        krot.resize((size_t) T * 2 * 256);
        vrot.resize((size_t) T * 2 * 256);
        Acc ak, av, ak32, av32;
        seal_side(krot, T, false, 1.f, codebook_std(), ak, krec);
        seal_side(vrot, T, false, 1.f, codebook_std(), av, vrec);
        seal_side(krot, T, true, 1.f, codebook_std(), ak32, krec);
        seal_side(vrot, T, true, 1.f, codebook_std(), av32, vrec);
        char tag[64];
        std::snprintf(tag, sizeof tag, "layer%d-K", r.layer);
        print_acc(tag, ak, cb_min, cb_max);
        std::snprintf(tag, sizeof tag, "layer%d-V", r.layer);
        print_acc(tag, av, cb_min, cb_max);

        auto merge = [](Acc& dst, const Acc& src) {
            dst.sse += src.sse;
            dst.sst += src.sst;
            dst.rel_num += src.rel_num;
            dst.rel_den += src.rel_den;
            dst.m_sum += src.m_sum;
            dst.m_max = std::max(dst.m_max, src.m_max);
            dst.m_n += src.m_n;
            dst.clip += src.clip;
            dst.u_n += src.u_n;
            dst.rows += src.rows;
            dst.residual.insert(dst.residual.end(), src.residual.begin(), src.residual.end());
        };
        merge(all_k, ak);
        merge(all_v, av);
        merge(all_k_fp32, ak32);
        merge(all_v_fp32, av32);

        // Scale sweep on this record's K residuals, reusing already rotated rows.
        for (float alpha : {0.85f, 0.95f, 1.00f, 1.05f, 1.15f}) {
            Acc as;
            std::vector<float> tmp;
            seal_side(krot, T, false, alpha, codebook_std(), as, tmp);
            std::snprintf(tag, sizeof tag, "layer%d-K-alpha%.2f", r.layer, alpha);
            print_acc(tag, as, cb_min, cb_max);
        }
    }
    print_acc("ALL-K", all_k, cb_min, cb_max);
    print_acc("ALL-V", all_v, cb_min, cb_max);
    print_acc("ALL-K-fp32mean", all_k_fp32, cb_min, cb_max);
    print_acc("ALL-V-fp32mean", all_v_fp32, cb_min, cb_max);

    // Gaussian rows with the empirical residual std of K, encoded by the same trellis.
    if (!all_k.residual.empty()) {
        const Moments mo = moments_of(all_k.residual, cb_min, cb_max);
        std::vector<float> g;
        fill_gauss(g, (int) all_k.residual.size(), 7);
        for (float& v : g) v *= (float) mo.std;
        std::vector<float> rec;
        encode_decode(g, rec);
        Acc a;
        const int nvec = (int) g.size() / 256;
        for (int r = 0; r < nvec; ++r) acc_row(a, g.data() + (size_t) r * 256, rec.data() + (size_t) r * 256);
        a.residual = g;
        print_acc("gauss-matched-std-K", a, cb_min, cb_max);
    }
    return 0;
}
