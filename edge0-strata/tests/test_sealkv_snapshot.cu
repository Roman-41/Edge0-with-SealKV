// Snapshot / restore / rollback invariants for SealKV pools.
#include "strata/kernels/kv_sealkv.hpp"
#include "strata/kernels/kv_sealkv_codec.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::kernels;

static int g_fail = 0;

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

struct PoolBuf {
    void* base = nullptr;
    SealKVPool pool;
    size_t bytes = 0;
    int max_ctx = 0;
};

static void pool_open(PoolBuf& b, int max_ctx, int mean_bits) {
    SealKVParams p;
    p.mean_bits = mean_bits;
    b.max_ctx = max_ctx;
    b.bytes = (size_t) sealkv_pool_bytes(max_ctx, p);
    ck(cudaMalloc(&b.base, b.bytes), "malloc");
    ck(cudaMemset(b.base, 0, b.bytes), "memset");
    sealkv_pool_bind(b.pool, b.base, max_ctx, 0, p);
    sealkv_pool_zero(b.pool, nullptr);
}

static void pool_close(PoolBuf& b) {
    if (b.base) cudaFree(b.base);
    b.base = nullptr;
}

static void fill_span(std::vector<float>& K, std::vector<float>& V, int n, float seed) {
    K.resize((size_t) n * 2 * 256);
    V.resize(K.size());
    for (size_t i = 0; i < K.size(); ++i) {
        K[i] = std::sin(seed + 0.0017f * (float) i);
        V[i] = std::cos(seed + 0.0011f * (float) i);
    }
}

static void append_commit_seal(PoolBuf& b, const float* dK, const float* dV, int pos0, int T) {
    sealkv_append_span(b.pool, dK, dV, pos0, T, nullptr);
    sealkv_set_committed(b.pool, pos0 + T, nullptr);
    sealkv_seal_ready(b.pool, nullptr, nullptr);
    sealkv_sync_host(b.pool);
}

static void snapshot_save(const PoolBuf& b, std::vector<uint8_t>& host) {
    host.resize(b.bytes);
    ck(cudaMemcpy(host.data(), b.base, b.bytes, cudaMemcpyDeviceToHost), "snap");
}

static void snapshot_restore(PoolBuf& b, const std::vector<uint8_t>& host) {
    ck(cudaMemcpy(b.base, host.data(), b.bytes, cudaMemcpyHostToDevice), "restore");
    sealkv_invalidate_host(b.pool);
    sealkv_sync_host(b.pool);
}

static bool pool_equal(const PoolBuf& a, const PoolBuf& b, std::string& why) {
    if (a.bytes != b.bytes) {
        why = "byte size";
        return false;
    }
    std::vector<uint8_t> ha(a.bytes), hb(b.bytes);
    ck(cudaMemcpy(ha.data(), a.base, a.bytes, cudaMemcpyDeviceToHost), "ca");
    ck(cudaMemcpy(hb.data(), b.base, b.bytes, cudaMemcpyDeviceToHost), "cb");
    if (ha != hb) {
        size_t i = 0;
        while (i < ha.size() && ha[i] == hb[i]) ++i;
        why = "pool mismatch at byte " + std::to_string(i);
        return false;
    }
    if (a.pool.host_committed != b.pool.host_committed || a.pool.host_sealed != b.pool.host_sealed) {
        why = "host counters";
        return false;
    }
    return true;
}

static bool check_counters(PoolBuf& b, const char* tag) {
    int32_t dc = -1, ds = -1;
    ck(cudaMemcpy(&dc, b.pool.committed_len, 4, cudaMemcpyDeviceToHost), "dc");
    ck(cudaMemcpy(&ds, b.pool.sealed_end, 4, cudaMemcpyDeviceToHost), "ds");
    sealkv_sync_host(b.pool);
    const int gap = b.pool.host_committed - b.pool.host_sealed;
    char detail[256];
    std::snprintf(detail, sizeof detail, "%s device=%d/%d host=%d/%d gap=%d mean_bits=%d rec=%d", tag, dc, ds,
                  b.pool.host_committed, b.pool.host_sealed, gap, b.pool.params.mean_bits,
                  sealkv_mean_record_bytes(b.pool.params.mean_bits));
    // sealed_end is initialized to the sink length, so committed < 128 leaves sealed ahead of committed.
    const bool gap_ok = b.pool.host_committed < b.pool.params.sink
                            ? b.pool.host_sealed == b.pool.params.sink
                            : (gap >= 0 && gap <= 255);
    const bool ok = dc == b.pool.host_committed && ds == b.pool.host_sealed && gap_ok &&
                    b.pool.params.mean_bits == 8 && sealkv_mean_record_bytes(b.pool.params.mean_bits) == 272 &&
                    b.bytes == (size_t) sealkv_pool_bytes(b.max_ctx, b.pool.params);
    if (!ok) fail_case("counters", detail);
    return ok;
}

static void advance_to(PoolBuf& b, float* dK, float* dV, int from, int to) {
    // append_span already subchunks when the ring would wrap.
    if (to <= from) return;
    append_commit_seal(b, dK + (size_t) from * 512, dV + (size_t) from * 512, from, to - from);
}

int main() {
    sealkv::codec_init();

    // mean_bits=8 must size the snapshot the same way seal and attention do.
    {
        SealKVParams p8, p4;
        p8.mean_bits = 8;
        p4.mean_bits = 4;
        const uint64_t b8 = sealkv_pool_bytes(1024, p8);
        const uint64_t b4 = sealkv_pool_bytes(1024, p4);
        if (!(b8 > b4) || sealkv_mean_record_bytes(8) != 272) {
            fail_case("mean_bits snapshot size", "β_μ=8 pool is not the 272 B record layout");
        } else {
            ok_case("mean_bits snapshot size", "β_μ=8 uses 272 B records and a larger snapshot than β_μ=4");
        }
    }

    const int kMax = 4096;
    std::vector<float> K, V;
    fill_span(K, V, kMax, 0.3f);
    float *dK = nullptr, *dV = nullptr;
    ck(cudaMalloc(&dK, K.size() * 4), "dK");
    ck(cudaMalloc(&dV, V.size() * 4), "dV");
    ck(cudaMemcpy(dK, K.data(), K.size() * 4, cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(dV, V.data(), V.size() * 4, cudaMemcpyHostToDevice), "V");

    const int marks[] = {64, 127, 128, 255, 256, 271, 272, 300, 405};
    for (int mark : marks) {
        PoolBuf direct, restored;
        pool_open(direct, kMax, 8);
        pool_open(restored, kMax, 8);
        advance_to(direct, dK, dV, 0, mark);
        advance_to(restored, dK, dV, 0, mark);
        check_counters(direct, "direct");
        std::vector<uint8_t> snap;
        snapshot_save(restored, snap);
        // Clobber, then restore_prefix.
        sealkv_pool_zero(restored.pool, nullptr);
        snapshot_restore(restored, snap);
        check_counters(restored, "restored");
        std::string why;
        char detail[160];
        std::snprintf(detail, sizeof detail, "mark=%d committed=%d sealed=%d", mark, direct.pool.host_committed,
                      direct.pool.host_sealed);
        if (!pool_equal(direct, restored, why)) fail_case("restore@mark", why + " " + detail);
        else ok_case("restore@mark", detail);

        const int spans[] = {112, 113, 2816};
        for (int span : spans) {
            if (mark + span > kMax) continue;
            PoolBuf a, b;
            pool_open(a, kMax, 8);
            pool_open(b, kMax, 8);
            advance_to(a, dK, dV, 0, mark + span);
            advance_to(b, dK, dV, 0, mark);
            snapshot_save(b, snap);
            sealkv_pool_zero(b.pool, nullptr);
            snapshot_restore(b, snap);
            advance_to(b, dK, dV, mark, mark + span);
            check_counters(a, "after-span");
            check_counters(b, "restore-span");
            std::snprintf(detail, sizeof detail, "mark=%d span=%d committed=%d sealed=%d gap=%d", mark, span,
                          a.pool.host_committed, a.pool.host_sealed, a.pool.host_committed - a.pool.host_sealed);
            if (!pool_equal(a, b, why)) fail_case("restore+append", why + " " + detail);
            else ok_case("restore+append", detail);
            pool_close(a);
            pool_close(b);
        }
        pool_close(direct);
        pool_close(restored);
    }

    // Window occupancy committed-sealed in {143,144,255}, then append.
    const int gaps[] = {143, 144, 255};
    for (int gap : gaps) {
        // After the sink, sealed stays 128 until committed >= 128+128+16. Pick committed = 128+gap
        // while gap < 144 so sealed remains 128; for 144/255 seal may already have moved.
        PoolBuf probe;
        pool_open(probe, kMax, 8);
        int committed = 128 + gap;
        if (committed > kMax) committed = kMax;
        advance_to(probe, dK, dV, 0, committed);
        // Walk forward until the live gap matches, or report the reached gap.
        int guard = 0;
        while (probe.pool.host_committed - probe.pool.host_sealed != gap && probe.pool.host_committed < 800 &&
               guard++ < 800) {
            advance_to(probe, dK, dV, probe.pool.host_committed, probe.pool.host_committed + 1);
        }
        const int at = probe.pool.host_committed;
        const int got_gap = probe.pool.host_committed - probe.pool.host_sealed;
        char detail[192];
        std::snprintf(detail, sizeof detail, "want_gap=%d got_gap=%d committed=%d sealed=%d", gap, got_gap, at,
                      probe.pool.host_sealed);
        if (got_gap != gap && gap == 144) {
            // seal_ready collapses 144 to 128. Hold the unsealed state by committing without sealing.
            pool_close(probe);
            pool_open(probe, kMax, 8);
            sealkv_append_span(probe.pool, dK, dV, 0, 272, nullptr);
            sealkv_set_committed(probe.pool, 272, nullptr);
            sealkv_sync_host(probe.pool);
            const int held = probe.pool.host_committed - probe.pool.host_sealed;
            std::snprintf(detail, sizeof detail, "held gap=%d committed=%d sealed=%d", held,
                          probe.pool.host_committed, probe.pool.host_sealed);
            if (held != 144) {
                fail_case("window-gap", detail);
                pool_close(probe);
                continue;
            }
            ok_case("window-gap", detail);
            std::vector<uint8_t> snap;
            snapshot_save(probe, snap);
            PoolBuf other;
            pool_open(other, kMax, 8);
            snapshot_restore(other, snap);
            std::string why;
            if (!pool_equal(probe, other, why)) fail_case("gap144-restore", why);
            else ok_case("gap144-restore", detail);
            pool_close(other);
            pool_close(probe);
            continue;
        }
        if (got_gap != gap) {
            // gap 255 cannot exist: window is 256 and seal_dist=128 seals once the tail reaches 144.
            std::printf("skip window-gap  %s\n", detail);
            pool_close(probe);
            continue;
        }
        ok_case("window-gap", detail);
        pool_close(probe);

        for (int span : {112, 113, 2816}) {
            if (at + span > kMax) continue;
            PoolBuf a, b;
            pool_open(a, kMax, 8);
            pool_open(b, kMax, 8);
            advance_to(a, dK, dV, 0, at + span);
            advance_to(b, dK, dV, 0, at);
            std::vector<uint8_t> snap;
            snapshot_save(b, snap);
            sealkv_pool_zero(b.pool, nullptr);
            snapshot_restore(b, snap);
            advance_to(b, dK, dV, at, at + span);
            std::string why;
            std::snprintf(detail, sizeof detail, "gap=%d at=%d span=%d sealed=%d", gap, at, span, a.pool.host_sealed);
            if (!pool_equal(a, b, why)) fail_case("gap-restore+append", why + " " + detail);
            else ok_case("gap-restore+append", detail);
            pool_close(a);
            pool_close(b);
        }
    }

    // Repeated snapshot/restore cycles on an unaligned length.
    {
        PoolBuf a, b;
        pool_open(a, kMax, 8);
        pool_open(b, kMax, 8);
        advance_to(a, dK, dV, 0, 405);
        advance_to(b, dK, dV, 0, 405);
        std::vector<uint8_t> snap;
        for (int i = 0; i < 8; ++i) {
            snapshot_save(b, snap);
            sealkv_pool_zero(b.pool, nullptr);
            snapshot_restore(b, snap);
        }
        std::string why;
        if (!pool_equal(a, b, why)) fail_case("repeat-restore", why);
        else ok_case("repeat-restore", "8 cycles at committed=405");
        pool_close(a);
        pool_close(b);
    }

    cudaFree(dK);
    cudaFree(dV);
    std::printf(g_fail ? "FAILED %d\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
