// SealKV K4V4 hybrid KV cache for Edge0 QSA layers (`--kv sealkv_k4v4`).
#pragma once

#include "strata/kernels/kv_sealkv_codec.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int kSealKvFormatTag = 0x534B3401;  // 'SK4' + 1, never a QSA indexer dtype

struct SealKVParams {
    int sink = 128;         // P
    int window = 256;       // W
    int seal_dist = 128;    // Δ
    int block = 16;         // B
    int mean_bits = 8;      // β_μ 8 or 4
    int spec_max = 16;
};

struct SealKVMeanRecord {
    uint16_t m_bf16;        // scale m_j
    uint16_t pad;
    uint8_t u[256];         // β_μ = 8: u in [0,255]; β_μ = 4: two dims per byte in the first 128 B
};

// 272 B for β_μ=8 (16-byte aligned), 144 B for β_μ=4.
inline int sealkv_mean_record_bytes(int mean_bits) { return mean_bits == 4 ? 144 : 272; }

struct SealKVPool {
    uint16_t* sink_k = nullptr;     // [P, 2, 256] bf16 bits
    uint16_t* sink_v = nullptr;
    uint16_t* win_k = nullptr;      // [W, 2, 256] bf16 bits, ring t % W
    uint16_t* win_v = nullptr;
    uint8_t* mid_k_codes = nullptr; // [max_mid, 2, 128]
    uint8_t* mid_v_codes = nullptr;
    uint8_t* mid_k_prefix = nullptr;// [max_mid, 2]
    uint8_t* mid_v_prefix = nullptr;
    uint16_t* mid_k_scales = nullptr; // [max_mid, 2] bf16
    uint16_t* mid_v_scales = nullptr;
    uint8_t* mid_k_means = nullptr; // [max_mid_blocks, 2, mean_record_bytes]
    uint8_t* mid_v_means = nullptr;
    int32_t* committed_len = nullptr; // device int32
    int32_t* sealed_end = nullptr;    // device int32
    int32_t host_committed = 0;
    int32_t host_sealed = 0;
    int max_ctx = 0;
    int max_mid_tokens = 0;
    int max_mid_blocks = 0;
    int qsa_layer = 0;
    SealKVParams params{};
};

uint64_t sealkv_pool_bytes(int max_ctx, const SealKVParams& p);
void sealkv_pool_bind(SealKVPool& pool, void* base, int max_ctx, int qsa_layer, const SealKVParams& p);
void sealkv_pool_zero(SealKVPool& pool, void* stream);

// Validate TZ invariants. Returns nullptr on success, else a static error string.
const char* sealkv_validate_params(const SealKVParams& p);

// After partial RoPE: signed RHT of K/V, store rotated bf16 into sink or window at `pos`.
void sealkv_append_step(SealKVPool& pool, const float* k_rope, const float* v, const int32_t* step,
                        void* stream);
void sealkv_append_span(SealKVPool& pool, const float* k_rope, const float* v, int pos0, int T,
                        void* stream);

// Seal every completed block with sealed_end + B <= committed_len - Δ.
void sealkv_seal_ready(SealKVPool& pool, void* workspace, void* stream);

void sealkv_set_committed(SealKVPool& pool, int committed_len, void* stream);
// One-token decode already wrote committed_len = pos + 1 in rht_append_step_kernel.
// Keep the host mirror in step without a second set_i32_kernel launch.
void sealkv_note_committed(SealKVPool& pool, int committed_len);
void sealkv_rollback(SealKVPool& pool, int pos, void* stream);
// Rewind committed_len and sealed_end to a checkpoint prefix. Mid blocks past the new
// sealed_end stay in the pool but are ignored until they are sealed again.
void sealkv_rewind(SealKVPool& pool, int committed_len, void* stream);

// Rotate Q heads with the matching K signs (GQA: q_head / 12).
void sealkv_rotate_q(float* q, int n_q_heads, int qsa_layer, void* stream);
void sealkv_unrotate_o(float* o, int n_q_heads, int qsa_layer, void* stream);

// Sparse fused attention over selected cell ids. q and attn are already in the rotated basis
// on entry; the kernel applies R_V^T once at the end.
void qsa_sealkv_k4v4_attn(const float* q, const SealKVPool& pool, const int32_t* ids,
                          const int32_t* step, int64_t cap, const QsaShapes& s, float* attn,
                          void* stream);
void qsa_sealkv_k4v4_attn_batch(const float* q, const SealKVPool& pool, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                int n_q, void* stream);
// Allocate the decode Split-KV scratch and LUT before CUDA graph capture. Prefill batches are
// wider than the split threshold, so they never allocate this buffer themselves.
bool qsa_sealkv_k4v4_prepare(const QsaShapes& s);

// Diagnostic ablation: 1 = K INT8 + V SealKV, 2 = K SealKV + V INT8, 0 = off.
void sealkv_set_ablate(int mode);
int sealkv_ablate();
bool sealkv_ablate_prepare();
void qsa_sealkv_ablate_attn_batch(const float* q, const SealKVPool& pool, const int8_t* k_q, const int8_t* v_q,
                                  const uint16_t* k_scale, const uint16_t* v_scale, const int32_t* page_table,
                                  const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                  float* attn, int n_q, void* stream);

// Optional decode timers (`STRATA_SEALKV_TIMING=1`). Events are created before graph capture.
enum SealKvTimingSlot {
    kSealKvTimeAppend = 0,
    kSealKvTimeSeal = 1,
    kSealKvTimeRotateQ = 2,
    kSealKvTimeAttn = 3,
    kSealKvTimeUnrotate = 4,
    kSealKvTimeSlots = 5
};
void sealkv_timing_enable();
bool sealkv_timing_enabled();
void sealkv_timing_begin(int slot, void* stream);
void sealkv_timing_end(int slot, void* stream);
void sealkv_timing_collect();
void sealkv_timing_report();

// Host helpers for tests / snapshots.
void sealkv_sync_host(SealKVPool& pool, void* stream = nullptr);
// Device committed_len/sealed_end were rewritten behind the host mirrors. The next
// seal or append reloads host_committed/host_sealed before it trusts them.
void sealkv_invalidate_host(SealKVPool& pool);
// STRATA_SEALKV_BMS_LOG=1: record BMS blocks with m > 1, |x| > 15, clip share > 5%, or rel_err > 0.10.
void sealkv_bms_log_drain();

}  // namespace strata::kernels
