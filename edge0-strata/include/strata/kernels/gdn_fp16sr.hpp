// Deterministic stochastic rounding of GDN recurrent state (`--dstate fp16sr`).
#pragma once

#include <cstdint>

namespace strata::kernels {

void gdn_set_fp16sr(bool enabled);
bool gdn_fp16sr();

// Recurrent state is FP32 by default and __half under `--dstate fp16sr`. conv_state stays FP32.
// Layer slices are addressed in bytes, not float indices. conv_off and the layer size are 16-byte aligned,
// matching session_init's 256-byte arena carve of ss.gdn_state.
inline int64_t gdn_recurrent_elems(int64_t state_size, int64_t v_heads) {
    return state_size * v_heads * state_size;
}
inline uint64_t gdn_recurrent_bytes(int64_t state_elems) {
    return (uint64_t) state_elems * (gdn_fp16sr() ? 2u : 4u);
}
inline uint64_t gdn_layer_state_bytes(int64_t state_elems, int64_t conv_elems) {
    const int64_t elem_bytes = gdn_fp16sr() ? (int64_t) sizeof(uint16_t) : (int64_t) sizeof(float);
    const uint64_t state_bytes = (uint64_t) state_elems * (uint64_t) elem_bytes;
    const uint64_t conv_off = (state_bytes + 15u) & ~uint64_t(15u);
    const uint64_t total = conv_off + (uint64_t) conv_elems * sizeof(float);
    return (total + 15u) & ~uint64_t(15u);
}
inline float* gdn_layer_state_at(float* base, int64_t layer_idx, uint64_t layer_bytes) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(base) + (size_t) layer_idx * (size_t) layer_bytes);
}
inline float* gdn_conv_state_at(float* state, int64_t state_elems) {
    const int64_t elem_bytes = gdn_fp16sr() ? (int64_t) sizeof(uint16_t) : (int64_t) sizeof(float);
    const uint64_t conv_off = (((uint64_t) state_elems * (uint64_t) elem_bytes) + 15u) & ~uint64_t(15u);
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(state) + (size_t) conv_off);
}

// FP32 workspace the GDN kernels update. Allocated when fp16sr is enabled, before graph capture.
float* gdn_fp16sr_scratch(int64_t n_elem);
void gdn_fp16sr_bind(int layer, int abs_pos);
int gdn_fp16sr_layer();
int gdn_fp16sr_pos();

// Convert a fp32 GDN state buffer to fp16sr storage (half) after a decode/prefill update.
// conv_state is never passed here. abs_pos is the logical token position.
void gdn_state_store_fp16sr(void* half_state, const float* fp32_state, int64_t n_elem, int layer,
                            int abs_pos, void* stream);
void gdn_state_load_fp16sr(float* fp32_state, const void* half_state, int64_t n_elem, void* stream);
// In-place: round fp32 state through fp16sr and write fp32 back (decode / chunk boundary).
void gdn_state_apply_fp16sr(float* fp32_state, int64_t n_elem, int layer, int abs_pos, void* stream);
// Optional clip / alignment counters (`STRATA_GDN_FP16SR_STATS=1`).
void gdn_fp16sr_enable_stats();
void gdn_fp16sr_report_stats();

}  // namespace strata::kernels
