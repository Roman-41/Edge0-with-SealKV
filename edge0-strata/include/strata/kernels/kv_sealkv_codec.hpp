// Isolated SealKV / trellis-kv codec: Viterbi encode, LUT decode, RHT signs.
// No edge0-strata session types. CUDA sm_80+ (tuned for sm_120).
#pragma once

#include <cstdint>

namespace strata::kernels::sealkv {

inline constexpr int kHeadDim = 256;
inline constexpr int kTrellisL = 12;
inline constexpr int kTrellisK = 4;
inline constexpr int kCodeBytes = 128;          // 256 nibbles, SoA, 16-byte aligned
inline constexpr int kLutSize = 4096;
inline constexpr float kResidualEps = 1e-6f;
inline constexpr uint32_t kSignSeed = 0x51EA1C0Du;

// RMS of the fp16 4096-entry LUT transferred from trellis-kv lloyd_kv12a (NOT SealKV L=10).
float codebook_std();

// Upload fp32 Viterbi codebook and fp16 LUT. Safe to call more than once.
void codec_init();
// Replace the device codebook (4096 fp32 states). The fp16 LUT is rebuilt from the same values.
// Used by the Gaussian-codebook control; production keeps lloyd_kv12a from codec_init.
void codec_upload_codebook(const float* cb_f32_4096);

// Workspace for encode_trellis_batch: traceback + best-state scratch.
uint64_t encode_workspace_bytes(int num_vecs);

// Encode already-rotated, mean-subtracted, codebook-normalised rows z [num_vecs, 256] fp32.
// codes: uint8 [num_vecs, 128] little-endian symbol nibbles (low nibble first).
// prefix: uint8 [num_vecs] = s_0 >> 4 (two prefix nibbles packed as n0 | n1<<4).
// Bit-identical to trellis-kv / qwentin on the same fp32 unit-scale inputs.
void encode_trellis_batch(const float* z, int num_vecs, uint8_t* codes, uint8_t* prefix,
                          void* workspace, void* stream);

// Decode 128 B codes + prefix through the fp16 LUT. out [num_vecs, 256] fp32 = lut[s_t].
// Positions t = 254, 255 stay inside the 258-nibble stream [prefix | symbols]; they do not wrap.
void decode_trellis_batch(const uint8_t* codes, const uint8_t* prefix, int num_vecs, float* out,
                          void* stream);

// Deterministic sign bit: 1 => +1, 0 => -1. qsa_layer in [0, 12), kv_head in {0,1}.
uint32_t rht_sign_mask_word(int qsa_layer, int kv_head, int is_value, int word /*0..7*/);

// Signed orthonormal FWHT-256. inverse=false: y = FWHT(s ⊙ x) / 16
// inverse=true:  y = s ⊙ (FWHT(x) / 16)   (D_s after H, because R^T = D_s H / 16)
void rht256_cuda(const float* src, float* dst, int n_rows, int qsa_layer, int kv_head, int is_value,
                 bool inverse, void* stream);

// Same signs for every Q head that shares kv_head = q_head / 12.
void rht256_q_cuda(const float* src, float* dst, int n_q_heads, int qsa_layer, bool inverse,
                   void* stream);
// Output unrotate: V signs, GQA q_head / 12.
void rht256_o_cuda(const float* src, float* dst, int n_q_heads, int qsa_layer, void* stream);

}  // namespace strata::kernels::sealkv
