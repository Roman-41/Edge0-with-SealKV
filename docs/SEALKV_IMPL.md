# Реализация: квантование KV-кэша в edge0-strata

Исходники: `edge0-strata/`. Разведка: `docs/SEALKV_RECON.md`. Полные Gate 3–4: `docs/GATE34_REPORT.md`.

## PR #1 — `--kv sealkv_k4v4`

- Кодек: `src/kernels/cuda/kv_sealkv_codec.cu` — Viterbi L=12 побитово совпадает с trellis-kv (проверено на 4 векторах).
- Кодбук `lloyd_kv12a`, `kCodebookStd = 1.097915888` (RMS fp16 LUT).
- Упаковка: 128 B символов SoA + prefix byte отдельно. t=254/255 без wrap: окно внутри 258 нибблов.
- RHT строго после partial RoPE; знаки от `(seed, qsa_layer, kv_head, K/V, dim)`. Decode берёт KV-голову как `(r % 24) / 12`.
- Sink 128 / window 256 / BMS 16 / Δ=128. Среднее вычитается после деквантования: `μ̂ = m · (u − 2^{β−1}) / 2^{β−1}`.
- Prefill режет чанк на подчанки `S ≤ 112`, чтобы кольцо window не затирало незапечатанные токены, и печатает BMS на границе чанка / `commit`.
- Индексатор `idx_pooled` остаётся FP32.
- Default `--kv` и `edge0/CONTRACT=5` не менялись.

## PR #2 — `--dstate fp16sr`

- Стохастическое округление `f32_to_f16_sr` с хешем `(layer, elem, pos)`.
- Рекуррентное состояние GDN хранится в `__half`; окно conv1d остаётся FP32.
- Накопление внутри шага — FP32; SR на записи состояния.
- Default `--dstate fp32` не менялся.

## Проверено на RTX 5080

- `qsa_parity --selftest` — indexer append, `qsa_index`, `topk_512`, `kv_gather`, `qsa_attend`.
- `test_sealkv_codec` — ортогональность RHT, std кодбука, encode/decode, побитовое совпадение с trellis-kv.
- `test_qsa_sealkv_parity` — fused attention vs деквантованный FP32-эталон, `N ∈ {1, 15, 16, 128, 272, 512, 2051}`, `mean_bits` 4 и 8, `USE_SPLIT`.
- `N = 512` без ручной нарезки в тесте: `sealkv_append_span` сам режет span на подчанки. Повтор 2026-12-23, лог `bench/gate34/test_qsa_sealkv_parity_n512.log`:
  - `mean_bits=4`: dense max_abs 1.118e-06 rel 5.091e-06; cap128 то же; partial-unsorted max_abs 3.815e-06 rel 4.949e-07; sealed=384.
  - `mean_bits=8`: dense max_abs 1.334e-06 rel 5.674e-06; cap128 то же; partial-unsorted max_abs 2.861e-06 rel 4.590e-07; sealed=384.
  - Все шесть случаев `N=512` — ok, весь тест `ALL PASSED`.
- `test_gdn_fp16sr` — конечность, нули без шума, bias на normal/subnormal, clamp `±65504`, NaN → `0x7E00`, 0-ULP повтор и MTP rollback, дрейф 262144 шагов.
- `-Xptxas=-v`: attention, seal/Viterbi и GDN store/load/apply без stack и spill.

Повторный Gate 3–4, 2026-12-23, `--prefill auto --resident-budget-gib 44`:

- Этап 5, `--dstate fp32`: top-1 int8 и SealKV совпал на 32K/128K/256K; KL 4.06e-8 / 0.00856 / 0.0265. NIAH sink, middle и window найдены на всех трёх длинах; 256K multi 3/3.
- Этап 5, скорость: SealKV prefill 1259 / 1257 / 1134 tok/s на 32K/128K/256K. Fused attention 0.062 ms при width 2051.
- Этап 7, первый прогон с по-токенным `fp16sr`: KL 0.146 / 0.00161 / 0.0177, prefill 375 / 441 / 361 tok/s.

Дозакрытие 2026-12-23, вечер:

- Prefill `fp16sr` больше не делает load/store на каждый токен: чанк целиком идёт в FP32 scratch, store один раз на границе чанка. Prefill SealKV+fp16sr: 32K 1176 tok/s, 64K 1246–1250 tok/s.
- Скачок KL 0.146 / corr 0.736 на 64K был у по-токенного `fp16sr`. После правки первый токен 64K: int8 vs SealKV KL 0.00558 corr 0.983; SealKV fp32 vs fp16sr KL 0.00588 corr 0.983. Серия 128 teacher-forced токенов: mean KL 0.00106 / 0.00117, top-1 128/128. Клипов `±65504` нет, NaN нет, указатели выровнены, pos в `[0, 65534]`.
- 256K agentic JSON: int8 и SealKV скопировали `REQ-7f3a91c2`, `ACC-88421`, `SKU-ORBIT-19`, `TRC-55aa10ef`.
- Decode `--spec 0` (окно 1 токен), 32K, 256 токенов: int8 51.36 tok/s, SealKV 24.65 tok/s. Ядра SealKV на шаг слоя: append 0.011 ms, seal 0.103 ms, rotate_q 0.009 ms, attn 0.058 ms, unrotate 0.004 ms.
- Причина 20 ms/токен: захват графа `T=1` откатывал SealKV attention на `num_splits = 1`, потому что prefill не выделял split scratch. После `qsa_sealkv_k4v4_prepare` захват пишет `num_splits=42`, scratch 1040256 B; decode 128 токенов на 32K: SealKV 43.86 tok/s, int8 45.16 tok/s.
- `qsa_sealkv_k4v4_prepare` выделяет буфер под максимальный `n_q` среди split-окон: need_max 1 486 080 B, alloc 1 497 600 B, per-device. Захват `--spec 2` пишет `n_q=2/3/4` и `num_splits=21/14/11` без отката. Тихий откат любого Split-KV пути внутри capture печатает одно предупреждение в stderr.
- `--spec 2`, middle NIAH, 64 токена: SealKV 29.15 / 30.64 / 29.39 tok/s, int8 28.74 / 30.65 / 27.44 tok/s на 32K/128K/256K. На 256K SealKV держит 1259 слотов кэша, int8 517.
- Чанковый `fp16sr`, 2026-12-24: KL vs fp32 0.00419 на 128K и 0.00465 на 256K, top-1 совпал; prefill 1257 / 1137 tok/s.

`ncu` по-прежнему закрыт `ERR_NVGPUCTRPERM`. PPL generate не печатает.
