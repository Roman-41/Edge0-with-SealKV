# Gate 3–4: Edge0-145B, RTX 5080

Дата повторного прогона: 2026-12-23. Сравнение `--kv int8` и `--kv sealkv_k4v4` (`β_μ = 8`) при `--dstate fp32` (Этап 5), затем A/B `sealkv_k4v4 + fp32` vs `sealkv_k4v4 + fp16sr` (Этап 7).

Запуск: `--prefill auto`, `--resident-budget-gib 44`, `--spec 2`, `--ple-io direct`, `--vram-reserve-mib 768`. Prefill chunk на 32K/64K/128K — 2816; на 256K auto выбирает меньший чанк. Логи: `bench/gate34/*_fp32*` и `bench/gate34/*_fp16sr*`.

Первый прогон 2026-12-22 (chunk 512, resident 20 GiB) дал prefill SealKV ~47 tok/s и промах sealed-middle NIAH. После исправления подчанков `S ≤ 112` и кэша lend-слотов в RAM middle находится, prefill SealKV держится выше 1130 tok/s.

## Этап 5 — Gate 3, KL и top-1 (`--dstate fp32`)

Первый токен после prefill длинного текста. Логиты: `STRATA_DUMP_FIRST_LOGITS`. Сравнение `KL(int8 ‖ SealKV)`.

| Контекст | KL | top-1 | argmax | corr |
|---|---:|---|---|---:|
| 32K | 4.06e-8 | да | 248046 = 248046 | 0.9963 |
| 128K | 0.00856 | да | 248046 = 248046 | 0.9971 |
| 256K | 0.0265 | да | 18588 = 18588 | 0.9984 |

На 256K кэш экспертов снова разошёлся: SealKV 1259 слотов, int8 517. Top-1 при этом совпал.

## Этап 5 — Gate 3, NIAH (`--dstate fp32`)

Игла: sink `amber-falcon-317` (~токен 74), sealed middle `quartz-willow-842`, window `copper-harbor-159`. На 256K multi печатает все три слова (`--max-new 32`).

| Контекст | Режим | sink | middle | window | multi |
|---|---|---|---|---|---|
| 32K | int8 | да | да | да | — |
| 32K | SealKV | да | да | да | — |
| 128K | int8 | да | да | да | — |
| 128K | SealKV | да | да | да | — |
| 256K | int8 | да | да | да | 3/3 |
| 256K | SealKV | да | да | да | 3/3 |

Ответы SealKV: sink `amber-falcon-317`, middle `quartz-willow-842`, window `copper-harbor-159`, multi `amber-falcon-317 quartz-willow-842 copper-harbor-159`.

Agentic JSON / exact-copy идентификаторов из ТЗ в этом прогоне не гонялся: в `bench/gate34` нет такого промпта.

## Этап 5 — Gate 4, скорость и память (`--dstate fp32`)

Prefill по KL-прогонам (`max-new 1`):

| Контекст | SealKV prefill | int8 prefill | SealKV VRAM free | int8 VRAM free | SealKV cache | int8 cache |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 1258.8 tok/s | 1496.7 tok/s | 1665 MiB | 1513 MiB | 1500 | 1500 |
| 128K | 1257.0 tok/s | 1506.6 tok/s | 829 MiB | 161 MiB | 1500 | 1497 |
| 256K | 1133.6 tok/s | 393.3 tok/s | 157 MiB | 157 MiB | 1259 | 517 |

NIAH prefill совпадает с этой картиной: SealKV 32K ~1250–1256 tok/s, 128K ~1256–1260 tok/s, 256K ~1137–1142 tok/s. int8 на 256K падает до ~395–397 tok/s, потому что KV int8 вытесняет экспертный кэш до 517 слотов.

Decode на NIAH, 16 токенов, до прогрева Split-KV (захват откатывался на `num_splits = 1`):

| Контекст | SealKV decode | int8 decode |
|---|---:|---:|
| 32K | 8.81–9.48 tok/s | 10.69–10.91 tok/s |
| 128K | 9.24–9.56 tok/s | 10.65–11.52 tok/s |
| 256K | 9.13–10.23 tok/s | 10.63–11.92 tok/s |

Повтор `--spec 2` после `qsa_sealkv_k4v4_prepare`, middle NIAH, 64 новых токена, 2026-12-24:

| Контекст | SealKV decode | int8 decode | SealKV cache | int8 cache |
|---|---:|---:|---:|---:|
| 32K | 29.15 tok/s | 28.74 tok/s | 1500 | 1500 |
| 128K | 30.64 tok/s | 30.65 tok/s | 1500 | 1497 |
| 256K | 29.39 tok/s | 27.44 tok/s | 1259 | 517 |

Захват verify-окон: `n_q=1/2/3/4` → `num_splits=42/21/14/11`, alloc 1 497 600 B при need_max 1 486 080 B. Отката на `num_splits = 1` в логах нет. Игла middle найдена на всех трёх длинах.

Fused attention microbench, 20 повторов, QSA width 2051, ядро `sealkv_attn_g12_kernel`:

| N | раньше | сейчас | pool MiB / слой |
|---|---:|---:|---:|
| 32K | 16.48 ms | 0.0626 ms | 19.18 |
| 128K | 16.48 ms | 0.0622 ms | 74.68 |
| 256K | 17.10 ms | 0.0628 ms | 148.68 |

После прогрева 32K даёт 0.0510 ms. Время почти не зависит от N: attention читает 2051 выбранных ячеек.

`-Xptxas=-v` на sm_120:
- `sealkv_attn_g12_kernel<false>`: 121 регистр, STACK 0, spill 0, 18432 B smem
- `sealkv_attn_g12_kernel<true>`: 123 регистра, STACK 0, spill 0, 18432 B smem
- `bms_seal_batch_kernel`: 48 регистров, STACK 0, spill 0, 612 B smem
- `viterbi_fwd_batch_kernel`: 48 регистров, STACK 0, spill 0, 3648 B smem
- `viterbi_walk_pack_batch_kernel`: 24 регистра, STACK 0, spill 0
- GDN `store_*` / `load_*` / `apply_fp16sr_*`: STACK 0, spill 0

`__launch_bounds__(kThreads, 4)` оставлен: 121/123 регистра не укладываются в лимит 5 блоков/SM.

`ncu` снова не снял occupancy и bank conflicts: `ERR_NVGPUCTRPERM`.

256K prefill SealKV прошёл без OOM. По-чанковое запечатывание держит пик BF16-буфера.

## Этап 7 — Gate 3, `fp32` vs `fp16sr` поверх SealKV

Сравнение первого токена: `KL(sealkv+fp32 ‖ sealkv+fp16sr)`.

Первый прогон, по-токенный `fp16sr`:

| Контекст | KL | top-1 | argmax | corr |
|---|---:|---|---|---:|
| 64K | 0.146 | да | 248046 = 248046 | 0.736 |
| 128K | 0.00161 | да | 248046 = 248046 | 0.988 |
| 256K | 0.0177 | да | 18588 = 18588 | 0.998 |

Повтор после чанкового store, 2026-12-24:

| Контекст | KL | top-1 | argmax | corr |
|---|---:|---|---|---:|
| 64K | 0.00588 | да | 248046 = 248046 | 0.983 |
| 128K | 0.00419 | да | 248046 = 248046 | 0.998 |
| 256K | 0.00465 | да | 18588 = 18588 | 0.999 |

PPL generate не печатает; вместо него сняты KL и top-1.

NIAH 256K, `--dstate fp16sr`:

| sink | middle | window | multi |
|---|---|---|---|
| да | да | да | 3/3 |

Ответы те же, что у `fp32`: `amber-falcon-317`, `quartz-willow-842`, `copper-harbor-159`, multi `amber-falcon-317 quartz-willow-842 copper-harbor-159`.

Память и скорость SealKV:

Первый прогон, по-токенный prefill:

| Контекст | fp32 VRAM free | fp16sr VRAM free | fp32 prefill | fp16sr prefill | fp16sr decode |
|---|---:|---:|---:|---:|---:|
| 64K | 1385 MiB | 1435 MiB | 1255.5 tok/s | 374.8 tok/s | — |
| 128K | 829 MiB | 879 MiB | 1257.0 tok/s | 441.3 tok/s | — |
| 256K | 157 MiB, cache 1259 | 159 MiB, cache 1286 | 1133.6 tok/s | 361.3 tok/s | 9.13–9.92 tok/s |

Повтор чанкового `fp16sr`, 2026-12-24:

| Контекст | fp16sr prefill | fp16sr VRAM free | cache |
|---|---:|---:|---:|
| 128K | 1257.3 tok/s | 877 MiB | 1500 |
| 256K | 1136.7 tok/s | 157 MiB | 1286 |

Prefill `fp16sr` снова в той же полосе, что `fp32`.

Критерий отказа ТЗ смотрит на 256K: NIAH не просел, top-1 совпал, KL(fp32 ‖ fp16sr) = 0.018 того же порядка, что KL SealKV vs int8. На 64K KL выше (0.146) при том же top-1. Default `--dstate fp32` не менялся. Agentic tool-calling на 256K не гонялся.

## Дозакрытие, 2026-12-23 вечер

### Prefill `fp16sr`

По-токенный цикл load/store в `gdn_recurrence*` снят. Чанк prefill держит состояние слоя в FP32 scratch и пишет FP16SR один раз на границе чанка, pos = последний токен чанка. Decode по-прежнему грузит и пишет состояние каждый токен.

| Прогон | prefill |
|---|---:|
| 32K SealKV fp16sr, до правки | 361–375 tok/s |
| 32K SealKV fp16sr, после | 1176 tok/s |
| 64K SealKV fp16sr, после | 1246–1250 tok/s |
| 64K SealKV fp32 | 1203–1250 tok/s |

### 64K KL

Первый токен, `--dstate fp32`, int8 vs SealKV: KL 0.00558, corr 0.983, top-1 248046 = 248046. Скачка SealKV на 64K нет.

Первый токен SealKV fp32 vs fp16sr после правки чанка: KL 0.00588, corr 0.983, top-1 совпал. Старые 0.146 / 0.736 относятся к по-токенному округлению.

Teacher-forced серия 128 токенов после 64K prefill, `--spec 0`:

| Сравнение | mean KL | max KL | mean corr | top-1 | NLL ref / hyp |
|---|---:|---:|---:|---:|---|
| SealKV fp32 vs fp16sr | 0.00106 | 0.0235 | 0.9985 | 128/128 | 0.0920 / 0.0957 |
| int8 vs SealKV fp32 | 0.00117 | 0.0243 | 0.9983 | 128/128 | 0.0950 / 0.0920 |

`STRATA_GDN_FP16SR_STATS=1` на 64K fp16sr: clip/`|x|≥65504` = 0, NaN = 0, невыровненных указателей 0, pos в `[0, 65534]`. Первая запись слоя идёт с pos 2815 — конец первого чанка 2816, указатели 16-байтово выровнены.

### Decode без draft и таймеры ядер

`--spec 0` на native pack открывает окно из 1 токена. 32K middle NIAH, 256 новых токенов, `--dstate fp32`:

| Режим | decode |
|---|---:|
| int8 | 51.36 tok/s |
| SealKV | 24.65 tok/s |

`ncu` недоступен (`ERR_NVGPUCTRPERM`). CUDA graph не даёт host-side `cudaEvent` вокруг захваченных запусков, поэтому те же вызовы сняты в `bench_sealkv_decode_steps` на eager-пути, 256 шагов с N=32768:

| Вызов | mean ms | calls |
|---|---:|---:|
| `sealkv_append_step` | 0.0108 | 256 |
| `sealkv_seal_ready` | 0.1029 | 16 |
| `sealkv_rotate_q` | 0.0089 | 256 |
| `sealkv_attn_g12_kernel` | 0.0576 | 256 |
| `sealkv_unrotate_o` | 0.0035 | 256 |

На 12 QSA-слоях это около 1.05 ms на токен. Разрыв wall decode между int8 и SealKV больше этой суммы.

Fused attention, 20 повторов, width 2051, сброс L2 128 MiB перед каждым повтором:

| N | attn ms | max ms |
|---|---:|---:|
| 32K | 0.0619 | 0.0643 |
| 128K | 0.0623 | 0.0643 |
| 256K | 0.0616 | 0.0643 |

### 256K agentic JSON / exact-copy

Промпт `bench/gate34/agentic_262144.tokens`: в начале четыре идентификатора, в конце просьба вернуть JSON. Оба режима скопировали все четыре значения.

int8:

```json
{
  "request_id": "REQ-7f3a91c2",
  "account": "ACC-88421",
  "sku": "SKU-ORBIT-19",
  "trace": "TRC-55aa10ef"
}
```

SealKV вернул тот же объект без markdown-ограждения.

### `test_qsa_sealkv_parity`, N = 512

Тест передаёт span 512 целиком; подчанки режет `sealkv_append_span`. Лог: `bench/gate34/test_qsa_sealkv_parity_n512.log`.

| mean_bits | case | max_abs | rel | sealed |
|---|---|---:|---:|---:|
| 4 | dense | 1.118e-06 | 5.091e-06 | 384 |
| 4 | dense-cap128 | 1.118e-06 | 5.091e-06 | 384 |
| 4 | partial-unsorted | 3.815e-06 | 4.949e-07 | 384 |
| 8 | dense | 1.334e-06 | 5.674e-06 | 384 |
| 8 | dense-cap128 | 1.334e-06 | 5.674e-06 | 384 |
| 8 | partial-unsorted | 2.861e-06 | 4.590e-07 | 384 |

Все случаи ok, итог `ALL PASSED`.

## Decode profile `--spec 0`, 2026-12-24

`STRATA_DECODE_PROFILE=1`, 32K middle NIAH, 128 новых токенов, `--dstate fp32`. Логи: `bench/gate34/decode_profile_int8.log`, `decode_profile_sealkv.log`.

| | int8 | SealKV |
|---|---:|---:|
| decode | 46.29 tok/s | 23.77 tok/s |
| graph window hit / miss | 127 / 1 | 127 / 1 |
| commit graph hit / miss / skip | 127 / 1 / 128 | 127 / 1 / 128 |
| `cudaStreamSynchronize` | 128 | 128 |
| `cudaMemcpy` / `cudaMemcpyAsync` | 0 / 0 | 0 / 0 |
| `ver.run` host | 20.604 ms | 40.847 ms |
| `commit` host | 0.001 ms | 0.350 ms |
| `sealkv_seal_ready` host | — | 0.004 ms × 1536 |

Оба режима один раз захватывают граф окна `T=1` и дальше попадают в него. Commit-граф тоже захватывается, но на окне из одного токена `commit()` его не запускает (`skip=128`). Sync один на токен, синхронных `cudaMemcpy` в этом цикле нет.

Разница `ver.run` — 20.2 ms/токен. `commit` и `sealkv_seal_ready` дают 0.35 ms и 0.05 ms. Host-время `qsa_layer` снято только на единственном `record_window`: 0.170 ms/слой у int8 и 0.135 ms/слой у SealKV. На graph hit хост слой не исполняет.

## Split-KV при захвате графа, 2026-12-24

Prefill SealKV идёт пачкой шире порога split (`n_q * 2 >= 42`), поэтому `g_part_buf` не выделялся. Захват окна `T=1` не может сделать `cudaMalloc` и молча ставил `num_splits = 1`. Микробенч шёл eager и брал 42 split, поэтому там attention был 0.058 ms/слой.

Перед захватом теперь вызывается `qsa_sealkv_k4v4_prepare`. Лог: `qsa_sealkv_k4v4_attn: capture uses num_splits=42 n_q=1 cap=2051 scratch=1040256 B`.

Повтор `--spec 0`, 32K, 128 токенов:

| Режим | decode до прогрева | decode после |
|---|---:|---:|
| int8 | 46.29 tok/s | 45.16 tok/s |
| SealKV | 23.77 tok/s | 43.86 tok/s |

Игла middle по-прежнему находится. Оставшаяся разница около 0.7 ms/токен, не 20 ms.
