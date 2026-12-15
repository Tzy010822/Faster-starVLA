# End-to-End & Cross-Framework Validation

## 1. Real-Path Contract Verification (`real_path.sh`, `results/real_path_summary.json`)

Executed automatically by the harness on `best_final` (`configs/r23.json`) against the live `VLATrainer` pipeline:

| Check | Result | Measured Output |
|---|---|---|
| **Phase 1: Train + Save Checkpoint** | **PASS** | `118.69 s` (10 steps + full `11.41 GB` `steps_10_pytorch_model.pt` save) |
| **Phase 2: Resume (`is_resume=True`)** | **PASS** | `96.24 s` (`completed_steps` & LR scheduler restored cleanly, finite losses) |
| **Phase 3: Inference (`predict_action`)** | **PASS** | Output shape `[1, 8, 7]`, all finite |
| **Cross-Tree `strict=True` Load** | **PASS** | Checkpoint saved under `configs/r23.json` loads with `strict=True` into unmodified `starVLA/starVLA @ 68239d1` (`missing = []`, `unexpected = []`) |
| **`predict_action()` Numerical Parity** | **PASS** | Same checkpoint & sample (`best_final` vs unmodified upstream): `max_abs_diff = 6.086e-3`, **`rel_l2 = 1.739e-3`** |

Stage-1 `best_n0n1` (`configs/r16.json`) also passed `real_path.sh` 3/3 (`train+save 119.5 s`, `resume 96.9 s`, `predict_action [1, 8, 7]`, `rel_l2 = 1.396e-3`).

## 2. Same-Machine Cross-Framework Matrix (`results/cross_framework_summary.json`)

Using the **exact frozen `best_final` code tree with zero per-framework edits**, all three StarVLA frameworks were benchmarked on the same `1 × NVIDIA A100-SXM4-80GB` (`Qwen/Qwen3-VL-4B-Instruct` + `libero_goal`, `per_device_batch_size=8`):

| Framework | Mode | Step Time (`ms`) | Spread | Speedup vs Ref | Peak VRAM (`GB`) | VRAM Δ |
|---|---|---:|---:|---:|---:|---:|
| **`QwenPI_v3`** (5.07B) | Reference (`68239d1`) | `1246.154` | `1.12%` | `1.0000×` | `60.19` | — |
| | Default-OFF (`best_final`, no preset) | `1239.020` | — | `1.0058×` | `60.19` | `0.00 GB` |
| | Stage-1 (`presets/fast_lossless_n1.env`) | `386.264` | `0.33%` | **3.2262×** | `46.50` | `−13.69 GB` |
| | **Stage-2 (`presets/fast.env`)** | **`270.191`** | **`0.49%`** | **4.6121×** | **`46.55`** | **`−13.64 GB`** |
| **`QwenGR00T`** (4.60B) | Reference (`68239d1`) | `790.045` | `1.28%` | `1.0000×` | `46.05` | — |
| | Default-OFF (`best_final`, no preset) | `784.505` | — | `1.0071×` | `46.05` | `0.00 GB` |
| | Stage-1 (`presets/fast_lossless_n1.env`) | `369.673` | `0.28%` | **2.1371×** | `38.83` | `−7.22 GB` |
| | **Stage-2 (`presets/fast.env`)** | **`250.952`** | **`0.40%`** | **3.1482×** | **`38.89`** | **`−7.16 GB`** |
| **`QwenOFT`** (4.50B) | Reference (`68239d1`) | `592.725` | `2.49%` | `1.0000×` | `41.86` | — |
| | Default-OFF (`best_final`, no preset) | `590.996` | — | `1.0029×` | `41.86` | `0.00 GB` |
| | Stage-1 (`presets/fast_lossless_n1.env`) | `286.567` | `0.92%` | **2.0684×** | `37.34` | `−4.52 GB` |
| | **Stage-2 (`presets/fast.env`)** | **`256.972`** | **`0.53%`** | **2.3066×** | **`37.38`** | **`−4.48 GB`** |

Both `QwenGR00T` and `QwenOFT` also passed `predict_action()` smoke tests (`shape = (1, 8, 7)`, all finite) under `presets/fast.env`.

## 3. Unit Tests (Default-OFF & Preset Safety)

```bash
PYTHONPATH=. python3 -m unittest -v tests/test_speed_preset.py
```

Verifies default-OFF no-op behavior, literal `KEY=VALUE` parsing, shell-override precedence, `--speed_preset null` disable semantics, malformed input rejection, exact key-for-key parity between `presets/{fast,fast_lossless_n1}.env` and `configs/{r23,r16}.json`, and Python syntax compilation of all 12 touched modules.
