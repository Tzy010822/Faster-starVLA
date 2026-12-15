# Faster-starVLA

Accelerated training for [`starVLA/starVLA`](https://github.com/starVLA/starVLA) (`starVLA_dev @ 68239d1`) produced with [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (Antigravity `agy` + Gemini 4 Neon `high`).

All optimizations live in shared modules behind **default-OFF** `OPT_*` environment switches (`presets/README.md`) and can be loaded with one click via `--speed_preset presets/fast.env`, `STARVLA_PRESET=presets/fast.env`, or `bash scripts/train_fast.sh`—leaving every upstream YAML config and launch script 100% unmodified when disabled.

## Headline Results (1 × NVIDIA A100-SXM4-80GB)

### 1. Frozen-Judge Acceptance (`QwenPI_v3` + `Qwen3-VL-4B-Instruct`, 5.07B full-parameter fine-tuning on `libero_goal`, `bs=8, R=8`)

| Metric | Result |
|---|---|
| **Official `check --final` speedup (Stage-2 `best_final`, `configs/r23.json`)** | **4.59×** (`4.5922×`: `1237.363 → 269.448 ms/step`, interleaved `ref → cand → ref`, `drift = 0.52%`, `spread = 0.33%`, `29.69 samples/s`; prior A100 run `4.5851×` / `r23_full` `4.6106×`) |
| **Stage-1 strictly lossless N1 milestone (`best_n0n1`, `configs/r16.json`, full-FP32 DiT)** | **3.20×** official (`1242.943 → 388.434 ms/step`, old A100) / **3.22×** cross-machine re-verify (`1244.050 → 386.840 ms/step`, `+0.50%`, new A100) |
| **Peak VRAM reduction** | **60.19 → 46.55 GB** (**−13.64 GB**) |
| **GPU roofline utilization (`prof_r23`)** | **97.3% GPU busy** (5-stream overlap `41.7 ms/step`, short kernels `0.5%`, `TritonFusedAdamW` `1.75–1.86 TB/s` ≈ 91% A100 HBM peak) |
| **Judge verdict & numerical tier** | **`PASS` (`final: true`)** across Gates 0–3, measured tier **`N1`** (`max_rel_loss = 0.000746 < 0.1%`, zero exact/gradient failures; `evaluator_sha256 = dc2231b1…c30ec2f`, `source_digest = 7e054337…dac59dd`) |
| **Gate 3 (paired 60-step 3σ trajectory, 6 frozen seeds) & LOO calibration** | **`equivalent`**: `train_loss_last20 +1.18σ`, `probe_loss_last3 +0.18σ` (within `±3σ`); `numerics traj-loo` **PASS** (`0/14` variant rejections, `0/14` control passes) |
| **Real-path validation (`real_path.sh`)** | **3/3 PASS**: `train+save 118.69 s`, `is_resume=True 96.24 s`, `predict_action()` `[1, 8, 7]` (`rel_l2 = 1.739e-3`), `strict=True` checkpoint cross-load into unmodified upstream (`missing=[], unexpected=[]`) |

### 2. Framework-Decoupled Cross-Framework Generalization (Frozen `best_final` Code, Zero Per-Framework Edits)

Evaluated on the same A100-SXM4-80GB across three StarVLA frameworks (`Qwen3-VL-4B-Instruct` + `libero_goal`, `bs=8`) with **zero code modifications between frameworks**:

| Framework | Reference (`ms` / VRAM) | Default-OFF (`ms` / Ratio / VRAM) | Stage-1 `fast_lossless_n1.env` | **Stage-2 `fast.env`** | Stage-2 / Stage-1 | VRAM Saved |
|---|---:|---:|---:|---:|---:|---:|
| **`QwenPI_v3`** (5.07B, 36L Layerwise Cross-DiT, `R=8`) | `1246.15 ms` / `60.19 GB` | `1239.02 ms` (`1.0058×`) / `60.19 GB` | `386.26 ms` (**3.23×**) / `46.50 GB` | **`270.19 ms` (4.61×) / `46.55 GB`** | **1.43×** | **−13.64 GB** |
| **`QwenGR00T`** (4.60B, 16L Interleaved DiT, `R=8`) | `790.05 ms` / `46.05 GB` | `784.51 ms` (`1.0071×`) / `46.05 GB` | `369.67 ms` (**2.14×**) / `38.83 GB` | **`250.95 ms` (3.15×) / `38.89 GB`** | **1.47×** | **−7.16 GB** |
| **`QwenOFT`** (4.50B, non-diffusion MLP Head) | `592.73 ms` / `41.86 GB` | `591.00 ms` (`1.0029×`) / `41.86 GB` | `286.57 ms` (**2.07×**) / `37.34 GB` | **`256.97 ms` (2.31×) / `37.38 GB`** | **1.12×** | **−4.48 GB** |

## One-Click Usage (Non-Breaking Default-OFF)

Existing StarVLA commands and YAML configs remain **100% untouched** when no preset is selected:

```bash
# Unmodified upstream baseline (all OPT_* switches default OFF)
python3 starVLA/training/train_starvla.py --config_yaml <path/to/config.yaml>

# Option 1: One-click launcher (loads presets/fast.env automatically)
bash scripts/train_fast.sh --config_yaml <path/to/config.yaml>

# Option 2: Direct CLI flag on train_starvla.py
python3 starVLA/training/train_starvla.py \
  --speed_preset presets/fast.env \
  --config_yaml <path/to/config.yaml>

# Option 3: Environment variable (works with python3 or accelerate launch)
STARVLA_PRESET=presets/fast.env python3 starVLA/training/train_starvla.py \
  --config_yaml <path/to/config.yaml>

# Strictly lossless N1 preset (keeps Action DiT in full FP32)
STARVLA_PRESET=presets/fast_lossless_n1.env bash scripts/train_fast.sh \
  --config_yaml <path/to/config.yaml>
```

See [`presets/README.md`](presets/README.md) for the complete 38-switch reference table and individual override rules.

## Key Optimizations (Architecture-Decoupled)

1. **All-Framework Shared VLM, Trainer & Optimizer Layer** (`QWen3.py`, `qwen3_triton_ops.py`, `cublaslt_linear.py`, `cudagraph_runner.py`, `triton_adamw.py`, `train_starvla.py` — drives **`QwenOFT` 2.31×** and benefits all frameworks):
   - Skip discarded `lm_head` (`logits_to_keep=slice(0, 0)`) and training KV cache (`use_cache=False`); GPU image preprocessing + double-buffered pinned H2D staging; sync-free DeepStack `index_add_` & causal mask (442 → 3 `cudaStreamSynchronize`/step).
   - Right-padded static `PAD_MULT=8` native FlashAttention-2 GQA (`is_causal=True, enable_gqa=True`), single-graph compiled Vision/LLM blocks, and direct fast forward bypassing 74 HF `@check_model_inputs` hooks/step.
   - Deterministic Triton VLM kernels (`qwen3_triton_ops.py`): LLM `RMSNorm`, `Add+RMSNorm`, barrier-free 0-copy `QK-RMSNorm+RoPE`, and Vision `LayerNorm`, `Add+LayerNorm`, 0-copy-V `QKV-RoPE-Split`.
   - Pure-C++ deterministic `cublasLt` (`CUBLAS_COMPUTE_32F`) with 2-stream concurrent GEMMs inside CUDA Graph (`dx || dw`, `gate || up`, `q || k || v` with `beta=1` in-place `dx` accumulation, Vision `dx || dw_bgrad`).
   - Whole-stage zero-copy CUDA Graphs + `OPT_CG_ZEROCOPY_GRADS` (eliminates `10.74 GB/step` DtoD grad clones & `10.2 GB` VRAM); uint64-packed multi-tensor `TritonFusedAdamW` + fused GPU `grad_scale` clipping (`1.75–1.86 TB/s`) + deterministic 1-step async CPU prefetch.
2. **Flow-Matching / Action DiT Shared Layer** (`cross_attention_dit.py`, `GR00T_ActionHeader.py`, `QwenGR00T.py` — accelerates both **`QwenPI_v3`** and **`QwenGR00T` 3.15×**):
   - Cross-attention K/V deduplication across `repeated_diffusion_steps=8` + folded `R*T_q` SDPA (`8×` smaller K/V GEMMs), 6-block chunked compilation with merged K/V & `temb` projections, and DiT CUDA Graph.
   - Localized Action DiT BF16 mixed-precision (`OPT_DIT_BF16=1`, keeping master weights, grads, optimizer states, `timestep_encoder`, norms, `action_decoder`, and MSE loss in FP32), outer FP32 autocast fix for BF16 SDPA, and 1-launch Triton FP32→BF16 weight packing (`OPT_DIT_BF16_TRITON_CAST=1`).
3. **`QwenPI_v3` Pure Cross-Attention & Projectors Layer** (`LayerwiseFM_ActionHeader.py`, `QwenPI_v3.py` — amplifies **`QwenPI_v3` to 4.61×**):
   - Dead `future_tokens` elimination (auto-guarded by `not interleave_self_attention`) with **bitwise-exact Triton Philox4x32-10 `sliced_dropout`** (preserving exact CRN RNG streams in both FP32 and BF16) + 4D stacked zero-copy `LLM → 36×Projectors → DiT` pipeline.

## Documentation & Verification Records

- [`presets/README.md`](presets/README.md) — One-click presets (`fast.env`, `fast_lossless_n1.env`) and full `OPT_*` switch table
- [`docs/measurement.md`](docs/measurement.md) — Frozen 4-gate judge protocol, cross-machine reproducibility check, roofline breakdown, and record inventory
- [`docs/validation.md`](docs/validation.md) — `real_path.sh` train/save/resume/`predict_action`, `strict=True` upstream checkpoint load, and 3-framework × 4-mode generalization matrix
- [`WORK_LOG.md`](WORK_LOG.md) — Complete 24-round ResearchBoost-Agent optimization log (R0–R24, including rejected directions)
- [`results/final_check/check.json`](results/final_check/check.json) — Official `check --final` PASS record (`4.5922×`, Tier `N1`, `8/8 verify_case PASS`)
- [`UPSTREAM_README.md`](UPSTREAM_README.md) — Original `starVLA/starVLA` README (`LICENSE` preserved unchanged)
