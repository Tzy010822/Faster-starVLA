# Measurement Protocol & Performance Breakdown

## 1. Frozen 4-Gate Judge Protocol

All optimization rounds (Stage-1 R1–R16 and Stage-2 R17–R24) were evaluated against an unmodified frozen upstream tree (`starVLA/starVLA` `starVLA_dev @ 68239d1`) using the read-only bubblewrap-sandboxed harness (`bench/`, `numerics/`, `task/`):

- **Workload**: `QwenPI_v3` + `Qwen/Qwen3-VL-4B-Instruct` (`5,071.087M` parameters, 100% trainable full-parameter fine-tuning), `libero_goal` (`train_fixture`: 50 episodes / 6,497 frames; `probe_fixture`: 10 held-out episodes / 1,136 frames), `per_device_batch_size=8`, `repeated_diffusion_steps=8`, single-GPU native mode (`STARVLA_DISABLE_DEEPSPEED=1`).
- **Hardware**: `1 × NVIDIA A100-SXM4-80GB` (400W TDP, CUDA 12.4, Driver 580.82.07), `PyTorch 2.6.0+cu124`, `Transformers 4.57.0`, `flash-attn 2.7.4.post1`, `Python 3.11.17`.
- **Gate 0 (Integrity)**: Entrypoint AST & tamper verification (`problems = []`).
- **Gate 1 (Interleaved Timing)**: A–B–A `ref_pre → cand → ref_post` CUDA-event timing (`warmup = 6`, `timed = 24`, max allowed reference drift `6%`).
- **Gate 2 (2-Step Deterministic Numerics)**: Calibrated stratified GPU FP32 `_View` (2,100 gates across every architectural family; `numerics.selftest` `{"ok": true, "failed": []}`) + full 5.07B-parameter active-gradient and finiteness audit in `invariants()`.
- **Gate 3 (60-Step Trajectory `3σ`)**: Frozen 6-seed reference distribution (`seeds = [101, 202, 303, 404, 505, 606]`, `train_loss_last20 = 0.5824 ± 0.0159`, `probe_loss_last3 = 0.6928 ± 0.0425`, `k = 3.0`), checked with paired seed `101`.

## 2. Cross-Machine Reproducibility (Prior A100 vs New A100)

Stage-1 (`R1–R16`, strictly lossless N1 with `allow_n2 = false`) completed on an A100-SXM4-80GB node (`gpu-a100-hm-euw4a0-1h7yv1nwnxphf`). Before unlocking Stage-2 (`allow_n2 = true`), the workspace migrated to a fresh A100-SXM4-80GB node (`gpu-a100-hm-ass1c0-bq1up2oojcfc`) where a fresh Baseline was recorded and Stage-1 `best_n0n1` (`configs/r16.json`) was re-verified:

| Measurement | Prior A100 | New A100 | Delta |
|---|---:|---:|---:|
| Baseline interleaved `ref_ms` | `1242.943 ms` (`60.19 GB`) | `1244.050 ms` (`60.19 GB`) | **+0.09%** |
| Stage-1 `best_n0n1` `cand_ms` | `388.434 ms` (`46.50 GB`) | `386.840 ms` (`46.50 GB`) | **−0.41%** |
| Stage-1 `best_n0n1` speedup | **3.1999×** | **3.2159×** | **+0.50%** |
| Gate 2 `max_rel_loss` | `0.000600` (`N1`) | `0.000600` (`N1`) | **0.00%** |

## 3. Stage-by-Stage Roofline Evolution (`QwenPI_v3`)

| Training Stage | Baseline (R0) | Stage-1 `best_n0n1` (R16) | **Stage-2 `best_final` (R23)** | Notes |
|---|---:|---:|---:|---|
| `Action DiT (fwd + bwd)` | `~680 ms` | `124.40 ms` | **`25.28 ms`** | **26.9×** total (**4.92×** over R16) via KV dedup, dead-token skip, chunk compile, CG & localized BF16 |
| `Qwen3-VL LLM (fwd + bwd)` | `~260 ms` | `137.29 ms` | **`126.52 ms`** | Right-pad FA2 GQA, fast forward, 2-stream `cublasLt`, Triton RMSNorm/QK+RoPE, CG |
| `Qwen3-VL Vision (fwd + bwd)` | `~180 ms` | `55.78 ms` | **`51.16 ms`** | Batched SDPA, 2-stream Vision `cublasLt`, Triton LN/Add+LN/0-copy-V QKV-RoPE, CG |
| `clip_grad_norm + AdamW` | `121.44 ms` | `52.98 ms` | **`52.90 ms`** | Uint64 multi-tensor `TritonFusedAdamW` + fused `grad_scale` (`1.75–1.86 TB/s` ≈ 91% A100 HBM) |
| `Inputs + zero_grad + gaps` | `~67 ms` | `~22.6 ms` | **`~13.5 ms`** | GPU preprocess, async prefetch, `cudaStreamSynchronize` 441 → 3; **GPU Busy = 97.3%** |
| **Total Steady-State Step** | **`1237.36–1248.90 ms`** | **`386.84–388.43 ms`** | **`269.41–269.61 ms`** | **4.5922× official `check --final` / 4.6121× same-machine** |
| **Peak VRAM** | **`60.19 GB`** | **`46.50 GB`** | **`46.55 GB`** | **−13.64 GB** (`OPT_CG_ZEROCOPY_GRADS` + KV dedup + dead-token skip) |

## 4. Committed Judge Records & Automatic Verification (`8/8 PASS`)

This repository commits the complete frozen judge and verification artifacts verified by `ResearchBoost-Agent/scripts/verify_case.py` (**8/8 PASS**):

- **Judge manifest (`judge.sha256`)**: `33/33` exact matches covering every committed non-binary file in `bench/`, `numerics/`, and `task/`.
- **`evaluator_sha256`**: `dc2231b1ec14274d26fa76d9a76b49b791c9071bf076f48191a301f94c30ec2f` (64-char SHA-256 reproduced from `bench/` and `numerics/`).
- **`source_digest`**: `7e054337126cc175f1f414553f90f8ffdba31109e97c7c8f06d0e23b8dac59dd` (64-char SHA-256 reproduced directly from judged commit `a87bbd4`).
- **Final check (`results/final_check/check.json`)**: `status = PASS`, `final = true`, `tier = N1`, `speedup = 4.5922` (`1237.363 → 269.448 ms/step`, `drift = 0.52%`, `spread = 0.33%`).
- **Gate 3 (`results/final_check/cand_traj/s101.r0.json` + `gate3_traj.json`)**: `equivalent` (`train_loss_last20 +1.18σ`, `probe_loss_last3 +0.18σ`, `k = 3.0`).
- **Trajectory σ (`task/ref_traj/s101..s606.r0.json` + `task/traj_frozen.json`)**: 6-seed reference σ recomputed and matched exactly.
- **LOO Calibration (`task/traj_loo.json`, `task/calib_variant/`, `task/calib_control/`)**: legitimate N0 variant (`OPT_QWEN_SKIP_LM_HEAD=1, OPT_QWEN_NO_CACHE=1`) `0 of 14` rejections, degraded LR control (`lr_scale = 0.05`) `0 of 14` passes (`ok = true`).
