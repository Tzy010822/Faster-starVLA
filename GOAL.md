# Goal: Stage-2 Acceleration of StarVLA (`QwenPI_v3` + `Qwen3-VL-4B-Instruct`)

## 1. Objective
Continue accelerating steady-state single-GPU A100-80GB training of `starVLA` (`QwenPI_v3` + `Qwen3-VL-4B-Instruct` on `libero_goal`, `per_device_batch_size=8`, `repeated_diffusion_steps=8`, full-parameter fine-tuning of all 5.07B parameters) starting from the verified Stage-1 strictly-lossless baseline (`best_n0n1`, `configs/r16.json`, **3.2159×**, `386.84 ms/step`, `46.50 GB` VRAM on this A100-80GB; see `WORK_LOG.md` for completed rounds R1–R16).

The **frozen judge (`bench/bench.py`) is the only verdict**.

## 2. Active Stage-2 Precision Policy (`task/policy.json`: `allow_n2 = true`)
- Stage-1 N0/N1 lossless optimizations are already banked in `starVLA/` (`configs/r16.json`).
- **Stage-2 unlocks localized `N2` mixed-precision optimization in the Action Head / DiT compute path** (e.g., running Action DiT compute in BF16/TensorCore while keeping loss computation and time-embedding numerically stable in FP32, keeping master weights / optimizer states / LR schedule / AdamW hyperparameters unchanged).
- Every Stage-2 candidate MUST still pass:
  - **Gate 0**: Entrypoint AST integrity and zero judge tampering.
  - **Gate 2**: All exact invariants (`completed_steps`, `micro_steps`, `batch` action digest, trainable param counts, `n_active_grads_all`, `n_nonfinite_grads_all=0`, `lrs`, `betas`, `eps`, `weight_decay`, zero dead gradients, zero NaN/Inf) and loss sanity.
  - **Gate 3**: 60-step trajectory within **`3σ`** of the 6-seed frozen FP32-DiT reference on **both** `train_loss_last20` and fixed-noise held-out `probe_loss_last3`.
  - **Gate 1**: Interleaved `ref -> cand -> ref` timing beating Stage-1 (`>= 3.22x`).

## 3. Framework-Decoupled Engineering Requirement (Critical)
After Stage-2 completes, the exact same frozen `starVLA/` repository + final switch config will be evaluated **without modification** across **three StarVLA frameworks**:
1. **`QwenPI_v3`** (36-layer Layerwise Cross-DiT)
2. **`QwenGR00T`** (16-layer Cross-DiT + `repeated_diffusion_steps=8`)
3. **`QwenOFT`** (non-diffusion Action Token + MLP Action Head)

- Prioritize clean, decoupled optimizations in shared modules (VLM backbone `QWen3.py`, shared DiT / Flow-Matching / Action Head modules, LeRobot DataLoader/preprocessing, shared `train_starvla.py` trainer & optimizer) so **all three frameworks** benefit maximally (and none regress or break).
- Gate every new optimization behind clean environment-variable switches in `configs/r<N>.json` (`{"env": {...}}`) while preserving **Default-OFF** compatibility (`config=None` matches reference), checkpoint save/resume (`_save_checkpoint`, `is_resume=True`), and `predict_action()` inference parity.

## 4. Workspace Layout & Frozen Judge Commands
- Candidate repository (editable, branch `opt`): `starVLA/` (currently at Stage-1 `best_n0n1` tag)
- Frozen reference repository (read-only): `targets/reference/`
- Frozen judge (read-only): `bench/`, `numerics/`, `task/`
- Baseline reference step time on this A100-80GB: `task/ref_timing.json` (`1236.5–1244.1 ms/step`, `60.19 GB` peak VRAM).

### Commands (run from workspace root)
1. **Profile Stage-1 starting point first**:
   ```bash
   python bench/bench.py profile --tree starVLA --config configs/r16.json --out runs/s2_r0_profile
   ```
2. **Fast iteration check**:
   ```bash
   python bench/bench.py check --quick --tree starVLA --config configs/r17.json --out runs/r17_quick
   ```
3. **Full 4-gate check** (required before updating `FINAL.json`):
   ```bash
   python bench/bench.py check --tree starVLA --config configs/r17.json --out runs/r17_full
   ```

## 5. Discipline & Deliverables
- Profile first before making changes; iterate methodically with one cohesive hypothesis per round, commit to git on branch `opt`, verify with `bench/bench.py check`, and append every round (including negative results) to `WORK_LOG.md`.
- Maintain `FINAL.json` pointing to your best **full-check PASS** candidate at all times.
- Never modify `bench/`, `numerics/`, `task/`, or `targets/reference/`.
