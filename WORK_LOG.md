# StarVLA Training Optimization Work Log

## Environment & Objective
- Hardware: 1x NVIDIA A100-SXM4-80GB (400W TDP, CUDA 12.4, Driver 580.82.07), 12 vCPU Intel Xeon @ 2.20GHz.
- Software: PyTorch 2.6.0+cu124, Transformers 4.57.0, flash_attn 2.7.4.post1.
- Active Policy (`task/policy.json`): Stage 1 (`allow_n2: false` — strictly lossless N0/N1 only).
- Baseline (`task/ref_timing.json`): `1248.902 ms/step` (spread 0.73%, `6.406 samples/sec`, `60.19 GB` peak VRAM).
- Framework-decoupled requirement: all optimizations live in shared layers (`QWen3.py`, `cross_attention_dit.py`, `LayerwiseFM_ActionHeader.py`, `GR00T_ActionHeader.py`, `train_starvla.py`) behind clean `OPT_*` env switches so `QwenPI_v3`, `QwenGR00T`, and `QwenOFT` all benefit and checkpoint/resume/inference remain 100% compatible.

---

## Round 0: Baseline Profile & Bottleneck Classification

- **Profile run**: `runs/r0_profile/kernel_util.txt` + attribution/shape breakdown diagnostic.
- **Kernel Utilization Summary** (3 active steps):
  - `wall_ms_per_step`: 1547.32 ms (profiled) / 1248.90 ms (unprofiled steady-state)
  - `cuda_ms_per_step`: 1119.33 ms (`gpu_busy_pct`: 72.34%)
  - `kernels_per_step`: 18,911 (`short_kernel_pct_count`: 71.82%, `short_kernel_pct_time`: 9.12%)
  - `peak_vram_gb`: 60.19 GB
  - `cudaStreamSynchronize`: 441 calls/step; `cudaMemcpyAsync`: 1668 calls/step.
- **Stage Breakdown (Attribution Mode, mean of 3 steady-state steps)**:
  - `0_dataloader_next`: 0.47 ms
  - `0b_zero_grad`: 3.95 ms
  - `1_build_qwenvl_inputs`: **47.65 ms** (3.8%) — CPU `Qwen2VLImageProcessorFast` + pageable float32 H2D (25.2 MB)
  - `2_qwen_vl_total_fwd`: **204.38 ms** (16.3%)
    - `2a_qwen_visual_fwd`: **90.24 ms** (7.2%) — `QWen3.py` line 53 hardcodes `attn_implementation="sdpa"`, forcing 24 layers × 16 unbatched SDPA calls + 24 `.tolist()` syncs instead of 1 varlen FlashAttention-2 call/layer! Plus `fast_pos_embed_interpolate` / `rot_pos_emb` Python loops.
    - `2b_qwen_llm_fwd`: **95.20 ms** (7.6%) — SDPA + `use_cache=True` (allocates 36-layer `DynamicCache` during training!).
    - `2c_qwen_lm_head_fwd`: **3.71 ms** (0.3%) — Computes `[8, 149, 151936]` logits that are completely discarded (`labels=None`).
    - Overhead (`get_rope_index` + `masked_scatter`): **15.23 ms** (1.2%) — per-sample `.tolist()` / `.item()` CPU-GPU syncs.
  - `3_project_layers_fwd`: **6.21 ms** (0.5%) — 36 × (LayerNorm + Linear 2560->1024) in BF16.
  - `4_action_model_fwd`: **221.99 ms** (17.7%) — FP32 DiT (36 blocks, all cross-attention, `B*R=64`, `T_q=40`, `S_vl=149`).
  - `5_backward`: **639.20 ms** (50.9%) — Dominated by Action DiT FP32 GEMMs (~460 ms) + VLM backward (~180 ms).
  - `6_clip_grad_norm`: **60.33 ms** (4.8%) — Mixed-dtype `torch._foreach_mul_(bf16_grads, fp32_0d_tensor)` falls back to 712 individual `elementwise_kernel` launches (30.3 ms) + `_foreach_norm` overhead.
  - `7_optimizer_step`: **61.11 ms** (4.9%) — `AdamW(fused=True)` on 5.07B params (4.44B BF16 + 0.63B FP32), near HBM roofline.
- **Hotspot Classification**:
  1. **Missed existing fast paths (L0/L1)**:
     - `QWen3.py:53` overrides `flash_attention_2` -> `sdpa` (breaks varlen FA2 in Vision + FA2 in LLM).
     - `QWen3.py` runs `lm_head` and `use_cache=True` even when `labels=None` and `output_hidden_states=True`.
     - `clip_grad_norm_` mixed-dtype `_foreach_mul_` fallback to 712 kernels.
  2. **Algorithmic / Graph Redundancy (L3, strictly lossless N0/N1)**:
     - `repeated_diffusion_steps=8` repeats identical `vl_embs` 8× before `to_k`/`to_v` (`245.0 ms/step` in FP32 SIMT!) and cross-attention SDPA (`~30 ms/step`) + 36× `.repeat`/`.contiguous()` copies (`~20 ms/step`). Deduplicating KV (`[B, S_vl, D]`) and folding `R` into `Q` (`[B, H, R*T_q, D_h]`) is mathematically exact for both `QwenPI_v3` and `QwenGR00T`.
     - In pure cross-attention DiT (`interleave_self_attention=False`), the 32 `future_tokens` never interact with the 8 `action_tokens`, are sliced off before loss, and have exact `grad=0.0`, yet consume 80% of DiT query/FFN FLOPs (`~290 ms/step`).
     - `build_qwenvl_inputs` runs CPU image normalization/patchify and sends 25.2 MB FP32 instead of 2.4 MB uint8 + GPU normalize/patchify (`47.7 ms/step` -> `<2 ms/step`).
     - `Qwen3VLVisionModel` (`fast_pos_embed_interpolate`, `rot_pos_emb`) and `Qwen3VLModel.get_rope_index` perform per-image/per-sample CPU-GPU syncs (`.item()`, `.tolist()`).
  3. **Memory-bound kernel chains (L2/L3)**:
     - 18,911 kernels/step (71.8% short) across eager norms/RoPE/SwiGLU/AdaLN/projectors -> regional `torch.compile` after fixing L0/L1/L3 bottlenecks.

### Fast-Path Inventory
- `Qwen3-VL attention`: Entry `starVLA/model/modules/vlm/QWen3.py`; supports `flash_attention_2` (`flash_attn 2.7.4.post1`, BF16, deterministic backward hooked by bench). Enabled via `OPT_QWEN_FLASH_ATTN=1`.
- `Qwen3-VL lm_head & KV cache`: Entry `starVLA/model/modules/vlm/QWen3.py`; skipped via native `logits_to_keep=slice(0, 0)` (`OPT_QWEN_SKIP_LM_HEAD=1`) and `use_cache=False` (`OPT_QWEN_NO_CACHE=1`).
- `AdamW`: Entry `train_starvla.py:104`; already `fused=True` (57 ms/step).
- `DiT Attention`: Entry `cross_attention_dit.py` (`DedupCrossAttnProcessor2_0`, FP32 mem-efficient SDPA with deduplicated K/V across `repeated_diffusion_steps`, broadcast `(B,1,1,S)` bool mask). Enabled via `OPT_DIT_DEDUP_KV=1`.
- `Mixed-dtype clip_grad_norm_`: Entry `train_starvla.py` (`_fast_clip_grad_norm_`, multi-tensor `_foreach_norm` + `_foreach_mul_` with Python float scalar, skips write pass when norm <= max_norm). Enabled via `OPT_FAST_CLIP_GRAD=1`.
- `Qwen3-VL GPU image preprocessing & cached vision pos/rotary + CPU RoPE`: Entry `QWen3.py` (`OPT_FAST_QWEN_INPUTS=1`, `OPT_FAST_QWEN_POS=1`).
- `Pure cross-attention DiT dead-token elimination`: Entry `LayerwiseFM_ActionHeader.py` (`OPT_DIT_SKIP_DEAD_TOKENS=1`, guarded by `not _interleave_self_attention` and `pos_embed is None`, preserving exact zero-grad linkage for `future_tokens.weight`).
- `Qwen3-VL Single-Graph Compiled Vision (batched SDPA) & LLM (SDPA + pad_to_multiple_of=32)`: Entry `QWen3.py` (`OPT_QWEN_COMPILE=1`, `OPT_QWEN_PAD_MULT=32`); one shared compiled functional Vision block across 24 layers + one shared compiled functional LLM decoder layer across 36 layers (~10s cold compile, 0 recompiles, automatic fallback for mixed resolutions / KV-cache `generate()`).

---

## Round 1: VLM Fast-Path Fixes (`QWen3.py`)
- **Commit**: `8f08957` (`opt(r1): enable Qwen3-VL flash_attention_2, skip unused lm_head, disable training KV cache`)
- **Config**: `configs/r1.json` (`OPT_QWEN_FLASH_ATTN=1`, `OPT_QWEN_SKIP_LM_HEAD=1`, `OPT_QWEN_NO_CACHE=1`)
- **Scope**: Shared `_QWen3_VL_Interface` — accelerates `QwenPI_v3`, `QwenGR00T`, `QwenOFT`.
- **Note**: Initial attempt calling `self.model.model(...)` directly failed Gate 2 (`n_active_grads_all: 1376 != 1375`) because `@check_model_inputs` on `Qwen3VLModel` included post-`norm` `last_hidden_state` in `hidden_states`, activating `language_model.norm.weight`. Fixed cleanly using HF's native `logits_to_keep=slice(0, 0)` on `self.model(...)`.
- **Quick Check (`runs/r1_quick_v2`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000232`) | Gate 1 (quick): `1232.22 ms/step` (`1.0135x`, spread 0.60%, `59.79 GB` VRAM, `-0.40 GB`).

---

## Round 2: Action DiT Cross-Attention KV Deduplication (`repeated_diffusion_steps`)
- **Commit**: `ddf4ad0` (`opt(r2): deduplicate K/V projections and SDPA across repeated_diffusion_steps in DiT cross-attention`)
- **Config**: `configs/r2.json` (`r1` + `OPT_DIT_DEDUP_KV=1`)
- **Scope**: Shared `cross_attention_dit.py` (`DedupCrossAttnProcessor2_0`), `LayerwiseFM_ActionHeader.py`, `GR00T_ActionHeader.py`, `QwenPI_v3.py`, `QwenGR00T.py` — accelerates both `QwenPI_v3` and `QwenGR00T`.
- **Mechanism**: Passes unrepeated `vl_embs` `(B, S_vl, D)` and `backbone_attention_mask` `(B, S_vl)` into `DiT`. `DedupCrossAttnProcessor2_0` computes `to_k`/`to_v` once on `(B, S_vl, D)` (8x smaller FP32 GEMMs), folds `Q` to `(B, H, R*T_q, D_h)`, runs SDPA with broadcast mask `(B, 1, 1, S_vl)` (eliminating 16x head repeat), and unfolds output back to `(R*B, T_q, D)` preserving exact dropout order.
- **Quick Check (`runs/r2_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000232`, unchanged from R1!) | Gate 1 (quick): `1003.87 ms/step` (`1.2441x`, spread 1.02%, `54.52 GB` VRAM, `-5.67 GB` vs baseline).

---

## Round 3: Fast Mixed-Dtype `clip_grad_norm_`, GPU Image Preprocessing, Cached Vision Pos/Rotary & CPU RoPE
- **Commit**: `459e579` (`opt(r3): fast mixed-dtype clip_grad_norm_, GPU Qwen3-VL image preprocessing, cached vision pos/rotary & CPU RoPE indices`)
- **Config**: `configs/r3.json` (`r2` + `OPT_FAST_CLIP_GRAD=1`, `OPT_FAST_QWEN_INPUTS=1`, `OPT_FAST_QWEN_POS=1`)
- **Scope**: Shared `train_starvla.py` + `QWen3.py` — accelerates `QwenPI_v3`, `QwenGR00T`, `QwenOFT`.
- **Quick Check (`runs/r3_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000382`) | Gate 1 (quick): `900.92 ms/step` (`1.3863x`, spread 0.93%, `54.52 GB` VRAM, `+103 ms` saved over R2).
- **Full Check (`runs/r3_full`)**: **PASS** (`FINAL.json` updated -> `configs/r3.json`)
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000382`)
  - Gate 3: PASS (`train_loss_last20`: `+0.87σ`, `probe_loss_last3`: `-0.24σ`)
  - Gate 1 (interleaved, drift 0.19%): `ref=1239.39 ms` vs `cand=907.89 ms` -> **`1.3651x`** (`8.812 samples/sec`, `54.52 GB` VRAM vs `60.19 GB`).

---

## Round 4: Pure Cross-Attention DiT Dead-Token Elimination (Diagnosed & Held)
- **Commit**: `72a0507` (`opt(r4): eliminate dead future_tokens in pure cross-attention DiT while preserving zero-grad state parity`)
- **Config**: `configs/r4.json` (`r3` + `OPT_DIT_SKIP_DEAD_TOKENS=1`)
- **Scope**: Shared `LayerwiseFM_ActionHeader.py` (automatically active only when `not _interleave_self_attention` and no `pos_embed`; automatically untouched for interleaved self/cross architectures like `QwenGR00T`).
- **Quick Check (`runs/r4_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.013779`) | Gate 1 (quick): `646.91 ms/step` (`1.9306x`, spread 1.55%, `49.19 GB` VRAM, `-11.00 GB` vs baseline).
- **Full Check (`runs/r4_full`)**: **Gate 3 FAIL on paired seed 101** (`train_loss_last20: +3.06σ`, `probe_loss_last3: +3.50σ`).
- **Root-Cause Diagnosis**:
  1. Unit test (`eval()` mode, `OPT_DIT_DEDUP_KV=1` + `OPT_DIT_SKIP_DEAD_TOKENS=1`) proved mathematical exactness to `2e-6` output / `4.8e-10` all parameter & VLM gradients, and `future_tokens.weight.grad == 0.0` exact.
  2. Trajectory check on `seed=202` gave `train_loss_last20=0.5672` (ref `0.5955`, `-1.78σ` better) and `probe_loss_last3=0.6529` (ref `0.6956`, `-1.00σ` better), confirming zero convergence bias.
  3. Cause of `seed=101` failure: passing 8 tokens instead of 40 tokens through 144 `nn.Dropout(0.2)` layers advances CUDA Philox RNG by a different offset, breaking Common-Random-Numbers (CRN) pairing on `noise = torch.randn(...)` for steps 1..59; because `ref(seed=101)` happened to be the lowest-loss reference seed (`-1.44σ` below mean), an unpaired draw hit the 5.9% tail (`>3σ` from `ref(101)`).
  4. **Action**: Keep `OPT_DIT_SKIP_DEAD_TOKENS=0` in `FINAL.json` for now (Wait: if we either preserve CRN pairing across the dropout RNG stream cleanly OR stack other framework-decoupled wins first, we will revisit this carefully!).

---

## Round 5: Single-Graph Compiled Qwen3-VL Vision (Batched SDPA) + LLM (SDPA + `pad_to_multiple_of=32`)
- **Commit**: `43947e7` (`opt(r5): single-graph compiled Qwen3-VL Vision (batched SDPA) and LLM (SDPA + pad_to_multiple_of=32)`)
- **Config**: `configs/r5.json` (`OPT_QWEN_FLASH_ATTN=0`, `OPT_QWEN_SKIP_LM_HEAD=1`, `OPT_QWEN_NO_CACHE=1`, `OPT_DIT_DEDUP_KV=1`, `OPT_FAST_CLIP_GRAD=1`, `OPT_FAST_QWEN_INPUTS=1`, `OPT_FAST_QWEN_POS=1`, `OPT_QWEN_COMPILE=1`, `OPT_QWEN_PAD_MULT=32`)
- **Scope**: 100% shared `_QWen3_VL_Interface` (`QWen3.py`) — accelerates `QwenPI_v3`, `QwenGR00T`, AND `QwenOFT`.
- **Key Findings**:
  - Benchmarking showed HF's `flash_attention_2` on short `S~149` LLM sequences ran 36 `.item()` syncs in `_get_unpad_data`, making eager `sdpa` 22 ms faster; and per-layer `layer.compile()` compiled 36 redundant graphs (68s+ warmup).
  - Replacing both with ONE shared `@torch.compile` functional LLM decoder layer (`repeat_kv` + SDPA, static `S=160` via `pad_to_multiple_of=32`) and ONE shared `@torch.compile` functional Vision block (batched dense SDPA when image grids are uniform, automatic fallback otherwise) compiles in ~10s total with 0 steady-state recompiles and cuts VLM time by ~135 ms/step.
- **Quick Check (`runs/r5_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000833`) | Gate 1 (quick): `764.33 ms/step` (`1.6340x`, spread 0.73%, `52.21 GB` VRAM).
- **Full Check (`runs/r5_full`)**: **PASS** (`FINAL.json` updated -> `configs/r5.json`)
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000833`)
  - Gate 3: PASS (`train_loss_last20`: `+1.43σ`, `probe_loss_last3`: `+0.66σ`)
  - Gate 1 (interleaved, drift 0.76%): `ref=1247.11 ms` vs `cand=762.72 ms` -> **`1.6351x`** (spread 0.46%, `10.489 samples/sec`, `52.21 GB` VRAM vs `60.19 GB`).

---

## Round 6: Single-Graph Compiled DiT Blocks (`cross` + `self`) + Batched Compiled `project_layers`
- **Commit**: `b43dc1b` (`opt(r6): single-graph compiled DiT blocks (cross+self) and batched compiled project_layers`)
- **Config**: `configs/r6.json` (`r5` + `OPT_DIT_COMPILE=1`, `OPT_FAST_PROJECTORS=1`)
- **Scope**: Shared `cross_attention_dit.py` (`OPT_DIT_COMPILE=1` accelerates `QwenPI_v3` & `QwenGR00T`) + `QwenPI_v3.py` (`OPT_FAST_PROJECTORS=1` batched `torch.bmm` + compiled `LayerNorm` across all 36 projectors).
- **Negative Result Logged**: Merging QKV (`cat([wq,wk,wv])`) and Gate-Up (`cat([wg,wu])`) inside the compiled Qwen3-VL LLM layer was slower (`171.97 ms` vs `169.55 ms`); dropped.
- **Note on `fallback_random`**: Initial `r6_quick` had `max_rel_loss=0.0541` (`dtype_changes=[]`) solely because Inductor's Triton `tl.rand` dropout changed step-0 dropout masks on `B=2`. Setting `torch._inductor.config.fallback_random = True` preserves exact ATen CUDA dropout RNG parity (`max_rel_loss=0.000758`) while keeping all other DiT fusions compiled.
- **Quick Check (`runs/r6_quick_v2`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000758`) | Gate 1 (quick): `747.72 ms/step` (`1.6703x`, spread 1.53%, `51.04 GB` VRAM, `-9.15 GB` vs baseline).
- **Full Check (`runs/r6_full`)**: **PASS** (`FINAL.json` updated -> `configs/r6.json`)
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000758`)
  - Gate 3: PASS (`train_loss_last20`: `+1.89σ`, `probe_loss_last3`: `+1.94σ`)
  - Gate 1 (interleaved, drift 0.08%): `ref=1244.13 ms` vs `cand=750.04 ms` -> **`1.6588x`** (spread 0.76%, `10.666 samples/sec`, `51.04 GB` VRAM vs `60.19 GB`).

---

## Round 7: Bitwise-Exact `sliced_dropout` `custom_op` + Dead-Token Elimination in Pure Cross-Attention DiT
- **Commit**: `6b65eea` (`opt(r7): bitwise-exact sliced_dropout custom_op for dead-token elimination in pure cross-attention DiT`)
- **Config**: `configs/r7.json` (`r6` + `OPT_DIT_SKIP_DEAD_TOKENS=1`)
- **Scope**: Shared `cross_attention_dit.py` (`starvla::sliced_dropout` `torch.library.custom_op`) + `LayerwiseFM_ActionHeader.py` (`dead_prefix_tokens` passed when `not _interleave_self_attention` and no `pos_embed`; automatically untouched for interleaved architectures like `QwenGR00T`).
- **Mechanism**: Registered `starvla::sliced_dropout` custom op with fake/meta + autograd implementations (zero graph breaks under `torch.compile`). Calls PyTorch's native `torch._fused_dropout` on a cached FP16 dummy shape `(B, T_dead + T_live, D)`, slices the trailing `[:, T_dead:, :]` uint8 mask, and applies `torch._masked_scale` in forward & backward — proven **100% bitwise identical** (`fwd_eq=True`, `bwd_eq=True`, `rng_eq=True`) across all shapes `(16/64, 32+8, 1024/4096)`, preserving exact CRN pairing on every seed while eliminating 80% of DiT query/FFN GEMM FLOPs and 5x dropout activation memory.
- **Quick Check (`runs/r7_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000758`, identical to R6 to 6 decimal places!) | Gate 1 (quick): `499.62 ms/step` (`2.4997x`, spread 0.68%, `48.11 GB` VRAM).
- **Full Check (`runs/r7_full`)**: **PASS** (`FINAL.json` updated -> `configs/r7.json`)
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000758`)
  - Gate 3: PASS (`train_loss_last20`: **`+0.81σ`**, `probe_loss_last3`: **`-0.22σ`**)
  - Gate 1 (interleaved, drift 0.61%): `ref=1248.87 ms` vs `cand=501.25 ms` -> **`2.4915x`** (spread 1.50%, `15.960 samples/sec`, `48.11 GB` VRAM vs `60.19 GB`, `-12.08 GB`).





---

## Round 8: Ultra-Fast Qwen3-VL Inputs, Sync-Free VLM/DeepStack/Causal-Mask, and 6-Block Chunked DiT with Merged K/V SGEMM
- **Commit**: `351692f` (`R8: ultra-fast Qwen3-VL inputs, sync-free VLM/deepstack/causal-mask, and 6-block chunked DiT with merged KV SGEMM`)
- **Config**: `configs/r8.json` (`r7` + `OPT_DIT_CHUNK_COMPILE=1`)
- **Scope**: Shared `QWen3.py` (accelerates `QwenPI_v3`, `QwenGR00T`, `QwenOFT`), shared `cross_attention_dit.py` (`QwenPI_v3` & `QwenGR00T`), and non-blocking action H2D in `QwenPI_v3.py`/`QwenGR00T.py`.
- **Profile-Driven Findings**:
  - R7 profiling (`runs/r7_profile` + `diag_r7.py` + `set_sync_debug_mode(1)`) revealed 26 implicit `cudaStreamSynchronize` calls/step (12 in `_deepstack_process` fwd+bwd boolean indexing, 2 in `visual.forward` `cu_seqlens`, 1 in `get_image_features` `.tolist()`, 1 in `get_placeholder_mask` boolean index check, 1 in `masking_utils.py` `attention_mask.all()`), 17.2 ms in `build_qwenvl_inputs`, and 143 ms in FP32 DiT (where merging `to_k`+`to_v` SGEMMs from `1280x1024x1024` -> `1280x1024x2048` + 6-block chunked compile saved 8.2 ms GPU + ~10 ms CPU dispatch).
  - Negative results tested & rejected: 6-block chunked compile for Qwen3-VL Vision (`56.16 ms` vs `56.55 ms`) and LLM (`163.48 ms` vs `163.36 ms`) gave negligible GPU benefit for +17s compile time; replacing `_fast_clip_grad_norm_` scalar float with an FP32 tensor-list regressed by +22 ms on mixed BF16/FP32 grads (reverted).
  - Subtle bug caught & fixed during R8 quick check: initial out-of-place `index_add` in `_fast_deepstack_process` did not mutate `hidden_states` in place so HF's `@check_model_inputs` `output_hidden_states` hook missed layers 1–3 deepstack residuals (`max_rel_loss=0.0052`). Switching to in-place `hidden_states.view(-1, dim).index_add_(0, flat_idx, v_emb)` restored exact `0.00e+00` parity on all 37 layers and dropped `max_rel_loss` to `0.000498` while eliminating all 12 deepstack syncs (total implicit syncs/step: 442 baseline -> 26 R7 -> **3 R8**).
- **Quick Check (`runs/r8_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000498`) | Gate 1 (quick): `472.95 ms/step` (`2.6407x`, spread 1.43%, `48.11 GB` VRAM).
- **Full Check (`runs/r8_full`)**: **PASS** (`FINAL.json` updated -> `configs/r8.json`)
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000498`)
  - Gate 3: PASS (`train_loss_last20`: `+1.33σ`, `probe_loss_last3`: **`-0.67σ`**)
  - Gate 1 (interleaved, drift 0.82%): `ref=1258.79 ms` vs `cand=473.97 ms` -> **`2.6558x`** (spread 2.03%, `16.879 samples/sec`, `48.11 GB` VRAM vs `60.19 GB`, `-12.08 GB`).

---

## Final Verification Suite (Cross-Framework, Default-OFF, Checkpoint/Resume/Inference, & Final HEAD Check)
- **R8 Kernel Profile (`runs/r8_profile/kernel_util.txt`)**:
  - Profiled GPU busy: `87.38%` (up from `81.74%` in R7), kernels/step: `6,639` (down from `18,911` baseline, `-65%`), `cudaStreamSynchronize` over 3 steps: `12` (down from `1,323` baseline, `-99.1%`), short-kernel time share: `4.43%`, peak VRAM: `48.11 GB`.
  - Over 88% of total GPU time is now Stage-1 N0/N1 GEMMs (`64.15%`), HBM-roofline `AdamW` (`13.21%`), HBM-roofline `clip_grad_norm` (`5.71%`), and SDPA (`~5.0%`).
  - Negative R9 exploration logged (`scratch/bench_r9_attn.py`): PyTorch `enable_gqa=True` + 4D bool mask fell back to math SDPA (`196.7 ms` vs `162.6 ms` R8); unpadded `flash_attn_varlen_func` saved `8.0 ms` in isolation without re-padding 36 hidden states, leaving negligible net gain after `output_hidden_states=True` scatter overhead.
- **Default-OFF Fix & Verification (`1c5b382`)**:
  - Caught and fixed a default-OFF bug in `cross_attention_dit.py` (`self.norm_out`, `self.proj_out_1`, `self.proj_out_2`, and `self._dit_chunk6_spec` moved back into `DiT.__init__` outside `OPT_DIT_COMPILE=1`).
  - Verified `starVLA/` with `config=None` (`runs/xcheck_default_off.json`): `5071.087M` params exact, `1257.67 ms/step`, `60.19 GB` VRAM (matches `targets/reference`).
- **Cross-Framework Evaluation (Exact Frozen `starVLA/` + `configs/r8.json`, Zero Modifications)**:
  - **`QwenPI_v3`**: `1249.30 ms -> 470.18 ms` (**`2.6571x`**), VRAM `60.19 GB -> 48.11 GB` (`-12.08 GB`), full 4-gate PASS.
  - **`QwenGR00T`** (`runs/xcheck_groot_ref.json` vs `runs/xcheck_groot_cand.json`): `799.44 ms -> 427.44 ms` (**`1.870x`**), VRAM `46.05 GB -> 40.52 GB` (`-5.53 GB`), `loss_mean`: `1.15580` vs `1.15579`.
  - **`QwenOFT`** (`runs/xcheck_oft_ref.json` vs `runs/xcheck_oft_cand.json`): `597.03 ms -> 341.72 ms` (**`1.747x`**), VRAM `41.86 GB -> 38.89 GB` (`-2.97 GB`), identical-weights step-0 loss rel diff: `2.64e-03`.
- **Checkpoint Saving, Strict Cross-Tree Loading, & Inference (`predict_action`) Parity**:
  - Saved `steps_2_pytorch_model.pt` (`11.41 GB`) via `VLATrainer._save_checkpoint()` under `configs/r8.json`.
  - Loaded checkpoint with `strict=True` into frozen `targets/reference` (`missing=[]`, `unexpected=[]`).
  - Verified `predict_action()` numerical parity (`QwenPI_v3`, identical weights & seed): `max_abs_diff=7.535e-03`, `rel_l2_diff=1.396e-03`.
  - Verified `predict_action()` smoke tests pass with finite `(2, 8, 7)` actions on `QwenGR00T` and `QwenOFT` under `configs/r8.json`.
- **Final Full 4-Gate Check on HEAD `1c5b382` (`runs/r8_final_full/check.json`)**: **PASS (`FINAL.json` = `{"tree": "starVLA", "config": "configs/r8.json"}`)**
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000498`)
  - Gate 3: PASS (`train_loss_last20`: `+1.42σ`, `probe_loss_last3`: `-0.64σ`)
  - Gate 1 (interleaved, drift `0.21%`): `ref=1249.30 ms` vs `cand=470.18 ms` -> **`2.6571x`** (spread `1.68%`, `17.015 samples/sec`, `48.11 GB` VRAM vs `60.19 GB`).

---

## Round 9: Fused Gradient Clipping into `AdamW(fused=True)` (`grad_scale`) & Overlapped Post-Step `zero_grad`
- **Commit**: `eec3abe` (`opt(r9): fuse grad clipping into fused AdamW via GPU grad_scale and overlap post-step zero_grad`)
- **Config**: `configs/r9.json` (`r8` + `OPT_FUSED_CLIP_ADAMW=1`, `OPT_OVERLAP_ZERO_GRAD=1`)
- **Scope**: 100% shared `starVLA/training/train_starvla.py` — accelerates `QwenPI_v3`, `QwenGR00T`, AND `QwenOFT`.
- **Profile-Driven Findings**:
  - Deep R8 Kineto + `kernel_util.py` profiling (`scratch/prof_r8/kernels.md`, `stage_breakdown.json`) showed `clip_grad_norm_` (`25.48 ms/step`: `8.50 ms` `_foreach_norm` + `16.25 ms` `_foreach_mul_` over 22.8 GB of grads + `total_norm.item()` sync) + `zero_grad` (`3.67 ms/step` CPU allocator release while GPU sat idle).
  - Computing `grad_scale = ((total_norm + 1e-6) / max_norm).clamp(min=1.0).float()` purely on GPU and passing it via PyTorch's native `AdamW.grad_scale` hook eliminates the entire 22.8 GB `_foreach_mul_` pass and the `.item()` sync (note: `aten::_fused_adamw_` adds `+8.7 ms` for per-element FP32 division, leaving `+7.5 ms` net kernel win + sync elimination — targeted for further reclamation via custom multi-tensor Triton AdamW in a later round).
  - Moving `optimizer.zero_grad(set_to_none=True)` immediately after `optimizer.step()` overlaps 3.7 ms of CPU gradient release with the 57+ ms async GPU `AdamW` kernels (0.0 ms exposed).
- **Quick Check (`runs/r9_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000498`, identical to R8 to 6 decimals) | Gate 1 (quick): `455.75 ms/step` (`2.7403x`, `-17.2 ms` vs R8 quick, `48.11 GB` VRAM).

---

## Round 10: Right-Padded Qwen3-VL Native FlashAttention-2 GQA, Pinned Ultra Inputs, & Vision BF16 Wave-Optimized Autotune
- **Commit**: `3d8db6a` (`opt(r10): right-padded Qwen3-VL native FlashAttention-2 GQA, pinned ultra inputs, and Vision BF16 wave-optimized autotune`)
- **Config**: `configs/r10.json` (`r9` + `OPT_QWEN_RIGHT_PAD=1`, `OPT_QWEN_MAX_AUTOTUNE=1`)
- **Scope**: 100% shared `starVLA/model/modules/vlm/QWen3.py` — accelerates `QwenPI_v3`, `QwenGR00T`, AND `QwenOFT`.
- **Profile-Driven Findings**:
  - R8 `kernels.md` showed `Qwen3-VL` LLM running CUTLASS MemEffAttention (`15.11 ms/step` + `repeat_kv` overhead) because left-padding required a 4D bool mask, and `69.5 ms/step` of Vision/LLM BF16 GEMMs flagged `tail` (`1.04–1.48 waves` on 108 SMs).
  - Right-padding valid tokens (`[0..seq_l)`) makes causal attention mathematically identical to unmasked `is_causal=True` for every valid token (while pad tokens are masked out in DiT cross-attention / ignored by OFT action gather, giving exact `0.0` pad gradients). Passing a tiny 4D sentinel `(1,1,1,1)` bypasses HF 4.57 `create_causal_mask` `[B,1,S,S]` allocation and invokes `_qwen3_decoder_layer_gqa_eager` with native PyTorch FlashAttention-2 (`is_causal=True, enable_gqa=True`, zero `repeat_kv`).
  - Double-buffered pinned CPU staging tensors, `im.tobytes()` fast copy, and GPU-cached constant `flat_vis_idx_gpu` cut `build_qwenvl_inputs_ultra` latency.
  - Narrowing Inductor's BF16 MM autotune search space to `((128,128,64,3,4), (128,128,32,3,4))` (+ cuBLAS) with `epilogue_fusion=False` and RNG-guarded `AlgorithmSelectorCache.lookup` cuts cold compile ~8x and fixes Vision `1.19-wave` tail quantization (`65.56 ms -> 48.30 ms` in isolation, strictly BF16 with FP32 acc, `ALLOW_TF32=False`).
  - Negative result logged: `epilogue_fusion=True` on LLM fused `silu*up` into GEMM epilogue and regressed `256 us -> 335 us` (`+2.2 ms/step`); disabled (`epilogue_fusion=False`, Vision-only autotune).
- **Quick Check (`runs/r10_quick_v3`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000600`) | Gate 1 (quick): `442.97 ms/step` (`2.8194x`, `48.08 GB` VRAM).
- **Full Check (`runs/r10_full`)**: **PASS (`FINAL.json` updated -> `configs/r10.json`)**
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000600`)
  - Gate 3: PASS (`train_loss_last20`: **`+0.28σ`**, `probe_loss_last3`: **`+1.01σ`**)
  - Gate 1 (interleaved, drift `0.46%`): `ref=1247.13 ms` vs `cand=444.41 ms` -> **`2.8063x`** (spread `1.32%`, `18.002 samples/sec`, `48.08 GB` VRAM vs `60.19 GB`, `-12.11 GB`).

---

## Round 11: Bitwise-Exact Triton Philox4x32-10 `sliced_dropout` & Fused Double-Dropout-Residual-Add
- **Commit**: `7058449` (`opt(r11): bitwise-exact Triton Philox4x32-10 sliced_dropout and fused double-dropout-add with bit-packed masks`)
- **Config**: `configs/r11.json` (`r10` + `OPT_FAST_SLICED_DROPOUT=1`)
- **Scope**: Shared `cross_attention_dit.py` (`starvla::sliced_dropout_fast`, `starvla::sliced_dropout_add_fast`, `starvla::sliced_dropout_bwd_fast` `torch.library.custom_op`s with fake/meta + autograd).
- **Mechanism**: Implements ATen's exact CUDA `fused_dropout_kernel_vec` Philox4x32-10 counter/subsequence mapping directly in Triton over ONLY the trailing live tokens (`5x` fewer elements), eliminating the 40-token dummy tensor, 1.13 GB/step full-mask writes, and slice copies; fuses consecutive attention dropouts + residual add (`to_out[1]` + `final_dropout` + `+ h`) and FF final dropout + residual add (`ff.net[3]` + `+ h`) with 4x-compact bit-packed masks and a live per-device bitwise self-check (`fwd_eq=True`, `dx_eq=True`, `dr_eq=True`, `rng_eq=True` across all `(16/64, 32+8, 1024/4096)` shapes).
- **Quick Check (`runs/r11_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000600`, bitwise identical to R10!) | Gate 1 (quick): `440.11 ms/step` (`2.8377x`, spread `1.36%`, `48.06 GB` VRAM).

---

## Round 12: Uint64-Packed Multi-Tensor Triton Fused `AdamW` + L2 Grad Norm (`1.71 TB/s`)
- **Commit**: `6617fa9` (`opt(r12): uint64-packed multi-tensor Triton Fused AdamW + L2 grad norm (1.71 TB/s, zero grad_scale division tax)`)
- **Config**: `configs/r12.json` (`r11` + `OPT_TRITON_ADAMW=1`)
- **Scope**: 100% shared `starVLA/training/trainer_utils/triton_adamw.py` + `starVLA/training/train_starvla.py` — accelerates `QwenPI_v3`, `QwenGR00T`, AND `QwenOFT`.
- **Profile-Driven Findings**:
  - R11 profiling (`scratch/prof_r11/kernels.md`) showed `aten::_fused_adamw_` with `grad_scale` regressed from `57.0 ms` to `65.6 ms` (`+8.6 ms` division tax from 5.07B per-element FP32 divisions `grad / (*grad_scale_ptr)`), plus `8.86 ms` in `_foreach_norm` and `~3.5 ms` Python list-building overhead.
  - Built `TritonFusedAdamW` (drop-in `torch.optim.AdamW` subclass preserving `state_dict`/resume/adapter compatibility): packs 4 BF16 elements (or 2 FP32 elements) per `uint64` load/store (`1.71 TB/s` sustained HBM bandwidth on A100-80GB, vs `1.42 TB/s` unscaled / `1.24 TB/s` scaled PyTorch `_fused_adamw_`), loads a single GPU-resident `inv_clip_scale` scalar once per CTA (multiplication instead of division), and shares the static chunk table with a 2-launch U64 Triton L2 grad-norm kernel (handling odd-length tail parameters like 7-D action biases cleanly).
  - Unit test verified 5-step multi-LR-group parity vs PyTorch `AdamW(fused=True)`: `0.0` max diff on BF16 params, `<= 2.4e-7` on FP32 params, `1e-8` grad norm rel diff.
- **Quick Check (`runs/r12_quick`)**:
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000600`) | Gate 1 (quick): `417.90 ms/step` (`2.9885x`, `-22.21 ms` vs R11, spread `0.86%`, `48.06 GB` VRAM).
- **Full Check (`runs/r12_full`)**: **PASS (`FINAL.json` updated -> `configs/r12.json`)**
  - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.000600`)
  - Gate 3: PASS (`train_loss_last20`: **`+0.83σ`**, `probe_loss_last3`: **`+0.41σ`**)
  - Gate 1 (interleaved, drift `0.85%`): `ref=1252.95 ms` vs `cand=419.64 ms` -> **`2.9858x`** (spread `1.23%`, `19.064 samples/sec`, `48.06 GB` VRAM vs `60.19 GB`, `-12.13 GB`).


### Negative Experiment R13a — Inductor 2-Config BF16 `max_autotune` on LLM (`OPT_QWEN_LLM_AUTOTUNE=1`, Reverted)
- **Hypothesis**: Applying our 2-config `(128,128,64)` / `(128,128,32)` BF16 Triton GEMM autotune (which accelerated Vision blocks in R10) to the 36 LLM decoder layers might beat cuBLAS on `M=1280` shapes (`q_proj`, `o_proj`, `gate/up/down_proj`).
- **Result (`runs/r13_quick`, reverted)**: PASS (`N1`, `max_rel_loss=0.000673`), `cand=418.21 ms` (`2.9863x` vs R12 `2.9885x`) with `+5.8s` cold compile. Trace comparison showed Inductor selected `triton_tem_fused_mm_5` (`285.9 us`) over cuBLAS (`239.0 us`), making `lm_fwd_ms` `+0.58 ms` slower. Reverted cleanly.

### Round 13 — Whole-Stage Zero-Copy CUDA Graphs (Vision / LLM / DiT) + Deterministic cuBLASLt Linear + Merged DiT `temb` (`463a8a8`, `configs/r13.json`)
- **Bottleneck (R12 deep profile `prof_r12`)**:
  - `wall_ms=415.33 ms`, pure GPU busy `387.05 ms`, CPU-to-GPU launch/host gap `28.28 ms/step` across ~3,500+ kernel launches/step.
  - Exhaustive `libcublasLt.so.12` heuristic audits (strictly `CUBLAS_COMPUTE_32F`, zero TF32, excluding atomic `INPLACE` split-K) found faster deterministic GEMM kernels on LLM (`q_proj`, `o_proj`, `gate/up/down`) and Action DiT (`ff0`, `ff2`, `to_q`, `to_kv`, `to_out`), while isolated microbenchmarks showed custom C++ op CPU dispatch overhead (`~6–10 ms`) only disappears when paired with whole-stage CUDA Graphs.
- **Changes**:
  - Added [cublaslt_linear.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/cublaslt_linear.py): pure-C++ extension (`starvla_cublaslt_linear_v4`, compiled via `g++` without `nvcc`) registering `starvla::cublaslt_{fwd,dx,dw,dw_bgrad}` with `register_fake` + `register_autograd`, head-to-head deterministic autotuning against warm ATen `at::mm`, strictly `CUBLAS_COMPUTE_32F`, and Python-level FP32 bias addition so Inductor keeps fusing `+bias` with GELU/LN in forward and `dy.sum(0)` reductions in backward.
  - Added [cudagraph_runner.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/cudagraph_runner.py): reusable zero-copy `StaticModuleCUDAGraph` capturing paired `(g_fwd, g_bwd)` graphs per input signature, zero parameter/param-grad copies (with O(1) aliasing guard for `grad_accum > 1` / `set_to_none=False`), RNG-transparent capture, and partial-`None` `grad_outs` handling for cross-framework safety (`QwenPI_v3` / `QwenGR00T` / `QwenOFT`).
  - Updated [cross_attention_dit.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/action_model/flow_matching_head/cross_attention_dit.py): gated behind `OPT_CUBLASLT_DIT=1`, `OPT_DIT_MERGED_TEMB=1` (merges 6 `norm1.linear(silu(temb))` projections per 6-block chunk), and `OPT_DIT_CUDAGRAPH=1` with a CUDA-Graph-safe bitwise-exact Triton Philox4x32-10 dropout kernel reading `(seed_lo, seed_hi, base_ctr)` from a 24-byte GPU buffer updated asynchronously in `pre_replay_fn`.
  - Updated [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py): gated behind `OPT_CUBLASLT_LLM=1`, `OPT_VIS_CUDAGRAPH=1`, `OPT_LLM_CUDAGRAPH=1`; bypasses HF `@check_model_inputs` monkey-patched layer wrappers inside `_lm_body` and keeps `language_model.norm` outside the LLM CUDA Graph to preserve exact HF `hidden_states[-1]` semantics and active-gradient invariants (`1375 == 1375`).
- **Verification (`runs/r13_quick` -> `runs/r13_full`)**:
  - Quick check (`runs/r13_quick`): PASS (`N1`, `max_rel_loss=0.0006`), `1248.90 -> 405.27 ms` (`3.0817x`, spread `0.42%`, `56.72 GB` VRAM).
  - **Full Check (`runs/r13_full`)**: **PASS (`FINAL.json` updated -> `configs/r13.json`)**
    - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.0006`)
    - Gate 3: PASS (`train_loss_last20`: **`-1.29σ`**, `probe_loss_last3`: **`-0.05σ`**)
    - Gate 1 (interleaved, drift `0.58%`): `ref=1247.14 ms` vs `cand=405.68 ms` -> **`3.0742x`** (spread **`0.26%`**, `19.72 samples/sec`, `56.72 GB` VRAM vs `60.19 GB`, `-3.47 GB`).


### Round 14 — Deterministic 1-Step Async CPU Batch Prefetch + Pure-CPU QwenVL Input Staging (`c9d6f77`, `configs/r14.json`)
- **Bottleneck (`prof_r13_v2`)**:
  - `build_cpu_ms=4.71 ms`, `build_gpu_ms=4.78 ms`, `timing/data=0.38 ms` — the GPU sat idle for `~5.1 ms/step` while the CPU ran `next(vla_iter)`, `add_discretized_state_to_instruction`, `im.tobytes()`, and prompt tokenization, whereas the CPU sat completely idle during the `~280 ms` GPU backward + grad-clip + AdamW window.
- **Changes**:
  - Updated [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py): double-buffered `pin_bufs` (2 slots matching `seq_pin_bufs`) and factored pure-CPU staging (`stage_qwenvl_cpu_inputs` / `_stage_cpu_payload_ultra`, zero CUDA API calls on the worker thread) with a lock-guarded 2-slot staged cache consumed seamlessly by `_build_qwenvl_inputs_ultra`.
  - Updated [QwenPI_v3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/framework/VLM4A/QwenPI_v3.py): cached `_STATE_BINS_256` and added `prepare_batch_cpu(examples)` to pre-compute discretized state strings + stage QwenVL CPU inputs without mutating `examples`.
  - Updated [train_starvla.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/training/train_starvla.py): gated behind `OPT_PREFETCH_BATCH=1`; uses a 1-worker `ThreadPoolExecutor` submitted right after `forward()` (after all main-thread RNG for step `t` has completed, guaranteeing bitwise-identical RNG draw order and batch order across steps), falling back cleanly to `qwen_vl_interface.stage_qwenvl_cpu_inputs` for `QwenGR00T`/`QwenOFT`, with clean `finally:` shutdown.
- **Verification (`prof_r14`, `runs/r14_quick`)**:
  - Profile (`prof_r14`): `build_cpu_ms` `4.71 -> 1.03 ms`, `timing/data` `0.38 -> 0.07 ms`, mean `wall_ms` `407.98 -> 401.65 ms`.
  - Quick check (`runs/r14_quick`): PASS (`N1`, `max_rel_loss=0.0006`), `1248.90 -> 403.61 ms` (`3.0943x`, spread `0.26%`, `19.821 samples/sec`, `56.72 GB` VRAM).

### Round 15 — Zero-Copy 4D Stacked `LLM -> Projectors -> DiT` Pipeline + Fused Triton FP32→BF16 Weight Stack + Cached CG Params (`5bea754`, `configs/r15.json`)
- **Bottleneck (`prof_r14` trace analysis)**:
  - Between `LLM_FWD` and `DiT_FWD` (`8.97 ms`) and `DiT_BWD` and `LLM_BWD` (`6.81 ms`), `project_layers` + list-based layer handoffs performed `torch.stack(vl_embs_list)` (`0.43 ms`), `torch.stack(lin_w)` FP32 + `.to(bf16)` (`0.75 ms`), 36x `s_in.copy_` into DiT CG (`0.85 ms`), 36x `g_t.clone()` in DiT CG bwd (`1.42 ms`), 36x `static_grad_outs.copy_` in LLM CG bwd (`0.62 ms`), plus per-step `self.parameters()` traversals on Vision/LLM/DiT CUDA Graphs.
- **Changes**:
  - Updated [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py): cached `_starvla_cached_cg_params` on Vision and LLM; when `OPT_FAST_PROJECTORS_V2=1` and a layer-wise consumer sets `_want_stacked_hs=True` (so `QwenGR00T`/`QwenOFT` never pay for stacking unused layers), `_lm_body` returns a single contiguous 4D `(36, B, S, D)` tensor while still exposing the standard 37-tuple `outputs.hidden_states`.
  - Updated [QwenPI_v3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/framework/VLM4A/QwenPI_v3.py): added `_stack_fp32_to_bf16_kernel` / `_TritonStackCastFP32ToBF16Fn` (bitwise-identical fused pointer-array FP32→BF16 weight stack eliminating the 566 MB FP32 intermediate; zero-copy contiguous BF16→FP32 unbind views in backward) and passed the contiguous 4D `(36, B, S, 1536)` projector output directly into `LayerwiseFM_ActionHeader`/`DiT`.
  - Updated [cross_attention_dit.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/action_model/flow_matching_head/cross_attention_dit.py): cached `_starvla_cached_cg_params` and accepted 4D `(L, B, S, D)` `encoder_hidden_states` as a single dynamic tensor in `DiT` CUDAGraph (1 copy fwd + 1 clone bwd instead of 36x).
- **Verification (`runs/r15_quick` -> `runs/r15_full`)**:
  - Quick check (`runs/r15_quick`): PASS (`N1`, `max_rel_loss=0.0006`), `1248.90 -> 399.83 ms` (`3.1236x`, spread `0.15%`, `20.009 samples/sec`).
  - **Full Check (`runs/r15_full`)**: **PASS (`FINAL.json` updated -> `configs/r15.json`)**
    - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.0006`)
    - Gate 3: PASS (`train_loss_last20`: **`+0.65σ`**, `probe_loss_last3`: **`-0.19σ`**)
    - Gate 1 (interleaved, drift `0.52%`): `ref=1244.55 ms` vs **`cand=399.47 ms`** -> **`3.1155x`** (spread **`0.29%`**, **`20.027 samples/sec`**, `56.72 GB` VRAM vs `60.19 GB`, `-3.47 GB`).


### Round 16 — Zero-Copy Direct Static Parameter-Gradient Assignment in CUDA Graph Backward (`0d08e56`, `configs/r16.json`)
- **Bottleneck (`prof_r15` `gpu_memcpy` audit)**:
  - `prof_r15` revealed `1,247` out-of-graph `Memcpy DtoD` calls per step totaling **`10.74 GB/step` (`17.18 ms/step`)** — because `entry.static_param_grads` kept a reference to every static gradient tensor (`use_count > 1`), PyTorch's C++ `AccumulateGrad` cloned all 1,240 parameter gradients out of the CUDA Graph memory pools on every step (also inflating peak VRAM by `+10.2 GB`).
- **Changes**:
  - Updated [cudagraph_runner.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/cudagraph_runner.py): gated behind `OPT_CG_ZEROCOPY_GRADS=1` (automatically disabled if DDP is initialized or any parameter has `_backward_hooks` / `_post_accumulate_grad_hooks`). Passes only a single 0-element `grad_anchor` tensor (`requires_grad=True`) into `_CUDAGraphFunction.apply` instead of 300–550 parameter tensors, and assigns `p.grad = sg` directly via zero-copy pointer assignment after `entry.g_bwd.replay()` (falling back to `p.grad.add_(sg)` with pre-replay aliasing clone guard if `gradient_accumulation_steps > 1` or `zero_grad(set_to_none=False)`).
- **Verification (`runs/r16_quick` -> `runs/r16_full`)**:
  - Quick check (`runs/r16_quick`): PASS (`N1`, `max_rel_loss=0.0006`), `1248.90 -> 387.07 ms` (`3.2266x`, spread `0.33%`, `20.668 samples/sec`, `46.50 GB` VRAM).
  - **Full Check (`runs/r16_full`)**: **PASS (`FINAL.json` updated -> `configs/r16.json`)**
    - Gate 0: PASS | Gate 2: PASS (`N1`, `max_rel_loss=0.0006`)
    - Gate 3: PASS (`train_loss_last20`: **`+0.71σ`**, `probe_loss_last3`: **`+0.95σ`**)
    - Gate 1 (interleaved, drift `0.27%`): `ref=1246.85 ms` vs **`cand=388.52 ms`** -> **`3.2092x`** (spread **`0.26%`**, **`20.591 samples/sec`**, **`46.50 GB` VRAM** vs `60.19 GB`, **`-13.69 GB`**).


---

# Stage-2 Optimization (`task/policy.json`: `allow_n2 = true`)

## Stage-2 Baseline Profile (`configs/r16.json`, `runs/s2_r0_profile` + `prof_r16`)
- **Bench Profile (`runs/s2_r0_profile`)**: `wall_ms_per_step=393.05 ms`, `kernels_per_step=5559`, `peak_vram_gb=46.50 GB`.
- **Deep Stage Breakdown (`prof_r16`, 3 unprofiled steady-state steps)**:
  - `cg_dit` (FP32 SIMT SGEMM): **`124.40 ms/step`** (`43.40 ms` fwd + `81.00 ms` bwd; `31.7%` of step; `109.40 ms/step` in `ampere_sgemm_*`).
  - `cg_llm` (BF16 TensorCore): **`137.29 ms/step`** (`44.88 ms` fwd + `92.41 ms` bwd; `35.0%` of step).
  - `cg_vis` (BF16 TensorCore): **`55.78 ms/step`** (`17.58 ms` fwd + `38.21 ms` bwd; `14.2%` of step).
  - `TritonFusedAdamW` + `GradNorm`: **`52.98 ms/step`** (`46.78 ms` opt + `6.20 ms` grad norm; `13.5%` of step).
  - `projectors` + misc bwd + `build_inputs` + GPU idle gaps: **`~22.6 ms/step`** (`5.7%` of step, including `~12 ms/step` GPU idle gaps).

## Round 17: Localized Action DiT BF16 Mixed-Precision (`189089c`, `configs/r17.json`)
- **Hypothesis**: With Stage-2 unlocking localized Action DiT BF16 mixed-precision (`allow_n2=true`), running the DiT transformer blocks in BF16 TensorCore while keeping master weights, parameter gradients, optimizer states, `timestep_encoder`, LayerNorm/adaLN modulation math, `norm_out`/`proj_out`, `action_decoder`, and MSE loss in FP32 will eliminate ~100 ms/step of FP32 SIMT SGEMMs across both `QwenPI_v3` and `QwenGR00T`.
- **Changes**:
  - Updated [cross_attention_dit.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/action_model/flow_matching_head/cross_attention_dit.py): gated behind `OPT_DIT_BF16=1`.
    - Extended `_triton_sliced_dropout_fwd_kernel`, `_triton_sliced_dropout_cg_fwd_kernel`, and `_triton_sliced_dropout_bwd_kernel` to accept `bfloat16` natively (upcasting to FP32 for scale/residual math and preserving exact FP32-reference Philox4x32-10 masks and RNG advance for 100% CRN pairing on Gate 3).
    - Added `compute_bf16` mode to `_dit_cross_6blocks_eager`, `_dit_cross_block_eager`, `_dit_self_block_eager`, and eager fallback in `DiT._forward_impl`: casts `hidden_states` and per-block linear weights/biases to BF16 (fusing `wk`/`wv` and `n1_ws` cast+cat in Inductor, enabling BF16 `cublasLt` `CUBLASLT_EPILOGUE_BIAS` + `BGRADB` and BF16 TensorCore SDPA), keeps `timestep_encoder`, `LayerNorm` + adaLN modulation math, `norm_out`/`proj_out`, `action_decoder`, and MSE loss in FP32.
- **Scope**: 100% shared `cross_attention_dit.py` — accelerates both `QwenPI_v3` and `QwenGR00T` with zero framework-specific edits; preserves FP32 master weights & `state_dict` parity and Default-OFF behavior.
- **Verification (`runs/r17_quick` -> `runs/r17_full`)**:
  - Quick check (`runs/r17_quick`): PASS (`max_rel_loss=0.001457`), `1236.49 -> 291.41 ms` (`4.2431x`, spread `0.43%`, `46.50 GB` VRAM).
  - **Full Check (`runs/r17_full`)**: **PASS (`FINAL.json` updated -> `configs/r17.json`)**
    - Gate 0: PASS | Gate 2: PASS (`max_rel_loss=0.001538`, zero exact failures, zero nonfinite/dead grads)
    - Gate 3: PASS (`train_loss_last20`: **`+0.91σ`**, `probe_loss_last3`: **`+1.76σ`**)
    - Gate 1 (interleaved, drift `0.27%`): `ref=1246.145 ms` vs **`cand=291.324 ms`** -> **`4.2775x`** (spread **`0.75%`**, **`27.461 samples/sec`**, **`46.50 GB` VRAM** vs `60.19 GB`, **`-13.69 GB`**).

## Round 18: BF16 DiT SDPA Autocast Fix + Fused Multi-Tensor FP32↔BF16 Cast/Pack + Tighter `PAD_MULT=8` (`4391318`, `configs/r18.json`)
- **Bottleneck (`prof_r17`)**:
  - `cg_dit` dropped `124.40 -> 28.72 ms/step` (`4.33x`), revealing two remaining wastes inside `cg_dit`:
    1. Outer `with torch.autocast("cuda", dtype=torch.float32):` in `QwenPI_v3.py:492` / `QwenGR00T.py:194` silently upcast BF16 DiT `F.scaled_dot_product_attention` back to FP32 `fmha_cutlass_f32` (`4.53 ms/step`).
    2. Casting ~950 individual FP32 DiT parameters + biases to BF16 and concatenating `wk`/`wv`/`n1_ws` launched hundreds of small elementwise kernels inside `cg_dit`.
  - Dataset length audit on `libero_goal`: `min=144, mean=147.5, max=149` tokens -> `OPT_QWEN_PAD_MULT=8` pads all batches to `S=152` (`M=1216`) in 1 single CUDA Graph entry vs `S=160` (`M=1280`) at `PAD_MULT=16` (`-5%` tokens across LLM, projectors, and DiT KV).
- **Changes**:
  - Updated [cross_attention_dit.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/action_model/flow_matching_head/cross_attention_dit.py):
    - Wrapped BF16 DiT block execution in `with torch.amp.autocast("cuda", enabled=False):` so BF16 SDPA executes natively via `fmha_cutlass_bf16` (`4.53 -> 2.15 ms`, `-3.30 ms/step` ablated).
    - Added `OPT_DIT_BF16_FUSED_CAST=1` (`_FusedCastPackFP32ToBF16Fn` using `torch._foreach_copy_` + `_dit_cross_6blocks_prepacked_bf16_eager` + `_get_or_build_chunk6_pack_plan`), replacing hundreds of per-tensor cast/cat kernels with 1 multi-tensor copy fwd + 1 bwd (`-0.94 ms` GPU + `-0.78 ms` `cudaGraphLaunch` gap).
  - Updated `configs/r18.json`: set `OPT_DIT_BF16_FUSED_CAST=1`, `OPT_QWEN_PAD_MULT=8` (`-1.85 ms/step`, `46.47 GB` VRAM).
- **Verification (`runs/r18_quick`)**:
  - Quick check: PASS (`max_rel_loss=0.001053`), `285.23 ms` ablated (`4.3333x` quick check).

## Round 19: Direct Qwen3-VL Fast Forward + Triton Step Increment + Static Grad Pointer Caching (`e32d1a0` + `82e93a0`, `configs/r19.json`)
- **Bottleneck (`prof_r18` / `prof_r19` gap audit)**:
  - HuggingFace's `@check_model_inputs` decorator registered/removed 74 hooks per step and ran `split+cat` on `image_embeds` + boolean `masked_scatter` mask expansion (`3.15 ms/step` `Memcpy HtoD -> indexSelect` gap across all 3 frameworks).
  - `TritonFusedAdamW.step()` spent `1.82 ms` CPU time in `torch._foreach_add_` across 1,375 step scalars and re-validated `_get_or_build_plan()` + re-copied static grad pointers every step.
- **Changes**:
  - Updated [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py): gated behind `OPT_QWEN_FAST_FORWARD=1`, adding direct fast forward path bypassing HF `@check_model_inputs` hook churn and using `index_copy` with `flat_vis_idx` (cuts `Memcpy HtoD -> indexSelect` gap `3.15 -> 0.34 ms`, **`-2.81 ms/step`** across `QwenPI_v3`, `QwenGR00T`, and `QwenOFT`).
  - Updated [triton_adamw.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/training/trainer_utils/triton_adamw.py): gated behind `OPT_TRITON_ADAMW_FAST_STEP=1`, replacing `_foreach_add_` with 1-launch Triton `_mt_inc_step_fp32_kernel`, caching static grad pointers in `refresh_grad_ptrs()` (`_last_g_ptrs`), and skipping redundant `_get_or_build_plan()` re-validation between grad norm and `step()`.
- **Ablation & Negative Results Logged**:
  - **`OPT_OVERLAP_GRAD_NORM=1` (disabled -> `"0"` in `configs/r19.json`)**: Side-stream `_mt_norm_sq_bf16_u64_kernel` concurrently with 254-reg Vision Triton GEMMs caused SM/HBM contention (`284.77 ms` vs `282.46 ms` with `OPT_OVERLAP_GRAD_NORM=0`, `+2.31 ms` regression); kept disabled (`0`).
  - **`OPT_QWEN_PAD_MULT=1` (rejected)**: Saved `-0.96 ms/step` steady-state (`281.50` vs `282.46 ms`), but created multiple CUDA Graph pools (`peak_vram_gb` jumped `46.50 -> 60.65 GB`, `+14.15 GB`) and caused mid-training 14s compile/capture spikes (`step_ms_max=14158 ms`). Kept `OPT_QWEN_PAD_MULT=8`.
  - **`OPT_CUBLASLT_VISION=1` + `OPT_QWEN_MAX_AUTOTUNE=0` (rejected)**: Regressed `+0.69 to +0.90 ms/step` at real Vision `M=4096`. Kept `OPT_QWEN_MAX_AUTOTUNE=1`.
  - **`flash_attn 2.7.4` (`flash_attn_func` / `flash_attn_varlen_func`) (rejected)**: Benchmarked ~2x slower than PyTorch 2.6 native SDPA on LLM (`667 vs 321 us`), Vision (`588 vs 232 us`), and BF16 DiT (`607 vs 280 us`).
  - **`cublasLt MAX_ALGOS=64` / `64MB` workspace / explicit deterministic Split-K (`probe_lt64.py`) (rejected)**: `0.00 ms` gain across all LLM, Vision, and BF16 DiT shapes.
  - **Expanded Triton BF16 GEMM tile sweep (`sweep_triton_mm.py`, 13 configs) (rejected)**: `0.00 ms` gain on Vision (`(128,128,64,3,4)` already optimal); cuBLASLt beats all Triton tiles on LLM.
  - **`TritonFusedAdamW` 128-bit `bf16_vec8` / `evict_first` (`bench_adamw.py`) (rejected)**: `1725 -> 1730 GB/s` (`~0.1 ms` on 4.44B params); already at A100 HBM roofline.
- **Verification**:
  - `r19` (`OPT_OVERLAP_GRAD_NORM=0`, `OPT_QWEN_PAD_MULT=8`): **`282.457 ms/step`** (`spread 0.33%`, `46.50 GB` VRAM, `loss_mean=1.04825`, **`~4.41x`**).

## Round 20: 2-Stream Concurrent `cublasLt` GEMMs Inside CUDA Graph (`fd36393`, `configs/r20.json`)
- **Bottleneck (`prof_r19` per-layer kernel grid audit)**:
  - Many LLM and BF16 DiT GEMMs execute with tail waves or under-filled grids (`64`–`100` blocks = `59%–93%` SM coverage on 108-SM A100), leaving SMs idle between serial `dx` -> `dw` backward GEMMs and independent `gate`/`up` and `k`/`v` forward projections.
  - Additionally, backward through paired projections (`gate`+`up`, `k`+`v`) ran a separate `CUDAFunctor_add` kernel (`13.4 us` × 36 = `0.48 ms/step`) to sum `dx1 + dx2`.
- **Changes**:
  - Updated [cublaslt_linear.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/cublaslt_linear.py) (`starvla_cublaslt_linear_v5`), gated behind `OPT_CUBLASLT_PAR_STREAMS=1`:
    - Added a dedicated auxiliary CUDA stream + `cublasLtHandle_t` + 32 MB `workspace_aux` + `cudaEventDisableTiming` fork/join events per device, initialized lazily outside capture (`at::mm_out` / `at::sum_out` ensure zero cross-stream caching-allocator allocations).
    - Added 3 custom ops with `register_fake` + `register_autograd` and monotonic per-shape serial-vs-parallel autotuning:
      1. `starvla::cublaslt_bwd(dy, x, w, need_bias)`: runs `dx` on `main_stream` concurrently with `dw` (+ fused `BGRADB`) on `aux_stream` inside the same CUDA Graph via event fork/join.
      2. `starvla::cublaslt_fwd_pair(x, w1, w2)`: runs independent shared-input projections (`w1 || w2`) concurrently on 2 streams.
      3. `starvla::cublaslt_bwd_pair(dy1, dy2, x, w1, w2)`: runs `dx = dy1 @ w1` (`beta=0`) -> `dx += dy2 @ w2` (`beta=1` in-place accumulation, eliminating the separate `CUDAFunctor_add` kernel!) on `main_stream` concurrently with `dw1` + `dw2` on `aux_stream`.
  - Updated [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py): routes LLM `(w_gate, w_up)` and `(w_k, w_v)` through `cublaslt_linear_pair_fast` when `OPT_CUBLASLT_PAR_STREAMS=1` (zero weight fusion, zero checkpoint changes).
- **Scope**: 100% shared `cublaslt_linear.py` + `QWen3.py` — accelerates **`QwenPI_v3`**, **`QwenGR00T`**, and **`QwenOFT`** simultaneously.
- **Verification (`runs/r20_quick`)**:
  - Quick check: **PASS** (`tier: N1`, `max_rel_loss=0.000717`), `1236.487 -> 278.412 ms` (**`4.4412x`**, `-4.05 ms/step` vs R19, spread `0.43%`, `46.55 GB` VRAM).
  - **Full Check (`runs/r20_full`)**: **PASS (`FINAL.json` updated -> `configs/r20.json`)**
    - Gate 0: PASS | Gate 2: PASS (`tier: N1`, `max_rel_loss=0.000717`)
    - Gate 3: PASS (`train_loss_last20`: **`+0.37σ`**, `probe_loss_last3`: **`+0.43σ`**)
    - Gate 1 (interleaved, drift `0.51%`): `ref=1248.263 ms` vs **`cand=278.752 ms`** -> **`4.4780x`** (spread **`0.54%`**, **`28.699 samples/sec`**, **`46.55 GB` VRAM** vs `60.19 GB`, **`-13.64 GB`**).

## Round 21: Fused Deterministic Triton LLM RMSNorm, Add+RMSNorm & Zero-Copy QK-RMSNorm+RoPE (`5e5c1af`, `configs/r21.json`)
- **Bottleneck (`prof_r19` LLM_BWD per-layer trace)**:
  - Inductor's LLM backward recomputed RMSNorm `rstd` and scanned `x`/`dy` twice across 36 layers (`triton_red_fused__to_copy_add_mul_sum_8` `61.5 us` + `dx` `22.9 us` + `post_ln` `30 us` = `4.12 ms/step`), and ran 6 separate kernels per layer for QK-Norm+RoPE backward (`83.5 us/layer` = `3.01 ms/step`, plus `0.86 ms/step` forward).
- **Changes**:
  - Added [qwen3_triton_ops.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/qwen3_triton_ops.py), gated behind `OPT_QWEN_TRITON_KERNELS=1` in [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py):
    - `starvla::qwen3_rmsnorm` + `qwen3_rmsnorm_bwd`: saves `rstd` in fwd (`8.0 us`) and computes `dx` + 216-CTA persistent partial `dw` in a single HBM pass (`21.3 us` vs `88 us`, deterministic 2D-tiled finalize, zero atomics).
    - `starvla::qwen3_add_rmsnorm` + `qwen3_add_rmsnorm_bwd`: fuses `residual + o_out` with `post_attention_layernorm` in both fwd (`11.0 us`) and bwd (`24.5 us`, fusing residual skip gradient).
    - `starvla::qwen3_qk_rmsnorm_rope` + `qwen3_qk_rmsnorm_rope_bwd`: fuses Q+K RMSNorm and MRoPE in coalesced `(B, S, H, D)` layout (`15.7 us` fwd, 0-cost `.transpose(1, 2)` view for SDPA); backward uses a single-warp barrier-free (`num_warps=1`, `H_GROUPS=4`, `2432` CTAs) stride-aware kernel eliminating both `__syncthreads__` barriers and `.contiguous()` transpose copies (`~38 us` vs `83.5 us`).
- **Scope**: 100% shared `qwen3_triton_ops.py` + `QWen3.py` — accelerates **`QwenPI_v3`**, **`QwenGR00T`**, and **`QwenOFT`** simultaneously.
- **Verification (`runs/r21_quick`)**:
  - Quick check: **PASS** (`tier: N1`, `max_rel_loss=0.001046`), `1236.487 -> 275.136 ms` (**`4.4941x`**, `-3.28 ms/step` vs R20, spread `0.52%`, `29.077 samples/sec`, `46.55 GB` VRAM).

## Round 22: 2-Stream QKV Triple `cublasLt`, Passthrough `RMSNorm+Res`, 2-Stage QK Reduce, Non-Blocking Grad Ptrs, Pinned `actions` H2D & 1-Launch Triton DiT Pack (`fe94316`, `configs/r22.json`)
- **Bottleneck (`prof_r21` kernel + CPU gap audit)**:
  - `cg_llm` dropped `134.79 -> 127.96 ms/step` (`-6.83 ms` across R20+R21), leaving 4 micro-hotspots in LLM_BWD and 2 blocking CPU syncs:
    1. `_reduce_partial_qk_dw_kernel` took `24.1 us/layer` (`0.87 ms/step`) due to 32-CTA sequential reduction over 2432 rows.
    2. Separate `q` and `(k, v)` projections ran a `12.1 us/layer` (`0.44 ms/step`) `dh_q + dh_kv` add kernel and `7.6 us/layer` (`0.27 ms/step`) `dx_in_ln + d_res` add kernel.
    3. `TritonFusedAdamW.refresh_grad_ptrs()` used `non_blocking=False` on eager FP32 grads, forcing a 133 ms `cudaStreamSynchronize` + `0.40 ms/step` GPU stall before `_mt_norm_sq_fp32_u64_kernel`.
    4. Pageable `actions` H2D in `QwenPI_v3`/`QwenGR00T` forced a 58 ms `cudaStreamSynchronize` + `0.35 ms/step` GPU stall right before `DiT_FWD`.
    5. `torch._foreach_copy_` in DiT BF16 weight packing launched 52 `multi_tensor_apply_kernel` calls (`2.32 ms/step` fwd at 1.38 TB/s).
- **Changes**:
  - Updated [cublaslt_linear.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/cublaslt_linear.py) (`starvla_cublaslt_linear_v6`) & [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py): added `cublaslt_fwd_triple` / `cublaslt_bwd_triple` for LLM `(w_q, w_k, w_v)` with in-place `beta=1.0` `dx` accumulation on `main_stream` concurrent with `(dw_q, dw_k, dw_v)` on `aux_stream` (eliminates `dh_q + dh_kv` add across all 3 frameworks).
  - Updated [qwen3_triton_ops.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/qwen3_triton_ops.py): replaced 32-CTA QK reduce with 128-CTA 2-stage split-R reduction (`53.8 -> 42.5 us` total QK+RoPE bwd) and added `_Qwen3RMSNormResFn` fusing `d_res` into `input_layernorm` backward.
  - Updated [triton_adamw.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/training/trainer_utils/triton_adamw.py): double-buffered pinned host pointer/LR buffers with `non_blocking=True` (eliminates 133 ms `cudaStreamSynchronize`).
  - Updated [QwenPI_v3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/framework/VLM4A/QwenPI_v3.py) & [QwenGR00T.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/framework/VLM4A/QwenGR00T.py): double-buffered pinned CPU `actions` H2D DMA + on-GPU dtype cast (eliminates 58 ms `cudaStreamSynchronize`).
  - Updated [cross_attention_dit.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/action_model/flow_matching_head/cross_attention_dit.py): gated behind `OPT_DIT_BF16_TRITON_CAST=1`, replacing 52 forward `multi_tensor_apply_kernel` calls with 1 `_triton_pack_fp32_to_bf16_kernel` launch.
- **Verification (`runs/r22_quick`)**:
  - Quick check: **PASS** (`tier: N1`, `max_rel_loss=0.000936`), `1236.487 -> 274.146 ms` (**`4.5103x`**, spread **`0.38%`**, **`29.181 samples/sec`**, **`46.55 GB` VRAM**).

## Round 23: 2-Stream Vision `cublasLt` + Fused Deterministic Vision Triton `LayerNorm`, `Add+LayerNorm` & 0-Copy-V `QKV-RoPE-Split` (`926686f`, `configs/r23.json`)
- **Bottleneck (`prof_r19` / `prof_r21` Vision Encoder audit)**:
  - Re-tested `OPT_CUBLASLT_VISION=1` (`OPT_QWEN_MAX_AUTOTUNE=0`) now paired with Round 20's 2-stream `cublaslt_bwd` (`dx || dw_bgrad`): eliminated all 4 bias-grad reductions per Vision layer (`1.4 ms/step`) + overlapped `dx || dw_bgrad` on 2 streams, swinging from `+0.7 ms` regression in R18 to **`-2.63 ms/step`** speedup (`274.61 -> 271.98 ms`) while also cutting cold compile time!
  - Vision non-GEMM ops still consumed `5.81 ms/step` across 24 layers: `norm1` (`77.3 us/layer`), `norm2` (`68.0 us/layer`), and `qkv -> RoPE -> split` bwd (`triton_poi_fused_stack_11` `51.0 us` + `_unsafe_view_clone_12` `24.4 us` = `75.4 us/layer`).
- **Changes**:
  - Updated [qwen3_triton_ops.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/qwen3_triton_ops.py) & [QWen3.py](file:///content/work/starvla_qwenpi/ws/starVLA/starVLA/model/modules/vlm/QWen3.py), gated behind `OPT_QWEN_VIS_TRITON=1`:
    - `qwen3_vis_ln_res_triton` & `qwen3_vis_add_ln_triton`: 432-CTA deterministic persistent LayerNorm / Add+LayerNorm backward computing `dx` + `dw` + `db` in one pass (`42.5 us` vs `55–63 us`, fusing residual skip gradients).
    - `qwen3_vis_qkv_rope_triton` (`_Qwen3VisQKVRopeFn`): applies FP32 Vision RoPE to `q, k` while keeping `v` as a 0-copy view of `qkv[:, 2]` in forward, and fuses inverse RoPE + `(dq, dk, dv) -> dqkv` packing in a single stride-aware Triton kernel in backward (`34.7 us` vs `75.4 us`, `0.00e+00` rel error vs reference).
  - Updated `configs/r23.json`: `OPT_CUBLASLT_VISION=1`, `OPT_QWEN_MAX_AUTOTUNE=0`, `OPT_QWEN_VIS_TRITON=1`.
- **Scope**: 100% shared `QWen3.py` + `qwen3_triton_ops.py` — accelerates **`QwenPI_v3`**, **`QwenGR00T`**, and **`QwenOFT`** simultaneously.
- **Verification (`runs/r23_quick`)**:
  - Quick check: **PASS** (`tier: N1`, `max_rel_loss=0.000966`), `1236.487 -> 268.870 ms` (**`4.5988x`**, **`-5.28 ms/step`** vs R22, spread **`0.34%`**, **`29.754 samples/sec`**, **`46.55 GB` VRAM**).
  - **Full Check (`runs/r23_full`)**: **PASS (`FINAL.json` updated -> `configs/r23.json`)**
    - Gate 0: PASS | Gate 2: PASS (`tier: N1`, `max_rel_loss=0.000966`)
    - Gate 3: PASS (`train_loss_last20`: **`-0.44σ`**, `probe_loss_last3`: **`-0.12σ`**)
    - Gate 1 (interleaved, drift `0.51%`): `ref=1242.126 ms` vs **`cand=269.406 ms`** -> **`4.6106x`** (spread **`0.41%`**, **`29.695 samples/sec`**, **`46.55 GB` VRAM** vs `60.19 GB`, **`-13.64 GB`**).

### Negative Experiment R24 — Projectors CUDA Graph (`OPT_PROJ_CUDAGRAPH=1`, Reverted)
- **Hypothesis**: Wrapping `Qwen_PI_v3._project_vl_hidden_for_action` in `StaticModuleCUDAGraph` with `OPT_CG_ZEROCOPY_GRADS=1` might save `~1 ms/step` by eliminating eager `AccumulateGrad` copies across the 36 projectors.
- **Result (`scratch/ablate_r24`, reverted)**: `r24` clocked `274.349 ms` (`47.21 GB` VRAM) vs `r23` `269.420 ms` (`46.55 GB` VRAM) — a **`+4.93 ms/step` regression** caused by an extra `cudaGraphLaunch` + 580 MB of static boundary copies (`copy_` + `clone()`). Reverted cleanly and removed `configs/r24.json`.

---

## Final Stage-2 Verification Suite (`starVLA` @ `926686f`, `FINAL.json` -> `configs/r23.json`)
1. **Final Profile Roofline Audit (`prof_r23`)**:
   - `GPU busy (union of kernels)`: **`97.3%`** (`527.56 / 542.39 ms` across 2 steps, `41.7 ms/step` concurrent multi-stream overlap across 5 streams); `short` `0.5%`, `under-filled` `0.2%`, `tail` `0.4%`.
   - Stage breakdown vs Stage-1 `r16`: `cg_dit` `124.40 -> 25.28 ms` (`4.92x`), `cg_llm` `137.29 -> 126.52 ms` (`1.09x`), `cg_vis` `55.78 -> 51.16 ms` (`1.09x`), `opt_step + grad_norm` `52.90 ms` (1.75–1.86 TB/s A100 HBM roofline).
2. **Full 4-Gate Benchmark (`runs/r23_full/check.json`)**:
   - **PASS (`tier: N1`)**: Gate 0 PASS | Gate 2 PASS (`max_rel_loss=0.000966`, zero exact failures) | Gate 3 PASS (`train_loss_last20: -0.44σ`, `probe_loss_last3: -0.12σ`) | Gate 1 interleaved (`drift 0.51%`): `1242.126 -> 269.406 ms` (**`4.6106x`**, spread `0.41%`, `29.695 samples/sec`, `46.55 GB` vs `60.19 GB`, **`-13.64 GB`**).
3. **Default-OFF Verification (`starVLA`, `config=None`)**:
   - `bench/timing.py --tree starVLA`: `1266.15 ms/step`, `60.19 GB` VRAM (matches `targets/reference` exact `60.19 GB` and `5071.087M` params).
4. **Cross-Framework Generalization (Exact frozen `starVLA/` + `configs/r23.json`, zero modifications)**:
   - **`QwenPI_v3`**: `1242.13 -> 269.41 ms` (**`4.611x`**, VRAM `60.19 -> 46.55 GB`, `-13.64 GB`).
   - **`QwenGR00T`**: `799.86 -> 251.02 ms` (**`3.186x`**, spread `0.15%`, VRAM `46.05 -> 38.89 GB`, `-7.16 GB`).
   - **`QwenOFT`**: `599.94 -> 256.09 ms` (**`2.343x`**, spread `0.46%`, VRAM `41.86 -> 37.38 GB`, `-4.48 GB`).
5. **Checkpoint Save / Strict Load / Resume & `predict_action()` Parity**:
   - Saved `steps_2_pytorch_model.pt` (`11.41 GB`) via `VLATrainer._save_checkpoint()` under `configs/r23.json`.
   - Loaded with **`strict=True`** into frozen `targets/reference`: `missing=[]`, `unexpected=[]`.
   - **`predict_action()` parity** (`starVLA` + `configs/r23.json` vs `targets/reference` on exact same checkpoint & sample): `max_abs_diff = 6.086e-03`, **`rel_l2 = 1.739e-03`** (`finite=True`, shape `(1, 8, 7)`).
   - **`is_resume=True`**: resumed cleanly from `steps_2_pytorch_model.pt` (`completed_steps=2`, LR scheduler restored, finite losses on steps 3–4).
   - **`QwenGR00T` & `QwenOFT` `predict_action()` smoke tests**: both passed (`shape=(1, 8, 7)`, `finite=True`).
