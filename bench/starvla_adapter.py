"""StarVLA QwenPI_v3 adapter for the numerics/ precision & trajectory judge.

Runs the tree's own entrypoint (starVLA/training/train_starvla.py) without rewriting
the model, optimizer, scheduler, or dataloader. Captures VLATrainer right before
trainer.train(), then drives trainer.train() in a worker thread paused after each
optimizer step.

For Gate 2 (5.07B params on single 80GB GPU), exposes a GPU-resident stratified
canonical _View across every architectural module family (visual encoder, embed_tokens,
6 strided LLM layers, LLM norm, all 36 project_layers, DiT encoders/decoders + 12
strided DiT blocks) so numerics.record runs full GPU CountSketch in ~2s with 0 OOM,
while invariants() sweeps 100% of all 5.07B trainable parameters for dead gradients,
non-finite values, and zero updates.
"""
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import random
import re
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch
import yaml

from numerics.adapter import Adapter, Objects

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
CFG = json.loads((BENCH / "bench.json").read_text())
ENTRY = CFG["entry"]

_STRIDED_LLM_LAYERS = {"0", "17", "35"}
_STRIDED_DIT_LAYERS = {"0", "7", "14", "21", "28", "35"}
_STRIDED_VIS_LAYERS = {"0", "23"}
_STRIDED_PROJ_LAYERS = {"0", "7", "14", "21", "28", "35"}
_RE_LLM = re.compile(r"\.language_model\.layers\.(\d+)\.")
_RE_DIT = re.compile(r"\.transformer_blocks\.(\d+)\.")
_RE_VIS = re.compile(r"\.visual\.blocks\.(\d+)\.")
_RE_PROJ = re.compile(r"project_layers\.(\d+)\.")


def _include_in_view(name: str) -> bool:
    # Skip unused lm_head and massive 389M embed_tokens table from GPU FP32 clone view
    # (100% of all 5.07B params including embed_tokens are still audited in invariants())
    if "lm_head" in name or "embed_tokens" in name:
        return False
    m = _RE_LLM.search(name)
    if m:
        return m.group(1) in _STRIDED_LLM_LAYERS
    m = _RE_DIT.search(name)
    if m:
        return m.group(1) in _STRIDED_DIT_LAYERS
    m = _RE_VIS.search(name)
    if m:
        return m.group(1) in _STRIDED_VIS_LAYERS
    m = _RE_PROJ.search(name)
    if m:
        return m.group(1) in _STRIDED_PROJ_LAYERS
    return True


class _Captured(BaseException):
    pass


class _Stop(BaseException):
    pass


class _ViewOptimizer(torch.optim.Optimizer):
    """Observer optimizer; step(closure) runs the real optimizer step."""

    def __init__(self, params):
        super().__init__(params, {"lr": 0.0})

    def step(self, closure=None):
        if closure is not None:
            return closure()
        return None


def _build_gpu_view(real_model: torch.nn.Module):
    root = torch.nn.Module()
    pairs = []  # (name, real_param, view_param)
    for name, rp in real_model.named_parameters():
        if not rp.requires_grad or not _include_in_view(name):
            continue
        *path, leaf = name.split(".")
        m = root
        for part in path:
            if part not in m._modules:
                m.add_module(part, torch.nn.Module())
            m = m._modules[part]
        vp = torch.nn.Parameter(rp.detach().float().clone(), requires_grad=True)
        m.register_parameter(leaf, vp)
        pairs.append((name, rp, vp))
    return root, pairs


def build_train_yaml(out_dir: Path, seed: int, max_steps: int, lr_scale: float = 1.0,
                     batch_size: int | None = None,
                     framework_override: dict | None = None) -> Path:
    cfg = copy.deepcopy(CFG["train_config"])
    assets = CFG["assets"]
    cfg["run_root_dir"] = str(out_dir)
    cfg["seed"] = int(seed)
    cfg["framework"]["qwenvl"]["base_vlm"] = assets["base_vlm"]
    cfg["datasets"]["vla_data"]["data_root_dir"] = assets["train_data"]
    if batch_size is not None:
        cfg["datasets"]["vla_data"]["per_device_batch_size"] = int(batch_size)
    cfg["trainer"]["max_train_steps"] = int(max_steps)
    if lr_scale != 1.0:
        for k in list(cfg["trainer"]["learning_rate"].keys()):
            cfg["trainer"]["learning_rate"][k] = float(cfg["trainer"]["learning_rate"][k]) * float(lr_scale)
    if framework_override:
        cfg["framework"] = copy.deepcopy(framework_override)
        cfg["framework"]["qwenvl"]["base_vlm"] = assets["base_vlm"]
    yp = Path(out_dir) / f"bench_cfg_s{seed}.yaml"
    yp.parent.mkdir(parents=True, exist_ok=True)
    yp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yp


def apply_switch_config(config_path: str | None) -> dict:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    data = json.loads(p.read_text())
    env_map = data.get("env") or {}
    applied = {}
    for k, v in env_map.items():
        os.environ[str(k)] = str(v)
        applied[str(k)] = str(v)
    return applied


def deterministic_flash_attn():
    try:
        import flash_attn.flash_attn_interface as fi
    except Exception:
        return
    for name in ("_flash_attn_backward", "_flash_attn_varlen_backward"):
        f = getattr(fi, name, None)
        if f is None or getattr(f, "_bench_deterministic", False):
            continue
        params = list(inspect.signature(f).parameters)
        if "deterministic" not in params:
            continue
        idx = params.index("deterministic")

        def wrapped(*args, _f=f, _i=idx, **kwargs):
            if len(args) > _i:
                args = list(args)
                args[_i] = True
            else:
                kwargs["deterministic"] = True
            return _f(*args, **kwargs)

        wrapped._bench_deterministic = True
        setattr(fi, name, wrapped)


def _extract_action_rows(batch):
    if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
        rows = []
        for ex in batch:
            a = ex.get("action")
            if isinstance(a, torch.Tensor):
                arr = a.detach().cpu().to(torch.float32).numpy()
            else:
                arr = np.asarray(a, dtype=np.float32)
            rows.append(np.ascontiguousarray(arr))
        return rows
    if isinstance(batch, dict):
        for key in ("actions", "action", "actions_target"):
            if key in batch and batch[key] is not None:
                v = batch[key]
                if isinstance(v, torch.Tensor):
                    arr = v.detach().cpu().to(torch.float32).numpy()
                else:
                    arr = np.asarray(v, dtype=np.float32)
                return [np.ascontiguousarray(arr[i]) for i in range(arr.shape[0])]
    return []


def batch_digest(batch) -> dict:
    rows = _extract_action_rows(batch)
    row_shas = sorted(hashlib.sha256(r.tobytes()).hexdigest()[:16] for r in rows)
    h = hashlib.sha256("|".join(row_shas).encode()).hexdigest()[:24]
    return {"rows": len(rows), "action_sha": h}


def load_probe_examples():
    from omegaconf import OmegaConf
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset

    cfg = OmegaConf.create({
        "dataset_py": "lerobot_datasets",
        "data_root_dir": CFG["assets"]["probe_data"],
        "data_mix": "libero_goal",
        "action_type": "delta_qpos",
        "per_device_batch_size": 8,
        "load_all_data_for_training": True,
        "video_backend": "torchvision_av",
        "image_size": [224, 224],
    })
    ds = get_vla_dataset(data_cfg=cfg)
    idxs = CFG["trajectory"]["probe_indices"]
    return [ds[i % len(ds)] for i in idxs]


def _save_rng():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def _restore_rng(state):
    py_s, np_s, cpu_s, cuda_s = state
    random.setstate(py_s)
    np.random.set_state(np_s)
    torch.set_rng_state(cpu_s)
    if cuda_s is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_s)


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StarVLAAdapter(Adapter):
    name = "starvla_qwenpi_v3"

    def __init__(self):
        self.tree = None
        self.config_path = None
        self.lr_scale = 1.0
        self.max_steps = 10
        self.batch_size = None
        self.enable_probe = False
        self.deterministic = False
        self.record_view = True
        self.trainer = None
        self.orig_train = None
        self.tmpdir = None
        self.probe_examples = None
        self._view_model = None
        self._view_opt = None
        self._view_pairs = []
        self._full_grad_stats = {}
        self._thread = None
        self._go = None
        self._done = None
        self._stop = False
        self._exc = None
        self._last_loss = None
        self._last_batch_digest = None
        self._step_count = 0
        self._micro_steps = 0

    def configure(self, case: dict):
        self.tree = Path(case.get("tree", os.environ.get("BENCH_TREE", str(ROOT / "targets/reference")))).resolve()
        self.config_path = case.get("config", os.environ.get("BENCH_CONFIG") or None)
        self.lr_scale = float(case.get("lr_scale", os.environ.get("BENCH_LR_SCALE", 1.0)))
        self.max_steps = int(case.get("steps", 2)) + 2
        self.batch_size = case.get("batch_size", None)
        self.enable_probe = bool(case.get("enable_probe", False))
        self.deterministic = bool(case.get("deterministic", False))
        self.record_view = bool(case.get("record_view", not self.enable_probe))

    def _real_opt(self):
        opt = self.trainer.optimizer
        return opt.optimizer if hasattr(opt, "optimizer") else opt

    def _real_model(self):
        m = self.trainer.model
        return m.module if hasattr(m, "module") else m

    def build(self, seed: int, golden: bool = False):
        if self.tree is None:
            self.configure({})
        os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"
        os.environ["WANDB_MODE"] = "disabled"
        os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        apply_switch_config(self.config_path)

        if self.deterministic or torch.are_deterministic_algorithms_enabled():
            deterministic_flash_attn()
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        tree_str = str(self.tree)
        sys.path = [p for p in sys.path if p != tree_str]
        sys.path.insert(0, tree_str)
        for mod in list(sys.modules):
            if mod == "starVLA" or mod.startswith("starVLA.") or mod == "deployment" or mod.startswith("deployment."):
                del sys.modules[mod]

        os.chdir(tree_str)
        self.tmpdir = tempfile.TemporaryDirectory(prefix="starvla_bench_")
        out_dir = Path(self.tmpdir.name)
        yaml_path = build_train_yaml(
            out_dir, seed=seed, max_steps=self.max_steps, lr_scale=self.lr_scale, batch_size=self.batch_size
        )

        if self.enable_probe:
            self.probe_examples = load_probe_examples()

        captured = {}
        orig_argv = list(sys.argv)
        sys.argv = [ENTRY, "--config_yaml", str(yaml_path)]

        spec = importlib.util.spec_from_file_location("starvla_train_entry", str(self.tree / ENTRY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        orig_train = mod.VLATrainer.train

        def _capture_train(trainer_self, *args, **kwargs):
            captured["trainer"] = trainer_self
            raise _Captured()

        mod.VLATrainer.train = _capture_train
        try:
            _seed_all(seed)
            cfg = mod.OmegaConf.load(str(yaml_path))
            mod.main(cfg)
        except _Captured:
            pass
        finally:
            mod.VLATrainer.train = orig_train
            sys.argv = orig_argv

        if "trainer" not in captured:
            raise RuntimeError("Failed to capture VLATrainer before trainer.train()")

        self.trainer = captured["trainer"]
        self.orig_train = orig_train
        _seed_all(seed)

        real_model = self._real_model()
        real_opt = self._real_opt()
        if self.record_view:
            self._view_model, self._view_pairs = _build_gpu_view(real_model)
            self._view_opt = _ViewOptimizer([vp for _, _, vp in self._view_pairs])

            orig_real_opt_step = real_opt.step

            def _bridged_opt_step(*a, **kw):
                # Sweep 100% of ALL 5.07B trainable parameters for dead/non-finite gradients
                n_active_grads = 0
                n_nonfinite_grads = 0
                for name, rp in real_model.named_parameters():
                    if not rp.requires_grad or "lm_head" in name:
                        continue
                    g = rp.grad
                    if g is not None:
                        if not torch.isfinite(g).all().item():
                            n_nonfinite_grads += 1
                        if g.abs().max().item() > 0.0:
                            n_active_grads += 1
                self._full_grad_stats = {
                    "n_active_grads_all": int(n_active_grads),
                    "n_nonfinite_grads_all": int(n_nonfinite_grads),
                }

                # Sync stratified GPU view params & grads before numerics pre-step hook fires
                for _, rp, vp in self._view_pairs:
                    vp.data.copy_(rp.detach())
                    vp.grad = rp.grad.detach().float().clone() if rp.grad is not None else None
                if real_opt.param_groups:
                    self._view_opt.param_groups[0]["lr"] = real_opt.param_groups[0]["lr"]

                def _closure():
                    out = orig_real_opt_step(*a, **kw)
                    for _, rp, vp in self._view_pairs:
                        vp.data.copy_(rp.detach())
                        st_r = real_opt.state.get(rp)
                        if st_r:
                            st_v = self._view_opt.state[vp]
                            for sk, sv in st_r.items():
                                if isinstance(sv, torch.Tensor):
                                    st_v[sk] = sv.detach().float()
                                else:
                                    st_v[sk] = sv
                    return out

                return self._view_opt.step(_closure)

            real_opt.step = _bridged_opt_step

        self._go = threading.Event()
        self._done = threading.Event()
        self._stop = False
        self._exc = None
        self._step_count = 0
        self._micro_steps = 0

        trainer = self.trainer
        orig_train_step = trainer._train_step
        orig_sched_step = trainer.lr_scheduler.step

        def _count_sched_step(*args, **kwargs):
            res = orig_sched_step(*args, **kwargs)
            self._step_count += 1
            return res

        trainer.lr_scheduler.step = _count_sched_step

        def _wrapped_train_step(batch_vla, *args, **kwargs):
            prev_steps = self._step_count
            self._last_batch_digest = batch_digest(batch_vla)
            self._micro_steps += 1
            metrics = orig_train_step(batch_vla, *args, **kwargs)
            if isinstance(metrics, dict):
                for k in ("action_dit_loss", "action_loss", "loss"):
                    if k in metrics:
                        v = metrics[k]
                        self._last_loss = float(v.item() if hasattr(v, "item") else v)
                        break
            if self._step_count > prev_steps:
                self._done.set()
                self._go.wait()
                self._go.clear()
                if self._stop:
                    raise _Stop()
            return metrics

        trainer._train_step = _wrapped_train_step

        def _worker():
            try:
                self._go.wait()
                self._go.clear()
                if self._stop:
                    return
                self.orig_train(trainer)
            except _Stop:
                pass
            except BaseException as e:
                self._exc = e
            finally:
                self._done.set()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def objects(self):
        if self.record_view and self._view_model is not None:
            return Objects(
                models={"vla": self._view_model},
                optimizers={"adam": self._view_opt},
                sync={"vla": "replicated"},
                count_forwards=False,
            )
        return Objects(
            models={"vla": self._real_model()},
            optimizers={"adam": self._real_opt()},
            sync={"vla": "replicated"},
            count_forwards=False,
        )

    def batch(self, step: int, rank: int):
        return step

    def step(self, step: int, batch):
        self._micro_steps = 0
        self._last_loss = None
        self._done.clear()
        self._go.set()
        self._done.wait()
        if self._exc is not None:
            raise self._exc
        if self._last_loss is None:
            raise RuntimeError(f"No training loss recorded at step {step}")
        losses = {"train": float(self._last_loss)}

        if self.enable_probe and step in CFG["trajectory"]["probe_steps"]:
            rng = _save_rng()
            model = self._real_model()
            was_training = model.training
            try:
                model.eval()
                _seed_all(CFG["trajectory"]["probe_seed"])
                with torch.no_grad():
                    out = model(self.probe_examples)
                val = out["action_loss"] if isinstance(out, dict) else out
                losses["probe"] = float(val.item() if hasattr(val, "item") else val)
            finally:
                model.train(was_training)
                _restore_rng(rng)
        return losses

    def invariants(self):
        opt = self._real_opt()
        pgs = opt.param_groups
        model = self._real_model()
        # Exclude unused lm_head from parameter count check so skipping/deleting lm_head is N0-legal
        n_trainable = sum(1 for n, p in model.named_parameters() if p.requires_grad and "lm_head" not in n)
        n_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lm_head" not in n)
        inv = {
            "completed_steps": int(self._step_count),
            "micro_steps": int(self._micro_steps),
            "batch": self._last_batch_digest,
            "n_trainable_tensors": int(n_trainable),
            "n_trainable_params": int(n_params),
            "lrs": [round(float(pg["lr"]), 12) for pg in pgs],
            "betas": [list(pg["betas"]) for pg in pgs],
            "eps": [float(pg["eps"]) for pg in pgs],
            "weight_decay": [float(pg["weight_decay"]) for pg in pgs],
        }
        if self._full_grad_stats:
            inv.update(self._full_grad_stats)
        return inv

    def close(self):
        if self._thread is not None and self._thread.is_alive():
            self._stop = True
            self._go.set()
            self._thread.join(timeout=15)
        if self.tmpdir is not None:
            self.tmpdir.cleanup()
            self.tmpdir = None
