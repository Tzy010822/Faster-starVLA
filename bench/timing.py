"""CUDA-event steady-state step timer for StarVLA training trees.

Executes the tree's real starVLA/training/train_starvla.py entrypoint, wraps
VLATrainer.train() only to time each step around _train_step + dataloader iteration
and stop cleanly after warmup + timed_steps (avoiding 10GB final checkpoint writes).
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT))
from bench.starvla_adapter import CFG, ENTRY, apply_switch_config, build_train_yaml, _seed_all


class _DoneTiming(BaseException):
    pass


def measure(tree: Path, config_path: str | None = None, warmup: int | None = None,
            steps: int | None = None, seed: int | None = None,
            framework_override: dict | None = None) -> dict:
    tree = Path(tree).resolve()
    tcfg = CFG["timing"]
    warmup = int(warmup if warmup is not None else tcfg["warmup_steps"])
    steps = int(steps if steps is not None else tcfg["timed_steps"])
    seed = int(seed if seed is not None else tcfg["seed"])
    total = warmup + steps

    os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    applied_env = apply_switch_config(config_path)

    tree_str = str(tree)
    sys.path = [p for p in sys.path if p != tree_str]
    sys.path.insert(0, tree_str)
    for mod in list(sys.modules):
        if mod == "starVLA" or mod.startswith("starVLA.") or mod == "deployment" or mod.startswith("deployment."):
            del sys.modules[mod]

    os.chdir(tree_str)
    with tempfile.TemporaryDirectory(prefix="starvla_time_") as tmp:
        yaml_path = build_train_yaml(
            Path(tmp), seed=seed, max_steps=total + 5, framework_override=framework_override
        )
        orig_argv = list(sys.argv)
        sys.argv = [ENTRY, "--config_yaml", str(yaml_path)]

        spec = importlib.util.spec_from_file_location("starvla_train_timing", str(tree / ENTRY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        orig_train = mod.VLATrainer.train
        step_ms = []
        losses = []

        def _timed_train(trainer_self, *args, **kwargs):
            # Wrap lr_scheduler.step to mark exact end of each optimizer step
            orig_sched = trainer_self.lr_scheduler.step
            orig_tstep = trainer_self._train_step
            ev_prev = [None]
            idx = [0]
            last_loss = [None]

            step_ticks = [0]

            def _w_sched(*a, **kw):
                r = orig_sched(*a, **kw)
                step_ticks[0] += 1
                return r

            def _w_tstep(batch_vla, *a, **kw):
                prev_t = step_ticks[0]
                m = orig_tstep(batch_vla, *a, **kw)
                if isinstance(m, dict):
                    for k in ("action_dit_loss", "action_loss", "loss"):
                        if k in m:
                            v = m[k]
                            last_loss[0] = float(v.item() if hasattr(v, "item") else v)
                            break
                if step_ticks[0] > prev_t:
                    ev_now = torch.cuda.Event(enable_timing=True)
                    ev_now.record()
                    torch.cuda.synchronize()
                    if ev_prev[0] is not None:
                        dt = ev_prev[0].elapsed_time(ev_now)
                        if idx[0] >= warmup:
                            step_ms.append(float(dt))
                            if last_loss[0] is not None:
                                losses.append(float(last_loss[0]))
                    ev_prev[0] = ev_now
                    idx[0] += 1
                    if idx[0] == warmup:
                        torch.cuda.reset_peak_memory_stats()
                    if idx[0] >= total:
                        raise _DoneTiming()
                return m

            trainer_self._train_step = _w_tstep
            trainer_self.lr_scheduler.step = _w_sched
            # Run one initial sync event before the loop starts
            torch.cuda.synchronize()
            ev_prev[0] = torch.cuda.Event(enable_timing=True)
            ev_prev[0].record()
            try:
                orig_train(trainer_self, *args, **kwargs)
            except _DoneTiming:
                pass

        mod.VLATrainer.train = _timed_train
        t0 = time.perf_counter()
        try:
            _seed_all(seed)
            cfg = mod.OmegaConf.load(str(yaml_path))
            mod.main(cfg)
        finally:
            mod.VLATrainer.train = orig_train
            sys.argv = orig_argv
        wall_s = time.perf_counter() - t0

    if len(step_ms) < max(1, steps - 1):
        raise RuntimeError(f"Expected {steps} timed steps, got {len(step_ms)}")

    s_sorted = sorted(step_ms)
    med = statistics.median(s_sorted)
    mean = statistics.fmean(s_sorted)
    q1 = s_sorted[len(s_sorted) // 4]
    q3 = s_sorted[(3 * len(s_sorted)) // 4]
    iqr = q3 - q1
    spread_pct = (iqr / med * 100.0) if med > 0 else 0.0
    bs = int(CFG["train_config"]["datasets"]["vla_data"]["per_device_batch_size"])
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

    return {
        "tree": str(tree),
        "config": config_path,
        "env": applied_env,
        "warmup_steps": warmup,
        "timed_steps": len(step_ms),
        "step_ms_median": round(med, 3),
        "step_ms_mean": round(mean, 3),
        "step_ms_iqr": round(iqr, 3),
        "step_ms_min": round(s_sorted[0], 3),
        "step_ms_max": round(s_sorted[-1], 3),
        "spread_pct": round(spread_pct, 2),
        "samples_per_sec": round(bs * 1000.0 / med, 3) if med > 0 else 0.0,
        "peak_vram_gb": round(peak_gb, 2),
        "loss_mean": round(statistics.fmean(losses), 5) if losses else None,
        "wall_sec": round(wall_s, 2),
        "step_ms_all": [round(x, 2) for x in step_ms],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--framework-json", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fw = json.loads(Path(args.framework_json).read_text()) if args.framework_json else None
    res = measure(Path(args.tree), args.config, args.warmup, args.steps, args.seed, fw)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"[timing] tree={Path(args.tree).name} med={res['step_ms_median']}ms "
          f"(spread={res['spread_pct']}%) vram={res['peak_vram_gb']}GB sps={res['samples_per_sec']}")


if __name__ == "__main__":
    main()
