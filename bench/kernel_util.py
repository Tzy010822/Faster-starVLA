"""GPU kernel utilization & phase profiler for StarVLA."""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT))
from bench.starvla_adapter import CFG, ENTRY, apply_switch_config, build_train_yaml, _seed_all


class _DoneProfile(BaseException):
    pass


def run_profile(tree: Path, config_path: str | None, out_dir: Path, warmup: int = 4, active: int = 3):
    tree = Path(tree).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    apply_switch_config(config_path)

    tree_str = str(tree)
    sys.path = [p for p in sys.path if p != tree_str]
    sys.path.insert(0, tree_str)
    for mod in list(sys.modules):
        if mod == "starVLA" or mod.startswith("starVLA.") or mod == "deployment" or mod.startswith("deployment."):
            del sys.modules[mod]

    os.chdir(tree_str)
    with tempfile.TemporaryDirectory(prefix="starvla_prof_") as tmp:
        yaml_path = build_train_yaml(Path(tmp), seed=42, max_steps=warmup + active + 4)
        orig_argv = list(sys.argv)
        sys.argv = [ENTRY, "--config_yaml", str(yaml_path)]
        spec = importlib.util.spec_from_file_location("starvla_train_prof", str(tree / ENTRY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        orig_train = mod.VLATrainer.train
        prof_holder = {}

        def _prof_train(trainer_self, *args, **kwargs):
            orig_sched = trainer_self.lr_scheduler.step
            idx = [0]
            prof_ctx = [None]

            def _w_sched(*a, **kw):
                r = orig_sched(*a, **kw)
                idx[0] += 1
                if idx[0] == warmup:
                    torch.cuda.synchronize()
                    p = profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        record_shapes=False,
                        with_stack=False,
                    )
                    p.__enter__()
                    prof_ctx[0] = p
                elif idx[0] == warmup + active:
                    torch.cuda.synchronize()
                    if prof_ctx[0] is not None:
                        prof_ctx[0].__exit__(None, None, None)
                        prof_holder["prof"] = prof_ctx[0]
                    raise _DoneProfile()
                return r

            trainer_self.lr_scheduler.step = _w_sched
            try:
                orig_train(trainer_self, *args, **kwargs)
            except _DoneProfile:
                pass

        mod.VLATrainer.train = _prof_train
        try:
            _seed_all(42)
            cfg = mod.OmegaConf.load(str(yaml_path))
            mod.main(cfg)
        finally:
            mod.VLATrainer.train = orig_train
            sys.argv = orig_argv

    prof = prof_holder.get("prof")
    if prof is None:
        raise RuntimeError("Profiler did not capture active steps")

    events = prof.events()
    cuda_ev = [e for e in events if e.device_type == torch.profiler.DeviceType.CUDA and e.device_time_total > 0]
    total_cuda_us = sum(e.device_time_total for e in cuda_ev)
    short_cuda_us = sum(e.device_time_total for e in cuda_ev if e.device_time_total < 20.0)
    short_cnt = sum(1 for e in cuda_ev if e.device_time_total < 20.0)
    n_kernels = len(cuda_ev)

    # Wall time span of profiled window
    cpu_ev = [e for e in events if e.time_range and e.time_range.end > e.time_range.start]
    if cpu_ev:
        t_min = min(e.time_range.start for e in cpu_ev)
        t_max = max(e.time_range.end for e in cpu_ev)
        wall_us = max(1.0, float(t_max - t_min))
    else:
        wall_us = max(1.0, total_cuda_us)

    gpu_busy_pct = min(100.0, total_cuda_us / wall_us * 100.0)
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25)
    cpu_table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)

    summary = {
        "active_steps": active,
        "wall_ms_per_step": round(wall_us / 1000.0 / active, 2),
        "cuda_ms_per_step": round(total_cuda_us / 1000.0 / active, 2),
        "gpu_busy_pct": round(gpu_busy_pct, 2),
        "kernels_per_step": round(n_kernels / active, 1),
        "short_kernel_pct_count": round(short_cnt / max(1, n_kernels) * 100.0, 2),
        "short_kernel_pct_time": round(short_cuda_us / max(1.0, total_cuda_us) * 100.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (out_dir / "kernel_util.json").write_text(json.dumps(summary, indent=2))
    txt = (
        f"=== Kernel Utilization Summary ({active} active steps) ===\n"
        + json.dumps(summary, indent=2)
        + "\n\n=== Top 25 CUDA Ops (self_cuda_time_total) ===\n"
        + table
        + "\n\n=== Top 15 CPU Ops (self_cpu_time_total) ===\n"
        + cpu_table
        + "\n"
    )
    (out_dir / "kernel_util.txt").write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--active", type=int, default=3)
    args = ap.parse_args()
    run_profile(Path(args.tree), args.config, Path(args.out), args.warmup, args.active)


if __name__ == "__main__":
    main()
