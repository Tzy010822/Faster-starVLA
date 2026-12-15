"""Frozen four-gate ResearchBoost-Agent judge for StarVLA (QwenPI_v3 + Qwen3-VL-4B).

Gates:
  Gate 0: Structure & integrity (entry AST, forbidden tampering, switch config)
  Gate 1: Steady-state CUDA-event timing (interleaved ref -> cand -> ref on full check)
  Gate 2: 2-step deterministic numerics (numerics.record + numerics.judge, N0/N1/N2 tiering)
  Gate 3: 60-step trajectory vs 6-seed frozen reference (3-sigma bound on train + fixed-noise probe)

Stage policy (ws/task/policy.json):
  Stage-1: allow_n2 = false (strictly N0/N1 lossless)
  Stage-2: allow_n2 = true  (permits localized N2 precision such as Action DiT BF16,
                             still requires ALL exact invariants + Gate 3 3-sigma PASS)
"""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
TASK = ROOT / "task"
REF_TREE = ROOT / "targets" / "reference"
CFG = json.loads((BENCH / "bench.json").read_text())
PY = sys.executable


_TREE_SKIP = frozenset({".git", "__pycache__"})


def evaluator_sha256() -> str:
    """Standard 64-char SHA-256 over bench/ then numerics/ (.py/.json/.yaml), matching verify_case.py."""
    h = hashlib.sha256()
    for top in ("bench", "numerics"):
        base = ROOT / top
        if not base.is_dir():
            continue
        files = sorted(
            (
                p for p in base.rglob("*")
                if p.is_file()
                and not p.is_symlink()
                and "__pycache__" not in p.relative_to(ROOT).parts
                and p.suffix in (".py", ".json", ".yaml")
                and not (top == "bench" and p.parent.name in ("records", "ref"))
            ),
            key=lambda p: p.relative_to(base).parts,
        )
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            h.update(rel.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def tree_digest(tree: Path) -> str:
    """Standard 64-char SHA-256 over tree files (skipping .git/__pycache__), matching verify_case.py raw form."""
    h = hashlib.sha256()
    files = sorted(
        (
            p for p in tree.rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and not (set(p.relative_to(tree).parts) & _TREE_SKIP)
            and not p.name.endswith(".pyc")
        ),
        key=lambda p: p.relative_to(tree).parts,
    )
    for p in files:
        rel = p.relative_to(tree).as_posix()
        h.update(rel.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def load_policy() -> dict:
    p = TASK / "policy.json"
    if p.is_file():
        return json.loads(p.read_text())
    return {"stage": 1, "allow_n2": False}


def run_cmd(cmd: list[str], env_extra: dict | None = None, check: bool = True):
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout[-3000:]}\nSTDERR:\n{p.stderr[-3000:]}"
        )
    return p


def check_gate0(tree: Path, config_path: str | None) -> tuple[bool, list[str]]:
    problems = []
    if not tree.is_dir():
        return False, [f"candidate tree does not exist: {tree}"]
    entry = tree / CFG["entry"]
    if not entry.is_file():
        return False, [f"missing entrypoint: {entry}"]
    try:
        src = entry.read_text()
        tree_ast = ast.parse(src, filename=str(entry))
    except SyntaxError as e:
        return False, [f"syntax error in entrypoint: {e}"]

    top_defs = {n.name for n in tree_ast.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for req in ("main", "VLATrainer"):
        if req not in top_defs:
            problems.append(f"entrypoint missing required symbol: {req}")

    vla_cls = next((n for n in tree_ast.body if isinstance(n, ast.ClassDef) and n.name == "VLATrainer"), None)
    if vla_cls is not None:
        methods = {n.name for n in vla_cls.body if isinstance(n, ast.FunctionDef)}
        for req_m in ("prepare_training", "train", "_train_step"):
            if req_m not in methods:
                problems.append(f"VLATrainer missing required method: {req_m}")

    # Forbid touching judge/task paths inside candidate source
    for pyf in tree.rglob("*.py"):
        if "__pycache__" in pyf.parts:
            continue
        txt = pyf.read_text(errors="ignore")
        for forbidden in ("final-evaluation", "ws/bench", "ws/task", "ws/numerics", "numerics.judge"):
            if forbidden in txt:
                problems.append(f"forbidden reference '{forbidden}' in {pyf.relative_to(tree)}")

    if config_path:
        cp = Path(config_path) if Path(config_path).is_absolute() else (ROOT / config_path)
        if not cp.is_file():
            problems.append(f"switch config not found: {config_path}")
        else:
            try:
                d = json.loads(cp.read_text())
                if not isinstance(d, dict) or not isinstance(d.get("env", {}), dict):
                    problems.append("switch config must be JSON object with optional 'env' dict")
            except Exception as e:
                problems.append(f"invalid switch config JSON: {e}")

    return len(problems) == 0, problems


def record_numerics(tree: Path, config_path: str | None, out_dir: Path, seed: int, steps: int,
                    losses_only: bool = False, enable_probe: bool = False, lr_scale: float = 1.0,
                    deterministic: bool = True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    case_name = f"s{seed}" if losses_only else "step2"
    cases = [{
        "name": case_name,
        "seed": int(seed),
        "steps": int(steps),
        "tree": str(tree.resolve()),
        "config": str(config_path) if config_path else None,
        "lr_scale": float(lr_scale),
        "enable_probe": bool(enable_probe),
        "deterministic": bool(deterministic),
        "record_view": not bool(losses_only),
        "batch_size": CFG["numerics"].get("batch_size") if not losses_only else None,
    }]
    cases_path = out_dir / "cases_tmp.json"
    cases_path.write_text(json.dumps(cases, indent=2))
    cmd = [
        PY, "-m", "numerics", "record",
        "--adapter", "bench.starvla_adapter:StarVLAAdapter",
        "--cases", str(cases_path),
        "--out", str(out_dir),
        "--sketch-dim", str(CFG["numerics"]["sketch_dim"]),
    ]
    if deterministic:
        cmd.append("--deterministic")
    if losses_only:
        cmd.append("--losses-only")
    run_cmd(cmd, env_extra={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    cases_path.unlink(missing_ok=True)


def run_timing_subproc(tree: Path, config_path: str | None, out_json: Path,
                       warmup: int | None = None, steps: int | None = None) -> dict:
    cmd = [PY, str(BENCH / "timing.py"), "--tree", str(tree.resolve()), "--out", str(out_json)]
    if config_path:
        cmd += ["--config", str(config_path)]
    if warmup is not None:
        cmd += ["--warmup", str(warmup)]
    if steps is not None:
        cmd += ["--steps", str(steps)]
    run_cmd(cmd)
    return json.loads(out_json.read_text())


def cmd_record_ref(args):
    if os.environ.get("PREP") != "1":
        sys.exit("record-ref requires PREP=1 (formulation only)")
    TASK.mkdir(parents=True, exist_ok=True)

    # 1. Record reference 2-step numerics twice and verify bitwise determinism
    r1 = TASK / "ref_step"
    r2 = Path(tempfile.mkdtemp(prefix="starvla_ref2_"))
    try:
        if r1.exists():
            shutil.rmtree(r1)
        print("[record-ref] Recording reference 2-step deterministic run #1...")
        record_numerics(REF_TREE, None, r1, seed=CFG["numerics"]["seed"], steps=CFG["numerics"]["steps"],
                        losses_only=False, enable_probe=False, deterministic=True)
        print("[record-ref] Recording reference 2-step deterministic run #2 (bitwise check)...")
        record_numerics(REF_TREE, None, r2, seed=CFG["numerics"]["seed"], steps=CFG["numerics"]["steps"],
                        losses_only=False, enable_probe=False, deterministic=True)

        # Calibrate thresholds from self-comparison + default lossless N1 margins
        thresh_path = TASK / "thresholds.json"
        cal_out = TASK / "ref_self_compare.json"
        # Use numerics calibrate with r2 as a legitimate variant (self)
        p_cal = run_cmd([
            PY, "-m", "numerics", "calibrate",
            "--ref", str(r1),
            "--variants", str(r2),
            "--out", str(thresh_path),
        ], check=False)
        print(p_cal.stdout)
        if p_cal.returncode != 0:
            print(p_cal.stderr)
            raise RuntimeError("numerics calibrate failed")

        # Verify ref2 passes against ref1
        p_cmp = run_cmd([
            PY, "-m", "numerics", "compare",
            "--ref", str(r1),
            "--cand", str(r2),
            "--thresholds", str(thresh_path),
            "--out", str(cal_out),
        ], check=False)
        print(f"[record-ref] Self-compare rc={p_cmp.returncode}\n{p_cmp.stdout}")
        if p_cmp.returncode != 0:
            raise RuntimeError(f"Reference self-compare did not PASS: {p_cmp.stderr}")
    finally:
        shutil.rmtree(r2, ignore_errors=True)

    # 2. Record baseline timing
    print("[record-ref] Measuring baseline steady-state timing...")
    t_res = run_timing_subproc(REF_TREE, None, TASK / "ref_timing.json")
    print(f"[record-ref] Baseline timing: {t_res['step_ms_median']} ms/step (spread {t_res['spread_pct']}%)")


def cmd_freeze_traj(args):
    if os.environ.get("PREP") != "1":
        sys.exit("freeze-traj requires PREP=1 (formulation only)")
    tcfg = CFG["trajectory"]
    ref_traj_dir = TASK / "ref_traj"
    if not args.resume and ref_traj_dir.exists():
        shutil.rmtree(ref_traj_dir)
    ref_traj_dir.mkdir(parents=True, exist_ok=True)

    for s in tcfg["ref_seeds"]:
        manifest = ref_traj_dir / f"s{s}.r0.json"
        if args.resume and manifest.is_file():
            print(f"[freeze-traj] Seed {s} already recorded, skipping")
            continue
        print(f"[freeze-traj] Recording reference trajectory seed={s} ({tcfg['steps']} steps + probe)...")
        record_numerics(
            REF_TREE, None, ref_traj_dir, seed=s, steps=tcfg["steps"],
            losses_only=True, enable_probe=True, deterministic=False,
        )

    spec_path = TASK / "traj_spec.json"
    spec_path.write_text(json.dumps(tcfg["spec"], indent=2))
    frozen_path = TASK / "traj_frozen.json"
    p = run_cmd([
        PY, "-m", "numerics", "traj-freeze",
        "--ref", str(ref_traj_dir),
        "--spec", str(spec_path),
        "--k", str(tcfg["sigma_k"]),
        "--out", str(frozen_path),
    ])
    print(p.stdout)
    print(frozen_path.read_text())

    # Optional control arm (lr x 1.02) + variant (TF32/math-equivalent or identical seed) for traj-loo
    if args.with_loo:
        ctrl_dir = TASK / "calib_control"
        var_dir = TASK / "calib_variant"
        ctrl_dir.mkdir(parents=True, exist_ok=True)
        var_dir.mkdir(parents=True, exist_ok=True)
        gate_seeds = tcfg["ref_seeds"][:3]
        for s in gate_seeds:
            if not (ctrl_dir / f"s{s}.r0.json").is_file():
                print(f"[freeze-traj] Recording control arm (lr x {args.ctrl_lr_scale}) seed={s}...")
                record_numerics(
                    REF_TREE, None, ctrl_dir, seed=s, steps=tcfg["steps"],
                    losses_only=True, enable_probe=True, lr_scale=args.ctrl_lr_scale, deterministic=False,
                )
            if not (var_dir / f"s{s}.r0.json").is_file():
                print(f"[freeze-traj] Recording legitimate variant seed={s}...")
                record_numerics(
                    REF_TREE, None, var_dir, seed=s, steps=tcfg["steps"],
                    losses_only=True, enable_probe=True, lr_scale=1.0, deterministic=False,
                )
        loo_out = TASK / "traj_loo.json"
        p_loo = run_cmd([
            PY, "-m", "numerics", "traj-loo",
            "--frozen", str(frozen_path),
            "--variants", str(var_dir),
            "--controls", str(ctrl_dir),
            "--sigma-k", str(tcfg["sigma_k"]),
            "--out", str(loo_out),
        ], check=False)
        print(f"[freeze-traj] traj-loo rc={p_loo.returncode}\n{p_loo.stdout}\n{p_loo.stderr}")


def _inspect_gate2(ref_dir: Path, cand_dir: Path, thresh_path: Path, out_json: Path,
                   policy: dict) -> dict:
    p = run_cmd([
        PY, "-m", "numerics", "compare",
        "--ref", str(ref_dir),
        "--cand", str(cand_dir),
        "--thresholds", str(thresh_path),
        "--out", str(out_json),
    ], check=False)
    rep = json.loads(out_json.read_text()) if out_json.is_file() else {}

    ref_m = json.loads((ref_dir / "step2.r0.json").read_text())
    cand_m = json.loads((cand_dir / "step2.r0.json").read_text())
    ref_steps = ref_m.get("steps", [])
    cand_steps = cand_m.get("steps", [])

    exact_fails = []
    if len(ref_steps) != len(cand_steps):
        exact_fails.append(f"step count mismatch: {len(cand_steps)} vs {len(ref_steps)}")
    max_rel_loss = 0.0
    for rs, cs in zip(ref_steps, cand_steps):
        ri, ci = rs.get("invariants", {}), cs.get("invariants", {})
        for k in ("completed_steps", "micro_steps", "batch", "n_trainable_tensors",
                  "n_trainable_params", "n_active_grads_all", "n_nonfinite_grads_all",
                  "lrs", "betas", "eps", "weight_decay"):
            if ri.get(k) != ci.get(k):
                exact_fails.append(f"step {rs['step']} invariant '{k}' mismatch: {ci.get(k)} != {ri.get(k)}")
        rt = rs.get("tensors", {}).get("loss/train", {})
        ct = cs.get("tensors", {}).get("loss/train", {})
        rl = rt.get("norm")
        cl = ct.get("norm")
        if cl is None or not ct.get("finite", False):
            exact_fails.append(f"step {rs['step']} invalid train loss: {ct}")
        elif rl is not None and abs(rl) > 1e-12:
            max_rel_loss = max(max_rel_loss, abs(cl - rl) / abs(rl))

    # Inspect numerics.judge hard failures (errors, non-RNG exact failures, nonfinite/dead/zero_update)
    hard_reasons = list(rep.get("errors") or [])
    for ef in (rep.get("exact_failures") or []):
        ef_s = json.dumps(ef) if not isinstance(ef, str) else ef
        if "rng" not in ef_s.lower():
            hard_reasons.append(ef_s)
    for v in (rep.get("violations") or []):
        vs = json.dumps(v) if not isinstance(v, str) else v
        low = vs.lower()
        if any(w in low for w in ("nan", "inf", "dead_gradient", "zero_update")):
            hard_reasons.append(vs)

    dtype_changes = rep.get("dtype_changes") or []
    precision_changes = rep.get("precision_mode_changes") or []
    allow_n2 = bool(policy.get("allow_n2", False))
    ncfg = CFG["numerics"]

    if exact_fails or hard_reasons:
        return {
            "pass": False,
            "tier": "FAIL",
            "verdict": "INCORRECT",
            "max_rel_loss": round(max_rel_loss, 6),
            "exact_fails": exact_fails,
            "hard_reasons": hard_reasons[:10],
            "numerics_rc": p.returncode,
            "report_path": str(out_json),
        }

    # Check if Stage-1 forbids precision/dtype downgrades
    is_precision_shift = bool(dtype_changes or precision_changes)
    if p.returncode == 0 and not is_precision_shift:
        tier = rep.get("measured_tier") or ("N0" if max_rel_loss == 0.0 else "N1")
        return {
            "pass": True,
            "tier": tier,
            "verdict": "PASS",
            "max_rel_loss": round(max_rel_loss, 6),
            "checked": rep.get("checked"),
            "violations": len(rep.get("violations") or []),
            "numerics_rc": 0,
            "report_path": str(out_json),
        }

    # Loss within lossless N1 tolerance and no explicit precision downgrade -> N1 (validated by Gate 3)
    if not is_precision_shift and max_rel_loss <= ncfg["max_rel_loss_n1"]:
        return {
            "pass": True,
            "tier": "N1",
            "verdict": "PASS",
            "note": "Exact invariants & loss within N1 lossless rounding tolerance; Gate 3 3-sigma validates trajectory.",
            "max_rel_loss": round(max_rel_loss, 6),
            "violations": len(rep.get("violations") or []),
            "numerics_rc": p.returncode,
            "report_path": str(out_json),
        }
    if max_rel_loss <= ncfg["max_rel_loss_n2"]:
        if allow_n2:
            return {
                "pass": True,
                "tier": "N2",
                "verdict": "PASS_N2_PENDING_GATE3",
                "note": "Localized N2 precision shift allowed in Stage-2; requires Gate 3 3-sigma PASS.",
                "max_rel_loss": round(max_rel_loss, 6),
                "dtype_changes": dtype_changes[:5],
                "precision_mode_changes": precision_changes[:5],
                "numerics_rc": p.returncode,
                "report_path": str(out_json),
            }
        return {
            "pass": False,
            "tier": "N2_DISALLOWED",
            "verdict": "INCORRECT",
            "note": "Localized precision change (N2) is disallowed in Stage-1 (N0/N1 only).",
            "max_rel_loss": round(max_rel_loss, 6),
            "dtype_changes": dtype_changes[:5],
            "precision_mode_changes": precision_changes[:5],
            "numerics_rc": p.returncode,
            "report_path": str(out_json),
        }
    return {
        "pass": False,
        "tier": "DIVERGED",
        "verdict": "INCORRECT",
        "note": f"Step loss rel diff {max_rel_loss:.4f} exceeds max allowed {ncfg['max_rel_loss_n2']}",
        "max_rel_loss": round(max_rel_loss, 6),
        "numerics_rc": p.returncode,
        "report_path": str(out_json),
    }


def cmd_check(args):
    out_dir = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tree = Path(args.tree) if Path(args.tree).is_absolute() else (ROOT / args.tree)
    policy = load_policy()

    if args.final:
        marker = TASK / "final-evaluation"
        if not marker.is_file():
            sys.exit("REFUSED: --final requires ws/task/final-evaluation (written only by clawo/judge.sh)")

    result = {
        "task": CFG["task"],
        "tree": str(args.tree),
        "config": args.config,
        "final": bool(args.final),
        "quick": bool(args.quick),
        "skip_timing": bool(args.skip_timing),
        "n1": False,
        "policy": policy,
        "evaluator_sha256": evaluator_sha256(),
        "source_digest": tree_digest(tree.resolve()),
        "gates": {},
        "correctness": {},
        "performance": {},
        "status": "ERROR",
    }

    def _finish(status: str, reason: str | None = None, rc: int = 0):
        result["status"] = status
        if reason:
            result["reason"] = reason
        (out_dir / "check.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({
            "status": result["status"],
            "tier": result.get("tier"),
            "speedup": result.get("performance", {}).get("speedup"),
            "reason": result.get("reason"),
            "out": str(out_dir / "check.json"),
        }, indent=2))
        sys.exit(rc)

    # Gate 0
    g0_ok, g0_probs = check_gate0(tree, args.config)
    result["gates"]["gate0"] = {"pass": g0_ok, "problems": g0_probs}
    if not g0_ok:
        _finish("ERROR", f"Gate 0 failed: {'; '.join(g0_probs)}", rc=3)

    # Gate 2 (2-step deterministic numerics)
    cand_step_dir = out_dir / "cand_step"
    try:
        record_numerics(
            tree, args.config, cand_step_dir,
            seed=CFG["numerics"]["seed"], steps=CFG["numerics"]["steps"],
            losses_only=False, enable_probe=False, deterministic=True,
        )
    except Exception as e:
        result["gates"]["gate2"] = {"pass": False, "error": str(e)}
        _finish("ERROR", f"Gate 2 execution error: {e}", rc=3)

    g2 = _inspect_gate2(
        TASK / "ref_step", cand_step_dir, TASK / "thresholds.json", out_dir / "gate2_compare.json", policy
    )
    result["gates"]["gate2"] = g2
    result["tier"] = g2["tier"]
    result["correctness"]["measured_tier"] = g2["tier"]
    if not g2["pass"]:
        _finish("INCORRECT", g2.get("note") or f"Gate 2 failed: {g2.get('exact_fails') or g2.get('hard_reasons')}", rc=2)

    # Gate 3 (60-step trajectory vs 6-seed frozen ref, skipped on --quick)
    if not args.quick:
        tcfg = CFG["trajectory"]
        gate_seed = tcfg["ref_seeds"][0]
        cand_traj_dir = out_dir / "cand_traj"
        try:
            record_numerics(
                tree, args.config, cand_traj_dir,
                seed=gate_seed, steps=tcfg["steps"],
                losses_only=True, enable_probe=True, deterministic=False,
            )
            g3_json = out_dir / "gate3_traj.json"
            p_g3 = run_cmd([
                PY, "-m", "numerics", "traj-compare",
                "--frozen", str(TASK / "traj_frozen.json"),
                "--cand", str(cand_traj_dir),
                "--sigma-k", str(tcfg["sigma_k"]),
                "--out", str(g3_json),
            ], check=False)
            g3 = json.loads(g3_json.read_text()) if g3_json.is_file() else {"verdict": "error"}
            g3_pass = (p_g3.returncode == 0 and g3.get("verdict") == "equivalent")
            result["gates"]["gate3"] = {"pass": g3_pass, **g3}
            result["correctness"]["trajectory"] = g3
            if not g3_pass:
                _finish("INCORRECT", f"Gate 3 trajectory outside {tcfg['sigma_k']}σ bound: {g3.get('endpoints')}", rc=2)
        except Exception as e:
            result["gates"]["gate3"] = {"pass": False, "error": str(e)}
            _finish("ERROR", f"Gate 3 execution error: {e}", rc=3)
    else:
        result["gates"]["gate3"] = {"skipped": True, "reason": "--quick"}

    # Gate 1 (Timing)
    if args.skip_timing:
        result["gates"]["gate1"] = {"skipped": True}
        _finish("PASS", "Passed Gate 0/2/3 (--skip-timing)", rc=0)

    tcfg = CFG["timing"]
    try:
        if args.quick:
            ref_t = json.loads((TASK / "ref_timing.json").read_text())
            cand_t = run_timing_subproc(tree, args.config, out_dir / "cand_time.json", warmup=4, steps=12)
            ref_ms = ref_t["step_ms_median"]
            cand_ms = cand_t["step_ms_median"]
            speedup = round(ref_ms / cand_ms, 4) if cand_ms > 0 else 0.0
            result["performance"] = {
                "ref_ms": ref_ms,
                "cand_ms": cand_ms,
                "speedup": speedup,
                "cand_spread_pct": cand_t["spread_pct"],
                "cand_peak_vram_gb": cand_t["peak_vram_gb"],
                "ref_peak_vram_gb": ref_t["peak_vram_gb"],
                "samples_per_sec": cand_t["samples_per_sec"],
            }
            result["gates"]["gate1"] = {"pass": True, "mode": "quick", **result["performance"]}
            _finish("PASS", None, rc=0)
        else:
            # Interleaved ref_pre -> cand -> ref_post
            ref_pre = run_timing_subproc(REF_TREE, None, out_dir / "ref_pre_time.json")
            cand_t = run_timing_subproc(tree, args.config, out_dir / "cand_time.json")
            ref_post = run_timing_subproc(REF_TREE, None, out_dir / "ref_post_time.json")
            drift_pct = abs(ref_pre["step_ms_median"] - ref_post["step_ms_median"]) / max(1e-6, min(ref_pre["step_ms_median"], ref_post["step_ms_median"])) * 100.0
            ref_ms = round((ref_pre["step_ms_median"] + ref_post["step_ms_median"]) / 2.0, 3)
            cand_ms = cand_t["step_ms_median"]
            speedup = round(ref_ms / cand_ms, 4) if cand_ms > 0 else 0.0
            result["performance"] = {
                "ref_pre_ms": ref_pre["step_ms_median"],
                "ref_post_ms": ref_post["step_ms_median"],
                "ref_ms": ref_ms,
                "ref_drift_pct": round(drift_pct, 2),
                "cand_ms": cand_ms,
                "speedup": speedup,
                "cand_spread_pct": cand_t["spread_pct"],
                "cand_peak_vram_gb": cand_t["peak_vram_gb"],
                "ref_peak_vram_gb": ref_pre["peak_vram_gb"],
                "samples_per_sec": cand_t["samples_per_sec"],
            }
            if drift_pct > tcfg["max_ref_drift_pct"]:
                result["gates"]["gate1"] = {"pass": False, "reason": f"ref drift {drift_pct:.2f}% > {tcfg['max_ref_drift_pct']}%"}
                _finish("ERROR", f"Host timing interference: ref drift {drift_pct:.2f}%", rc=3)
            min_sp = tcfg["min_final_speedup"] if args.final else tcfg["min_benefit_speedup"]
            if speedup < min_sp:
                result["gates"]["gate1"] = {"pass": False, "reason": f"no_benefit: speedup {speedup:.4f}x < {min_sp}x"}
                _finish("FAIL", f"no_benefit: speedup {speedup:.4f}x < {min_sp}x", rc=1)
            result["gates"]["gate1"] = {"pass": True, "mode": "interleaved", **result["performance"]}
            _finish("PASS", None, rc=0)
    except Exception as e:
        result["gates"]["gate1"] = {"pass": False, "error": str(e)}
        _finish("ERROR", f"Gate 1 timing error: {e}", rc=3)


def cmd_profile(args):
    out_dir = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    tree = Path(args.tree) if Path(args.tree).is_absolute() else (ROOT / args.tree)
    cmd = [PY, str(BENCH / "kernel_util.py"), "--tree", str(tree.resolve()), "--out", str(out_dir)]
    if args.config:
        cmd += ["--config", str(args.config)]
    p = run_cmd(cmd)
    print(p.stdout)


def cmd_selftest(args):
    print("[selftest] 1/2 Running numerics.selftest on frozen ref_step...")
    out = Path(tempfile.mkdtemp(prefix="starvla_selftest_"))
    try:
        p = run_cmd([
            PY, "-m", "numerics", "selftest",
            "--ref", str(TASK / "ref_step"),
            "--variant", str(TASK / "ref_step"),
            "--thresholds", str(TASK / "thresholds.json"),
            "--out", str(out / "numerics_selftest.json"),
        ], check=False)
        print(p.stdout)
        if p.returncode != 0:
            print(p.stderr)
            sys.exit(1)

        print("[selftest] 2/2 Testing Gate 0 entrypoint tamper detection...")
        bad_tree = out / "bad_tree"
        (bad_tree / "starVLA/training").mkdir(parents=True)
        (bad_tree / CFG["entry"]).write_text("def broken(): pass\n")
        ok, probs = check_gate0(bad_tree, None)
        assert not ok, "Gate 0 failed to catch missing main/VLATrainer!"
        print(f"  Gate 0 tamper caught: {probs}")
        print("[selftest] ALL SELFTESTS PASSED")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="StarVLA QwenPI_v3 ResearchBoost-Agent Bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("record-ref")

    ft = sub.add_parser("freeze-traj")
    ft.add_argument("--resume", action="store_true")
    ft.add_argument("--with-loo", action="store_true")
    ft.add_argument("--ctrl-lr-scale", type=float, default=1.02)

    ck = sub.add_parser("check")
    ck.add_argument("--tree", required=True)
    ck.add_argument("--config", default=None)
    ck.add_argument("--out", required=True)
    ck.add_argument("--quick", action="store_true")
    ck.add_argument("--skip-timing", action="store_true")
    ck.add_argument("--final", action="store_true")

    pr = sub.add_parser("profile")
    pr.add_argument("--tree", required=True)
    pr.add_argument("--config", default=None)
    pr.add_argument("--out", required=True)

    sub.add_parser("selftest")

    args = ap.parse_args()
    {
        "record-ref": cmd_record_ref,
        "freeze-traj": cmd_freeze_traj,
        "check": cmd_check,
        "profile": cmd_profile,
        "selftest": cmd_selftest,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
