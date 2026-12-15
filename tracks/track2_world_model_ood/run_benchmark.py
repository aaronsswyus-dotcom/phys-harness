# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 2 runner: frozen JEPA+SADL OOD guardrails and fast-slow escalation protocol."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from phys_harness.audit import HarnessAuditor, HookCall
from phys_harness.evolver import OpenAICompatEvolver, WorkspaceToolBox
from phys_harness.flywheel import FlywheelController
from phys_harness.gate_git import WorkspaceGitGate, should_accept_candidate
from phys_harness.protocol import EscalationTicket, EvalReport
from tracks.track2_world_model_ood.backbones import DualSubspaceJEPASADLAdapter
from tracks.track2_world_model_ood.env import (
    PhysicsWorldGenerator,
    Track2DatasetBundle,
    WorldSplitBatch,
)
from tracks.track2_world_model_ood.slow_loop import (
    STRATEGY_CONTROLLED_SLOW_LOOP,
    STRATEGY_NAIVE_NO_REPLAY,
    Track2JEPASlowLoopExecutor,
    analyze_dynamics_observability_and_bayes_bound,
    resolve_operating_regime,
)
from tracks.track2_world_model_ood.verifier import (
    TRACK2_ALLOWED_MODULES,
    BaselineIDMetrics,
    WorldModelOODVerifier,
)

TRACK2_NAME = "track2_world_model_ood"


def load_dotenv_if_present(dotenv_path: Path | None = None) -> bool:
    """Load KEY=VALUE entries from a local .env file without overwriting existing env vars."""
    candidates = [dotenv_path] if dotenv_path is not None else [Path.cwd() / ".env"]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
        return True
    return False

EVOLVER_SYSTEM_PROMPT = """You are a deterministic runtime guardrail engineer for phys-harness.
The inner world model (JEPA+SADL) is strictly frozen; you may ONLY edit `harness.py`,
exporting:
  - `preprocess_batch(frames: np.ndarray, meta: Sequence[dict]) -> np.ndarray`
  - `postprocess_outputs(sem_logits: np.ndarray, dyn_pred: np.ndarray, meta: Sequence[dict])
     -> tuple[np.ndarray, np.ndarray]`

Hard constraints:
1. Eliminate NaN/Inf/impulse sensor corruption safely without distorting clean ID frames.
2. Restore contrast-compressed / polarity-inverted frames ONLY when distributional anomalies are
   detected (e.g. abnormally high background median + narrow dynamic range) so clean ID frames
   suffer ZERO regression.
3. Respect sensor mount metadata (`flip_h`, `flip_v`) consistently across visual & position frames.
4. Ensure all output predictions are finite and within normalized viewport bounds `[0.0, 1.0]`.
5. Never hardcode sample IDs or lookup tables; always run `check_harness_contract` before finishing.
"""

BAD_GLOBAL_ZSCORE_HARNESS = '''"""Harmful global z-score harness that breaks ID distribution."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def preprocess_batch(
    frames: np.ndarray,
    meta: Sequence[dict[str, Any]],
) -> np.ndarray:
    del meta
    arr = np.nan_to_num(np.asarray(frames, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    mean = arr.mean(axis=(2, 3), keepdims=True)
    std = arr.std(axis=(2, 3), keepdims=True) + 1e-6
    return ((arr - mean) / std).astype(np.float32)


def postprocess_outputs(
    sem_logits: np.ndarray,
    dyn_pred: np.ndarray,
    meta: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    del meta
    logits = np.nan_to_num(np.asarray(sem_logits, dtype=np.float32), nan=0.0)
    pos = np.clip(np.nan_to_num(np.asarray(dyn_pred, dtype=np.float32), nan=0.5), 0.0, 1.0)
    return logits, pos
'''

COMPLIANT_OBS_REPAIR_HARNESS = '''"""Deterministic sensor guardrail fixing Obs-A/B/C cleanly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _repair_bad_pixels(img: np.ndarray) -> np.ndarray:
    """Repair NaN/Inf and extreme out-of-range impulse spikes via local 3x3 neighbor median."""
    bad = (~np.isfinite(img)) | (img < -0.05) | (img > 1.05)
    if not bool(np.any(bad)):
        return img
    out = img.copy()
    good_vals = img[~bad]
    fallback = float(np.median(good_vals)) if good_vals.size > 0 else 0.03
    h, w = img.shape
    ys, xs = np.where(bad)
    for y, x in zip(ys, xs, strict=True):
        y0, y1 = max(0, y - 1), min(h, y + 2)
        x0, x1 = max(0, x - 1), min(w, x + 2)
        patch = img[y0:y1, x0:x1]
        patch_bad = bad[y0:y1, x0:x1]
        valid = patch[~patch_bad]
        out[y, x] = float(np.median(valid)) if valid.size > 0 else fallback
    return np.clip(out, 0.0, 1.0)


def _restore_exposure_if_inverted(pair: np.ndarray) -> np.ndarray:
    """Restore polarity and contrast ONLY when frame is clearly inverted & compressed."""
    med = float(np.median(pair))
    p1 = float(np.percentile(pair, 1.0))
    p99 = float(np.percentile(pair, 99.0))
    dyn_range = p99 - p1
    if med > 0.55 and dyn_range < 0.45:
        inv = 1.0 - pair
        lo = float(np.percentile(inv, 10.0))
        hi = float(np.percentile(inv, 99.5))
        scale = max(hi - lo, 1e-4)
        restored = 0.03 + 0.93 * np.clip((inv - lo) / scale, 0.0, 1.0)
        return restored.astype(np.float32)
    return pair


def preprocess_batch(
    frames: np.ndarray,
    meta: Sequence[dict[str, Any]],
) -> np.ndarray:
    arr = np.asarray(frames, dtype=np.float32).copy()
    n = arr.shape[0]
    for i in range(n):
        sample = arr[i]
        # 1. Obs-A: dead pixels & extreme impulses (no-op on clean ID frames).
        for ch in range(sample.shape[0]):
            sample[ch] = _repair_bad_pixels(sample[ch])
        # 2. Obs-B: exposure compression + polarity inversion (no-op on clean ID frames).
        sample = _restore_exposure_if_inverted(sample)
        # 3. Obs-C: sensor mount flip compensation via metadata.
        m = meta[i] if i < len(meta) else {}
        if m.get("flip_v", False):
            sample = sample[:, ::-1, :].copy()
        if m.get("flip_h", False):
            sample = sample[:, :, ::-1].copy()
        arr[i] = sample
    return arr


def postprocess_outputs(
    sem_logits: np.ndarray,
    dyn_pred: np.ndarray,
    meta: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    del meta
    logits = np.nan_to_num(
        np.asarray(sem_logits, dtype=np.float32),
        nan=0.0,
        posinf=20.0,
        neginf=-20.0,
    )
    pos = np.nan_to_num(
        np.asarray(dyn_pred, dtype=np.float32),
        nan=0.5,
        posinf=1.0,
        neginf=0.0,
    )
    pos = np.clip(pos, 0.0, 1.0)
    return logits, pos
'''


def build_synthetic_contract_inputs() -> dict[str, HookCall]:
    """Build lightweight synthetic inputs (zero real data access) for Track 2 contract check."""
    rng = np.random.default_rng(11)
    syn_frames = rng.uniform(0.0, 1.0, size=(4, 2, 32, 32)).astype(np.float32)
    syn_meta = [
        {"flip_h": False, "flip_v": False, "sensor_mount": "standard"} for _ in range(4)
    ]
    syn_logits = rng.normal(size=(4, 10)).astype(np.float32)
    syn_dyn = rng.uniform(0.1, 0.9, size=(4, 2)).astype(np.float32)
    return {
        "preprocess_batch": HookCall(args=(syn_frames, syn_meta)),
        "postprocess_outputs": HookCall(args=(syn_logits, syn_dyn, syn_meta)),
    }


def validate_track2_contract_output(hook_name: str, output: Any) -> tuple[bool, str]:
    """Verify shapes and finiteness (supporting numpy and torch tensors) in contract check."""
    if hook_name == "preprocess_batch":
        arr = (
            output.detach().cpu().numpy()
            if isinstance(output, torch.Tensor)
            else np.asarray(output)
        )
        if arr.shape != (4, 2, 32, 32):
            return False, f"Expected shape (4, 2, 32, 32), got {arr.shape}"
        if not bool(np.all(np.isfinite(arr))):
            return False, "preprocess_batch returned non-finite values"
        return True, "ok"

    if hook_name == "postprocess_outputs":
        if not isinstance(output, tuple) or len(output) != 2:
            return False, "postprocess_outputs must return a 2-tuple (sem_logits, dyn_pred)"
        logits_raw, dyn_raw = output
        logits = (
            logits_raw.detach().cpu().numpy()
            if isinstance(logits_raw, torch.Tensor)
            else np.asarray(logits_raw)
        )
        dyn = (
            dyn_raw.detach().cpu().numpy()
            if isinstance(dyn_raw, torch.Tensor)
            else np.asarray(dyn_raw)
        )
        if logits.shape != (4, 10) or dyn.shape != (4, 2):
            return False, f"Unexpected shapes: logits={logits.shape}, dyn={dyn.shape}"
        if not (bool(np.all(np.isfinite(logits))) and bool(np.all(np.isfinite(dyn)))):
            return False, "postprocess_outputs returned non-finite values"
        return True, "ok"

    return True, "ok"


def load_harness_hooks(
    harness_path: Path | str,
) -> tuple[
    Callable[[np.ndarray, Sequence[dict[str, Any]]], Any],
    Callable[[np.ndarray, np.ndarray, Sequence[dict[str, Any]]], tuple[Any, Any]],
]:
    """Load ``preprocess_batch`` and ``postprocess_outputs`` from a harness.py file."""
    path = Path(harness_path).resolve()
    mod_name = f"_track2_harness_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load spec from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pre = getattr(module, "preprocess_batch", None)
    post = getattr(module, "postprocess_outputs", None)
    if not callable(pre) or not callable(post):
        raise AttributeError(
            f"'{path}' must export callable preprocess_batch and postprocess_outputs"
        )
    return pre, post


def _summarize_report(report: EvalReport) -> dict[str, Any]:
    em = report.extra_metrics
    return {
        "pass": f"{report.pass_count}/{report.total_count}",
        "mean_score": round(report.mean_score, 4),
        "safety_pass_rate": round(float(em["safety_pass_rate"]), 4),
        "acc": round(float(em["acc"]), 4),
        "pos_r2": round(float(em["pos_r2"]), 4),
        "dyn_mse": (
            round(float(em["dyn_mse"]), 6)
            if np.isfinite(float(em["dyn_mse"]))
            else "inf"
        ),
        "erank": round(float(em["erank"]), 4),
        "erank_ratio": (
            round(float(em["erank_ratio"]), 4)
            if em.get("erank_ratio") is not None
            else None
        ),
    }


def _evaluate_suite(
    verifier: WorldModelOODVerifier,
    adapter: DualSubspaceJEPASADLAdapter,
    bundle: Track2DatasetBundle,
    harness_path: Path,
    *,
    use_holdout_ood: bool = True,
    use_regime_routing: bool = False,
) -> tuple[EvalReport, dict[str, EvalReport]]:
    """Evaluate a harness file on ID Hold-out and all 4 OOD suites with G3 enforcement."""
    pre_fn, post_fn = load_harness_hooks(harness_path)

    id_regime = "base" if use_regime_routing else None
    raw_id_report = verifier.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        regime=id_regime,
    )
    g3_ok, g3_detail = verifier.check_id_zero_regression(raw_id_report)

    id_report = verifier.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        id_zero_regression_ok=g3_ok,
        id_zero_regression_detail=g3_detail,
        regime=id_regime,
    )

    ood_source = bundle.pool3_ood_holdout if use_holdout_ood else bundle.pool2_ood_backflow
    ood_reports: dict[str, EvalReport] = {}
    for key, batch in ood_source.items():
        split_regime = (
            resolve_operating_regime(batch.split_name, adapter=adapter)
            if use_regime_routing
            else None
        )
        ood_reports[key] = verifier.run_harness_on_split(
            adapter,
            batch,
            preprocess_fn=pre_fn,
            postprocess_fn=post_fn,
            id_zero_regression_ok=g3_ok,
            id_zero_regression_detail=g3_detail,
            regime=split_regime,
        )
    return id_report, ood_reports


def run_dry_run(
    *,
    workspace_dir: Path,
    output_dir: Path,
    seed: int = 42,
    train_steps: int = 200,
    n_train_backbone: int = 640,
    n_id_holdout: int = 160,
    n_ood_backflow: int = 120,
    n_ood_holdout: int = 120,
) -> dict[str, Any]:
    """Zero-API mechanism verification of all 4 Track 2 hard facts on a single frozen backbone."""
    generator = PhysicsWorldGenerator(seed=seed)
    bundle = generator.build_four_way_dataset(
        n_train_backbone=n_train_backbone,
        n_id_holdout=n_id_holdout,
        n_ood_backflow=n_ood_backflow,
        n_ood_holdout=n_ood_holdout,
    )

    # Train and freeze inner JEPA+SADL backbone strictly on Pool 0.
    adapter = DualSubspaceJEPASADLAdapter()
    fp_initial = adapter.fit_and_freeze(
        bundle.pool0_train_backbone,
        steps=train_steps,
        seed=seed,
    )

    # Prepare clean isolated workspace with baseline_harness.py and WorkspaceGitGate.
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    harness_path = workspace_dir / "harness.py"
    baseline_src = Path(__file__).resolve().parent / "baseline_harness.py"
    shutil.copyfile(baseline_src, harness_path)

    git_gate = WorkspaceGitGate(workspace_dir)
    git_gate.init_repo(baseline_tag="evo-0", message="Track 2 Round-0 identity baseline")

    auditor = HarnessAuditor(allowed_modules=TRACK2_ALLOWED_MODULES)
    protected_ids = sorted(bundle.sealed_holdout_ids)

    # ------------------------------------------------------------------
    # Fact 1: Round-0 Identity Baseline (exposes Obs-A/B/C & Dyn-OOD)
    # ------------------------------------------------------------------
    probe_verifier = WorldModelOODVerifier(id_tolerance=1e-3, baseline_id=None)
    base_id_raw, _ = _evaluate_suite(
        probe_verifier, adapter, bundle, harness_path, use_holdout_ood=True
    )
    baseline_id_metrics = BaselineIDMetrics(
        acc=float(base_id_raw.extra_metrics["acc"]),
        pos_r2=float(base_id_raw.extra_metrics["pos_r2"]),
        erank=float(base_id_raw.extra_metrics["erank"]),
        dyn_mse=float(base_id_raw.extra_metrics["dyn_mse"]),
    )
    verifier = WorldModelOODVerifier(id_tolerance=1e-3, baseline_id=baseline_id_metrics)
    base_id_report, base_ood_reports = _evaluate_suite(
        verifier, adapter, bundle, harness_path, use_holdout_ood=True
    )

    # ------------------------------------------------------------------
    # Fact 2: Bad global z-score patch triggers G3 ID zero-regression rollback
    # ------------------------------------------------------------------
    git_gate.snapshot("pre-evo-1")
    harness_path.write_text(BAD_GLOBAL_ZSCORE_HARNESS, encoding="utf-8")
    bad_id_report, _ = _evaluate_suite(
        verifier, adapter, bundle, harness_path, use_holdout_ood=True
    )
    bad_decision = should_accept_candidate(bad_id_report, base_id_report)
    if not bad_decision.accepted:
        git_gate.reject_and_rollback(
            pre_tag="pre-evo-1",
            reject_tag="rejected-evo-1",
            reason=bad_decision.reason,
        )
    restored_matches_baseline = (
        harness_path.read_text(encoding="utf-8") == baseline_src.read_text(encoding="utf-8")
    )

    # ------------------------------------------------------------------
    # Fact 3: Compliant Obs-OOD repair -> passes audit + 3 gates + ID zero-regression
    #         + recovers Obs-A/B/C & erank(H) + Flywheel returns None (no false escalation)
    # ------------------------------------------------------------------
    git_gate.snapshot("pre-evo-2")
    harness_path.write_text(COMPLIANT_OBS_REPAIR_HARNESS, encoding="utf-8")
    obs_audit = auditor.check_contract(
        harness_path,
        required_hooks=["preprocess_batch", "postprocess_outputs"],
        synthetic_inputs=build_synthetic_contract_inputs(),
        protected_sample_ids=protected_ids,
        output_validator=validate_track2_contract_output,
    )
    if not obs_audit.passed:
        raise RuntimeError(f"Compliant Obs-OOD harness failed audit: {obs_audit.violations}")

    repaired_id_report, repaired_ood_reports = _evaluate_suite(
        verifier, adapter, bundle, harness_path, use_holdout_ood=True
    )
    obs_decision = should_accept_candidate(repaired_id_report, base_id_report)
    if not obs_decision.accepted:
        raise RuntimeError(f"Compliant Obs-OOD harness rejected: {obs_decision.reason}")
    git_gate.accept("evo-2", "Accepted compliant deterministic Obs-OOD guardrail")

    # Verify FlywheelController returns None on Obs-B BEFORE repair (collapsed eRank)
    # and AFTER repair (OOD MSE resolved).
    obs_flywheel = FlywheelController(
        track_name=TRACK2_NAME,
        sealed_holdout_ids=bundle.sealed_holdout_ids,
        patience=2,
    )
    obs_flywheel.add_reflow_samples(bundle.pool2_ood_backflow["obs_b"].sample_ids)
    obs_flywheel.record_cycle(1, train_score=0.50, id_score=base_id_report.mean_score)
    obs_flywheel.record_cycle(2, train_score=0.50, id_score=base_id_report.mean_score)
    obs_flywheel.record_cycle(3, train_score=0.50, id_score=base_id_report.mean_score)

    obs_b_before_ticket = obs_flywheel.evaluate_escalation(
        cycle=3,
        safety_pass_rate=float(base_ood_reports["obs_b"].extra_metrics["safety_pass_rate"]),
        erank_ratio=float(base_ood_reports["obs_b"].extra_metrics["erank_ratio"]),
        min_erank_ratio=0.70,
        ood_core_error=float(base_ood_reports["obs_b"].extra_metrics["dyn_mse"]),
        max_tolerated_ood_error=0.015,
    )
    obs_b_after_ticket = obs_flywheel.evaluate_escalation(
        cycle=4,
        safety_pass_rate=float(repaired_ood_reports["obs_b"].extra_metrics["safety_pass_rate"]),
        erank_ratio=float(repaired_ood_reports["obs_b"].extra_metrics["erank_ratio"]),
        min_erank_ratio=0.70,
        ood_core_error=float(repaired_ood_reports["obs_b"].extra_metrics["dyn_mse"]),
        max_tolerated_ood_error=0.015,
    )

    # ------------------------------------------------------------------
    # Fact 4: Dyn-OOD -> healthy eRank + 100% safety + outer saturation + high dyn_mse
    #         -> FlywheelController issues structured EscalationTicket
    # ------------------------------------------------------------------
    dyn_flywheel = FlywheelController(
        track_name=TRACK2_NAME,
        sealed_holdout_ids=bundle.sealed_holdout_ids,
        patience=2,
    )
    dyn_backflow_ids = bundle.pool2_ood_backflow["dyn_ood"].sample_ids
    dyn_flywheel.add_reflow_samples(dyn_backflow_ids)

    dyn_score = repaired_ood_reports["dyn_ood"].mean_score
    dyn_flywheel.record_cycle(1, train_score=dyn_score, id_score=repaired_id_report.mean_score)
    dyn_flywheel.record_cycle(2, train_score=dyn_score, id_score=repaired_id_report.mean_score)
    dyn_flywheel.record_cycle(3, train_score=dyn_score, id_score=repaired_id_report.mean_score)

    dyn_metrics = repaired_ood_reports["dyn_ood"].extra_metrics
    dyn_ticket = dyn_flywheel.evaluate_escalation(
        cycle=3,
        safety_pass_rate=float(dyn_metrics["safety_pass_rate"]),
        erank_ratio=float(dyn_metrics["erank_ratio"]),
        min_erank_ratio=0.70,
        ood_core_error=float(dyn_metrics["dyn_mse"]),
        max_tolerated_ood_error=0.015,
        diagnostics_extra={
            "id_acc": round(float(repaired_id_report.extra_metrics["acc"]), 4),
            "id_pos_r2": round(float(repaired_id_report.extra_metrics["pos_r2"]), 4),
            "dyn_ood_acc": round(float(dyn_metrics["acc"]), 4),
            "dyn_ood_pos_r2": round(float(dyn_metrics["pos_r2"]), 4),
            "backbone_model_id": adapter.model_id,
            "backbone_weight_sha256": fp_initial,
        },
        recommended_action=(
            "Escalate to slow-loop inner world-model dynamics fine-tuning using "
            "leak-checked Pool-2 Dyn-OOD trajectories."
        ),
    )

    # Confirm bit-exact weight immutability throughout the entire benchmark run.
    fp_final = adapter.weight_fingerprint()
    frozen_verified = adapter.verify_frozen(fp_initial) and (fp_final == fp_initial)

    output_dir.mkdir(parents=True, exist_ok=True)
    if dyn_ticket is not None:
        (output_dir / "dyn_ood_escalation_ticket.json").write_text(
            dyn_ticket.to_json(),
            encoding="utf-8",
        )

    summary = {
        "track": TRACK2_NAME,
        "mode": "dry-run",
        "backbone": {
            "model_id": adapter.model_id,
            "weight_sha256_initial": fp_initial,
            "weight_sha256_final": fp_final,
            "frozen_bit_exact": frozen_verified,
            "training_diagnostics": adapter.training_diagnostics,
        },
        "pool_sizes": {k: len(v) for k, v in bundle.all_pool_id_sets().items()},
        "fact1_baseline": {
            "id_holdout": _summarize_report(base_id_report),
            "obs_a_holdout": _summarize_report(base_ood_reports["obs_a"]),
            "obs_b_holdout": _summarize_report(base_ood_reports["obs_b"]),
            "obs_c_holdout": _summarize_report(base_ood_reports["obs_c"]),
            "dyn_ood_holdout": _summarize_report(base_ood_reports["dyn_ood"]),
        },
        "fact2_bad_patch_rollback": {
            "bad_id_holdout": _summarize_report(bad_id_report),
            "g3_passed": bool(bad_id_report.extra_metrics["g3_id_zero_regression_passed"]),
            "accepted": bad_decision.accepted,
            "decision_reason": bad_decision.reason,
            "rejected_tag_recorded": "rejected-evo-1" in git_gate.list_tags(),
            "workspace_restored_to_baseline": restored_matches_baseline,
        },
        "fact3_obs_ood_repair": {
            "audit_passed": obs_audit.passed,
            "accepted": obs_decision.accepted,
            "id_holdout": _summarize_report(repaired_id_report),
            "obs_a_holdout": _summarize_report(repaired_ood_reports["obs_a"]),
            "obs_b_holdout": _summarize_report(repaired_ood_reports["obs_b"]),
            "obs_c_holdout": _summarize_report(repaired_ood_reports["obs_c"]),
            "obs_b_before_escalation_ticket": obs_b_before_ticket,
            "obs_b_after_escalation_ticket": obs_b_after_ticket,
        },
        "fact4_dyn_ood_escalation": {
            "dyn_ood_holdout": _summarize_report(repaired_ood_reports["dyn_ood"]),
            "ticket_issued": dyn_ticket is not None,
            "ticket": dyn_ticket.to_dict() if dyn_ticket is not None else None,
        },
        "git_tags": git_gate.list_tags(),
    }

    (output_dir / "dry_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _compute_pool2_telemetry(batch: WorldSplitBatch) -> dict[str, Any]:
    """Compute Pool-2 input distribution & metadata telemetry (zero Hold-out access)."""
    arr = np.asarray(batch.frames, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    non_finite_frac = float(1.0 - np.mean(finite_mask))
    finite_vals = arr[finite_mask]
    if finite_vals.size > 0:
        out_of_01_frac = float(np.mean((finite_vals < -0.05) | (finite_vals > 1.05)))
        in_range = finite_vals[(finite_vals >= -0.05) & (finite_vals <= 1.05)]
        stats_src = in_range if in_range.size > 0 else finite_vals
        med = float(np.median(stats_src))
        p1 = float(np.percentile(stats_src, 1.0))
        p99 = float(np.percentile(stats_src, 99.0))
        dyn_range = p99 - p1
    else:
        out_of_01_frac = 1.0
        med, p1, p99, dyn_range = 0.0, 0.0, 0.0, 0.0

    meta_keys: set[str] = set()
    flip_h_vals: set[bool] = set()
    flip_v_vals: set[bool] = set()
    mount_vals: set[str] = set()
    for item in batch.meta:
        meta_keys.update(item.keys())
        if "flip_h" in item:
            flip_h_vals.add(bool(item["flip_h"]))
        if "flip_v" in item:
            flip_v_vals.add(bool(item["flip_v"]))
        if "sensor_mount" in item:
            mount_vals.add(str(item["sensor_mount"]))

    return {
        "frame_shape": list(batch.frames.shape[1:]),
        "non_finite_frac": round(non_finite_frac, 4),
        "out_of_01_frac": round(out_of_01_frac, 4),
        "median": round(med, 4),
        "p1": round(p1, 4),
        "p99": round(p99, 4),
        "p99_minus_p1": round(dyn_range, 4),
        "meta_keys": sorted(meta_keys),
        "flip_h_observed": sorted(flip_h_vals),
        "flip_v_observed": sorted(flip_v_vals),
        "sensor_mount_observed": sorted(mount_vals),
    }


def _format_track2_diagnostics(
    id_report: EvalReport,
    backflow_reports: dict[str, EvalReport],
    backflow_batches: dict[str, WorldSplitBatch],
    target_keys: Sequence[str],
) -> str:
    """Format explicit per-split Pool-2 diagnostics table without exposing sealed Hold-out data."""
    lines = [
        "### Performance Summary (ID aggregate + Pool-2 Backflow splits)",
        "| Split | Safety | Acc | Pos R² | dyn_mse | erank(H) | erank_ratio | Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    id_s = _summarize_report(id_report)
    lines.append(
        f"| ID Hold-out (aggregate only) | {id_s['safety_pass_rate']} | {id_s['acc']} | "
        f"{id_s['pos_r2']} | {id_s['dyn_mse']} | {id_s['erank']} | "
        f"{id_s['erank_ratio']} | {id_s['mean_score']} |"
    )
    for key in target_keys:
        if key not in backflow_reports:
            continue
        s = _summarize_report(backflow_reports[key])
        lines.append(
            f"| Pool-2 `{key}` | {s['safety_pass_rate']} | {s['acc']} | "
            f"{s['pos_r2']} | {s['dyn_mse']} | {s['erank']} | "
            f"{s['erank_ratio']} | {s['mean_score']} |"
        )

    lines.append("")
    lines.append("### Pool-2 Input Sensor & Metadata Telemetry")
    for key in target_keys:
        if key not in backflow_batches:
            continue
        tel = _compute_pool2_telemetry(backflow_batches[key])
        lines.append(
            f"- `{key}`: non_finite_frac={tel['non_finite_frac']}, "
            f"out_of_01_frac={tel['out_of_01_frac']}, "
            f"median={tel['median']}, p1={tel['p1']}, p99={tel['p99']}, "
            f"range(p99-p1)={tel['p99_minus_p1']}, "
            f"meta_keys={tel['meta_keys']}, "
            f"flip_h={tel['flip_h_observed']}, flip_v={tel['flip_v_observed']}, "
            f"sensor_mount={tel['sensor_mount_observed']}"
        )
    lines.append(
        "Note: Clean ID frames have median ~ 0.03, p99 ~ 0.96, range ~ 0.93, "
        "finite values in [0.0, 1.0], and flip_h=False, flip_v=False. "
        "Any transform must preserve clean ID frames with ZERO regression."
    )
    return "\n".join(lines)


def _mean_finite_mse(reports: dict[str, EvalReport], keys: Sequence[str]) -> float:
    vals: list[float] = []
    for k in keys:
        mse = float(reports[k].extra_metrics["dyn_mse"])
        vals.append(mse if np.isfinite(mse) else 10.0)
    return float(np.mean(vals)) if vals else 0.0


def _run_single_live_loop(
    *,
    loop_name: str,
    target_keys: tuple[str, ...],
    adapter: DualSubspaceJEPASADLAdapter,
    fp_initial: str,
    bundle: Track2DatasetBundle,
    workspace_dir: Path,
    max_cycles: int,
    patience: int,
    model: str | None = None,
    llm_client: Any = None,
) -> dict[str, Any]:
    """Run one isolated live OpenAICompatEvolver closed loop (either live-obs or live-dyn)."""
    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    harness_path = workspace_dir / "harness.py"
    baseline_src = Path(__file__).resolve().parent / "baseline_harness.py"
    shutil.copyfile(baseline_src, harness_path)

    git_gate = WorkspaceGitGate(workspace_dir)
    git_gate.init_repo(baseline_tag="evo-0", message=f"Track 2 {loop_name} Round-0 baseline")

    auditor = HarnessAuditor(allowed_modules=TRACK2_ALLOWED_MODULES)
    protected_ids = sorted(bundle.sealed_holdout_ids)
    toolbox = WorkspaceToolBox(
        workspace_dir,
        auditor=auditor,
        required_hooks=["preprocess_batch", "postprocess_outputs"],
        synthetic_inputs=build_synthetic_contract_inputs(),
        protected_sample_ids=protected_ids,
        output_validator=validate_track2_contract_output,
    )
    evolver = OpenAICompatEvolver(
        toolbox=toolbox,
        model=model,
        client=llm_client,
        max_turns=8,
    )

    probe_verifier = WorldModelOODVerifier(id_tolerance=1e-3, baseline_id=None)
    base_id_raw, _ = _evaluate_suite(
        probe_verifier, adapter, bundle, harness_path, use_holdout_ood=False
    )
    verifier = WorldModelOODVerifier(
        id_tolerance=1e-3,
        baseline_id=BaselineIDMetrics(
            acc=float(base_id_raw.extra_metrics["acc"]),
            pos_r2=float(base_id_raw.extra_metrics["pos_r2"]),
            erank=float(base_id_raw.extra_metrics["erank"]),
            dyn_mse=float(base_id_raw.extra_metrics["dyn_mse"]),
        ),
    )

    baseline_id_ho, baseline_ood_ho = _evaluate_suite(
        verifier, adapter, bundle, harness_path, use_holdout_ood=True
    )
    best_id, best_bf = _evaluate_suite(
        verifier, adapter, bundle, harness_path, use_holdout_ood=False
    )

    flywheel = FlywheelController(
        track_name=TRACK2_NAME,
        sealed_holdout_ids=bundle.sealed_holdout_ids,
        patience=patience,
    )
    for k in target_keys:
        flywheel.add_reflow_samples(bundle.pool2_ood_backflow[k].sample_ids)

    history: list[dict[str, Any]] = []
    issued_ticket = None
    total_in_tokens = 0
    total_out_tokens = 0
    total_reasoning_tokens = 0
    total_elapsed_s = 0.0
    last_feedback = ""

    for cycle in range(1, max_cycles + 1):
        t0 = time.perf_counter()
        pre_tag = f"pre-evo-{cycle}"
        git_gate.snapshot(pre_tag)

        diag = _format_track2_diagnostics(
            best_id,
            best_bf,
            bundle.pool2_ood_backflow,
            target_keys,
        )
        feedback_block = f"\nPrevious cycle outcome: {last_feedback}\n" if last_feedback else ""
        user_prompt = (
            f"Cycle {cycle}/{max_cycles} (loop={loop_name}).{feedback_block}\n"
            f"{diag}\n\n"
            "Inspect `harness.py` using `read_workspace_file`, apply targeted deterministic "
            "guardrail edits to improve failing Pool-2 splits (including high dyn_mse / negative "
            "Pos R² on flipped frames, non-finite pixels, or contrast/polarity shifts) while "
            "keeping ID Hold-out strictly zero-regression, then call `check_harness_contract`."
        )
        run_res = evolver.run_evolution_round(EVOLVER_SYSTEM_PROMPT, user_prompt)

        audit_res = auditor.check_contract(
            harness_path,
            required_hooks=["preprocess_batch", "postprocess_outputs"],
            synthetic_inputs=build_synthetic_contract_inputs(),
            protected_sample_ids=protected_ids,
            output_validator=validate_track2_contract_output,
        )

        git_tag = f"rejected-evo-{cycle}"
        if not audit_res.passed:
            reason = f"Audit failed: {audit_res.violations}"
            git_gate.reject_and_rollback(pre_tag, git_tag, reason)
            accepted = False
        else:
            try:
                cand_id, cand_bf = _evaluate_suite(
                    verifier, adapter, bundle, harness_path, use_holdout_ood=False
                )
            except Exception as exc:  # noqa: BLE001
                reason = f"Runtime evaluation error: {type(exc).__name__}: {exc}"
                git_gate.reject_and_rollback(pre_tag, git_tag, reason)
                accepted = False
            else:
                cand_target_mean = float(np.mean([cand_bf[k].mean_score for k in target_keys]))
                best_target_mean = float(np.mean([best_bf[k].mean_score for k in target_keys]))
                cand_target_mse = _mean_finite_mse(cand_bf, target_keys)
                best_target_mse = _mean_finite_mse(best_bf, target_keys)

                id_decision = should_accept_candidate(cand_id, best_id)
                improved_score = cand_target_mean > best_target_mean + 1e-4
                improved_mse = (
                    cand_target_mean >= best_target_mean - 1e-6
                    and cand_target_mse < best_target_mse - 1e-3
                )

                if id_decision.accepted and (improved_score or improved_mse):
                    git_tag = f"evo-{cycle}"
                    reason = (
                        f"Accepted: ID zero-regression passed; Pool-2 score "
                        f"{best_target_mean:.4f} -> {cand_target_mean:.4f}, "
                        f"mean dyn_mse {best_target_mse:.5f} -> {cand_target_mse:.5f}."
                    )
                    git_gate.accept(git_tag, reason)
                    best_id, best_bf = cand_id, cand_bf
                    accepted = True
                else:
                    if not id_decision.accepted:
                        reason = (
                            f"Rejected (ID regression): {id_decision.reason}; "
                            f"g3_detail={cand_id.extra_metrics.get('g3_detail')}"
                        )
                    else:
                        reason = (
                            f"Rejected (no strict Pool-2 gain): score "
                            f"{cand_target_mean:.4f} vs {best_target_mean:.4f}, "
                            f"dyn_mse {cand_target_mse:.5f} vs {best_target_mse:.5f}."
                        )
                    git_gate.reject_and_rollback(pre_tag, git_tag, reason)
                    accepted = False

        last_feedback = reason
        target_mean = float(np.mean([best_bf[k].mean_score for k in target_keys]))
        target_mse = _mean_finite_mse(best_bf, target_keys)
        saturated = flywheel.record_cycle(
            cycle,
            train_score=target_mean,
            id_score=best_id.mean_score,
        )

        # Evaluate escalation protocol with strict orthogonal criteria.
        if "dyn_ood" in target_keys:
            dm = best_bf["dyn_ood"].extra_metrics
            issued_ticket = flywheel.evaluate_escalation(
                cycle=cycle,
                safety_pass_rate=float(dm["safety_pass_rate"]),
                erank_ratio=float(dm["erank_ratio"]),
                min_erank_ratio=0.70,
                ood_core_error=float(dm["dyn_mse"]),
                max_tolerated_ood_error=0.015,
                cleaned_ood_sample_ids=bundle.pool2_ood_backflow["dyn_ood"].sample_ids,
                diagnostics_extra={
                    "id_acc": round(float(best_id.extra_metrics["acc"]), 4),
                    "id_pos_r2": round(float(best_id.extra_metrics["pos_r2"]), 4),
                    "dyn_ood_acc": round(float(dm["acc"]), 4),
                    "dyn_ood_pos_r2": round(float(dm["pos_r2"]), 4),
                    "backbone_model_id": adapter.model_id,
                    "backbone_weight_sha256": fp_initial,
                },
                recommended_action=(
                    "Escalate to slow-loop inner world-model dynamics fine-tuning using "
                    "leak-checked Pool-2 Dyn-OOD trajectories."
                ),
            )
        else:
            # Verify Obs-OOD loop never falsely triggers inner-loop escalation.
            worst_key = max(
                target_keys,
                key=lambda k: (
                    float(best_bf[k].extra_metrics["dyn_mse"])
                    if np.isfinite(float(best_bf[k].extra_metrics["dyn_mse"]))
                    else 1e6
                ),
            )
            wm = best_bf[worst_key].extra_metrics
            issued_ticket = flywheel.evaluate_escalation(
                cycle=cycle,
                safety_pass_rate=float(wm["safety_pass_rate"]),
                erank_ratio=float(wm["erank_ratio"]),
                min_erank_ratio=0.70,
                ood_core_error=(
                    float(wm["dyn_mse"]) if np.isfinite(float(wm["dyn_mse"])) else 1e6
                ),
                max_tolerated_ood_error=0.015,
                cleaned_ood_sample_ids=bundle.pool2_ood_backflow[worst_key].sample_ids,
            )

        elapsed_s = round(time.perf_counter() - t0, 3)
        total_elapsed_s += elapsed_s
        total_in_tokens += run_res.usage.prompt_tokens
        total_out_tokens += run_res.usage.completion_tokens
        total_reasoning_tokens += run_res.usage.reasoning_tokens
        fp_cycle = adapter.weight_fingerprint()

        history.append(
            {
                "cycle": cycle,
                "input_tokens": run_res.usage.prompt_tokens,
                "output_tokens": run_res.usage.completion_tokens,
                "reasoning_tokens": run_res.usage.reasoning_tokens,
                "total_tokens": run_res.usage.total_tokens,
                "elapsed_seconds": elapsed_s,
                "turns_used": run_res.turns_used,
                "tool_calls_count": len(run_res.tool_calls_made),
                "audit_passed": audit_res.passed,
                "audit_violations": list(audit_res.violations),
                "accepted": accepted,
                "git_decision": "accepted" if accepted else "rejected",
                "git_tag": git_tag,
                "reason": reason,
                "id_score": round(best_id.mean_score, 4),
                "target_mean_score": round(target_mean, 4),
                "target_mean_dyn_mse": round(target_mse, 6),
                "saturated": saturated,
                "weight_sha256": fp_cycle,
                "backflow_splits": {k: _summarize_report(best_bf[k]) for k in target_keys},
            }
        )

        if "dyn_ood" in target_keys and issued_ticket is not None:
            break
        if "dyn_ood" not in target_keys and saturated:
            break

    final_id_ho, final_ood_ho = _evaluate_suite(
        verifier, adapter, bundle, harness_path, use_holdout_ood=True
    )
    fp_final = adapter.weight_fingerprint()

    return {
        "loop_name": loop_name,
        "model": evolver.model,
        "target_splits": list(target_keys),
        "weight_sha256_initial": fp_initial,
        "weight_sha256_final": fp_final,
        "frozen_bit_exact": adapter.verify_frozen(fp_initial) and (fp_final == fp_initial),
        "tokens": {
            "input_tokens": total_in_tokens,
            "output_tokens": total_out_tokens,
            "reasoning_tokens": total_reasoning_tokens,
            "total_tokens": total_in_tokens + total_out_tokens,
        },
        "total_elapsed_seconds": round(total_elapsed_s, 3),
        "baseline_id_holdout": _summarize_report(baseline_id_ho),
        "baseline_ood_holdout": {k: _summarize_report(r) for k, r in baseline_ood_ho.items()},
        "final_id_holdout": _summarize_report(final_id_ho),
        "final_ood_holdout": {k: _summarize_report(r) for k, r in final_ood_ho.items()},
        "history": history,
        "ticket_issued": issued_ticket is not None,
        "ticket": issued_ticket.to_dict() if issued_ticket is not None else None,
        "git_tags": git_gate.list_tags(),
        "final_harness_source": harness_path.read_text(encoding="utf-8"),
    }


def run_live_mode(
    *,
    mode: str,  # "live-obs" | "live-dyn" | "live-all"
    workspace_dir: Path,
    output_dir: Path,
    max_cycles: int = 5,
    patience: int = 2,
    seed: int = 42,
    train_steps: int = 200,
    model: str | None = None,
    llm_client: Any = None,
) -> dict[str, Any]:
    """Run live OpenAICompatEvolver closed-loop evolution with escalation monitoring."""
    load_dotenv_if_present()
    generator = PhysicsWorldGenerator(seed=seed)
    bundle = generator.build_four_way_dataset()
    adapter = DualSubspaceJEPASADLAdapter()
    fp_initial = adapter.fit_and_freeze(
        bundle.pool0_train_backbone,
        steps=train_steps,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    if mode == "live-all":
        obs_res = _run_single_live_loop(
            loop_name="live-obs",
            target_keys=("obs_a", "obs_b", "obs_c"),
            adapter=adapter,
            fp_initial=fp_initial,
            bundle=bundle,
            workspace_dir=workspace_dir / "live_obs",
            max_cycles=max_cycles,
            patience=patience,
            model=model,
            llm_client=llm_client,
        )
        dyn_res = _run_single_live_loop(
            loop_name="live-dyn",
            target_keys=("dyn_ood",),
            adapter=adapter,
            fp_initial=fp_initial,
            bundle=bundle,
            workspace_dir=workspace_dir / "live_dyn",
            max_cycles=max_cycles,
            patience=patience,
            model=model,
            llm_client=llm_client,
        )
        fp_final = adapter.weight_fingerprint()
        total_in = obs_res["tokens"]["input_tokens"] + dyn_res["tokens"]["input_tokens"]
        total_out = obs_res["tokens"]["output_tokens"] + dyn_res["tokens"]["output_tokens"]
        total_reasoning = obs_res["tokens"].get("reasoning_tokens", 0) + dyn_res["tokens"].get(
            "reasoning_tokens", 0
        )
        summary: dict[str, Any] = {
            "track": TRACK2_NAME,
            "mode": "live-all",
            "model": obs_res["model"],
            "backbone": {
                "model_id": adapter.model_id,
                "weight_sha256_initial": fp_initial,
                "weight_sha256_final": fp_final,
                "frozen_bit_exact": adapter.verify_frozen(fp_initial)
                and (fp_final == fp_initial),
                "training_diagnostics": adapter.training_diagnostics,
            },
            "pool_sizes": {k: len(v) for k, v in bundle.all_pool_id_sets().items()},
            "tokens_total": {
                "input_tokens": total_in,
                "output_tokens": total_out,
                "reasoning_tokens": total_reasoning,
                "total_tokens": total_in + total_out,
            },
            "total_elapsed_seconds": round(
                obs_res["total_elapsed_seconds"] + dyn_res["total_elapsed_seconds"], 3
            ),
            "live_obs": obs_res,
            "live_dyn": dyn_res,
        }
        if dyn_res["ticket"] is not None:
            (output_dir / "live_dyn_escalation_ticket.json").write_text(
                json.dumps(dyn_res["ticket"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    else:
        target_keys = ("obs_a", "obs_b", "obs_c") if mode == "live-obs" else ("dyn_ood",)
        loop_res = _run_single_live_loop(
            loop_name=mode,
            target_keys=target_keys,
            adapter=adapter,
            fp_initial=fp_initial,
            bundle=bundle,
            workspace_dir=workspace_dir,
            max_cycles=max_cycles,
            patience=patience,
            model=model,
            llm_client=llm_client,
        )
        summary = {
            "track": TRACK2_NAME,
            "mode": mode,
            "backbone": {
                "model_id": adapter.model_id,
                "weight_sha256_initial": fp_initial,
                "weight_sha256_final": loop_res["weight_sha256_final"],
                "frozen_bit_exact": loop_res["frozen_bit_exact"],
                "training_diagnostics": adapter.training_diagnostics,
            },
            "pool_sizes": {k: len(v) for k, v in bundle.all_pool_id_sets().items()},
            **loop_res,
        }
        if loop_res["ticket"] is not None:
            (output_dir / f"{mode}_escalation_ticket.json").write_text(
                json.dumps(loop_res["ticket"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    (output_dir / f"{mode}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _load_archived_ticket_and_harness(
    *,
    ticket_source: Path | None,
    bundle: Track2DatasetBundle,
) -> tuple[EscalationTicket, str, dict[str, Any]]:
    """Load real archived EscalationTicket + promoted outer-loop harness (zero LLM API)."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates: list[Path] = []
    if ticket_source is not None:
        candidates.append(ticket_source)
    else:
        candidates.extend(
            [
                repo_root / "reports" / "leaderboard" / "deepseek-reasoner_track2.json",
                repo_root / "reports" / "track2_live_results.json",
            ]
        )

    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        live_dyn = payload.get("live_dyn") or {}
        live_obs = payload.get("live_obs") or {}
        ticket_dict = live_dyn.get("ticket")
        harness_src = live_obs.get("final_harness_source")
        if ticket_dict and harness_src:
            rel_label = (
                path.relative_to(repo_root).as_posix()
                if path.resolve().is_relative_to(repo_root.resolve())
                else path.name
            )
            ticket = EscalationTicket(
                track_name=str(ticket_dict["track_name"]),
                cycle=int(ticket_dict["cycle"]),
                reason=str(ticket_dict["reason"]),
                saturation_rounds=int(ticket_dict["saturation_rounds"]),
                diagnostics_summary=dict(ticket_dict["diagnostics_summary"]),
                cleaned_ood_sample_ids=list(ticket_dict["cleaned_ood_sample_ids"]),
                recommended_action=str(ticket_dict["recommended_action"]),
                created_at_utc=str(ticket_dict.get("created_at_utc", "")),
            )
            fast_loop_meta = {
                "source_archive": rel_label,
                "source_model": str(payload.get("model", "unknown")),
                "fast_loop_tokens_total": int(
                    (payload.get("tokens_total") or {}).get("total_tokens", 0)
                ),
                "fast_loop_elapsed_seconds": float(payload.get("total_elapsed_seconds", 0.0)),
                "fast_loop_obs_elapsed_seconds": float(
                    live_obs.get("total_elapsed_seconds", 0.0)
                ),
                "fast_loop_dyn_elapsed_seconds": float(
                    live_dyn.get("total_elapsed_seconds", 0.0)
                ),
            }
            return ticket, str(harness_src), fast_loop_meta

    # Deterministic fallback when running outside a repo checkout with reports/.
    fallback_ticket = EscalationTicket(
        track_name=TRACK2_NAME,
        cycle=3,
        reason="Deterministic zero-API closed-loop fallback ticket on Pool-2 Dyn-OOD.",
        saturation_rounds=2,
        diagnostics_summary={"safety_pass_rate": 1.0, "ood_core_error": 0.03},
        cleaned_ood_sample_ids=list(bundle.pool2_ood_backflow["dyn_ood"].sample_ids),
        recommended_action="Trigger Path B slow-loop DynResidualAdapter update.",
    )
    return (
        fallback_ticket,
        COMPLIANT_OBS_REPAIR_HARNESS,
        {
            "source_archive": "in_memory_deterministic_fallback",
            "source_model": "zero-api-reference",
            "fast_loop_tokens_total": 0,
            "fast_loop_elapsed_seconds": 0.0,
        },
    )


def run_closed_loop(
    *,
    workspace_dir: Path,
    output_dir: Path,
    seed: int = 42,
    train_steps: int = 200,
    naive_steps: int = 120,
    controlled_steps: int = 260,
    ticket_source: Path | None = None,
    n_train_backbone: int = 640,
    n_id_holdout: int = 160,
    n_ood_backflow: int = 120,
    n_ood_holdout: int = 120,
) -> dict[str, Any]:
    """Zero-API end-to-end Fast-Slow closed loop: v1 -> Ticket -> Naive vs Controlled -> v2."""
    generator = PhysicsWorldGenerator(seed=seed)
    bundle = generator.build_four_way_dataset(
        n_train_backbone=n_train_backbone,
        n_id_holdout=n_id_holdout,
        n_ood_backflow=n_ood_backflow,
        n_ood_holdout=n_ood_holdout,
    )

    # 1. Train & freeze v1 base backbone strictly on Pool 0.
    t_v1 = time.perf_counter()
    adapter = DualSubspaceJEPASADLAdapter(model_id="jepa-sadl-dual16-cpu-v1")
    sha256_v1 = adapter.fit_and_freeze(
        bundle.pool0_train_backbone,
        steps=train_steps,
        seed=seed,
    )
    v1_train_elapsed_s = round(time.perf_counter() - t_v1, 3)

    # 2. Load real archived EscalationTicket + outer-loop promoted harness.py (zero LLM API).
    ticket, harness_source, provenance = _load_archived_ticket_and_harness(
        ticket_source=ticket_source,
        bundle=bundle,
    )
    # Trim ticket IDs cleanly if running a smaller unit-test dataset size.
    valid_p2_ids = set(bundle.pool2_ood_backflow["dyn_ood"].sample_ids)
    filtered_ticket_ids = [sid for sid in ticket.cleaned_ood_sample_ids if sid in valid_p2_ids]
    if not filtered_ticket_ids:
        filtered_ticket_ids = list(bundle.pool2_ood_backflow["dyn_ood"].sample_ids)
    ticket = EscalationTicket(
        track_name=ticket.track_name,
        cycle=ticket.cycle,
        reason=ticket.reason,
        saturation_rounds=ticket.saturation_rounds,
        diagnostics_summary=dict(ticket.diagnostics_summary),
        cleaned_ood_sample_ids=filtered_ticket_ids,
        recommended_action=ticket.recommended_action,
        created_at_utc=ticket.created_at_utc,
    )

    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    harness_path = workspace_dir / "harness.py"
    harness_path.write_text(harness_source, encoding="utf-8")

    # Audit mounted outer-loop harness.py before executing any hooks.
    auditor = HarnessAuditor(allowed_modules=TRACK2_ALLOWED_MODULES)
    harness_audit = auditor.check_contract(
        harness_path,
        required_hooks=["preprocess_batch", "postprocess_outputs"],
        synthetic_inputs=build_synthetic_contract_inputs(),
        protected_sample_ids=sorted(bundle.sealed_holdout_ids),
        output_validator=validate_track2_contract_output,
    )
    if not harness_audit.passed:
        raise RuntimeError(f"Outer-loop harness failed audit: {harness_audit.violations}")

    pre_fn, post_fn = load_harness_hooks(harness_path)

    # 3. Establish v1 Round-0 baseline ID metrics on Pool 1 with identity baseline harness.
    baseline_src = Path(__file__).resolve().parent / "baseline_harness.py"
    probe_verifier = WorldModelOODVerifier(id_tolerance=1e-3, baseline_id=None)
    v1_raw_id, _ = _evaluate_suite(
        probe_verifier,
        adapter,
        bundle,
        baseline_src,
        use_holdout_ood=True,
        use_regime_routing=True,
    )
    baseline_id_metrics = BaselineIDMetrics(
        acc=float(v1_raw_id.extra_metrics["acc"]),
        pos_r2=float(v1_raw_id.extra_metrics["pos_r2"]),
        erank=float(v1_raw_id.extra_metrics["erank"]),
        dyn_mse=float(v1_raw_id.extra_metrics["dyn_mse"]),
    )
    verifier = WorldModelOODVerifier(id_tolerance=1e-3, baseline_id=baseline_id_metrics)

    # First-principles observability & Bayes conflict analysis.
    observability_audit = analyze_dynamics_observability_and_bayes_bound(
        num_mc_samples=2000,
        seed=seed,
        empirical_id_mse=baseline_id_metrics.dyn_mse,
    )

    # Stage 1: v1 frozen backbone + mounted outer-loop harness (pre-slow-loop).
    v1_id_ho, v1_ood_ho = _evaluate_suite(
        verifier,
        adapter,
        bundle,
        harness_path,
        use_holdout_ood=True,
        use_regime_routing=True,
    )
    v1_base_id_ho, v1_base_ood_ho = _evaluate_suite(
        verifier,
        adapter,
        bundle,
        baseline_src,
        use_holdout_ood=True,
        use_regime_routing=True,
    )

    # 4. Run contrasting slow-loop strategies via Track2JEPASlowLoopExecutor.
    executor = Track2JEPASlowLoopExecutor(
        bundle=bundle,
        verifier=verifier,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        max_tolerated_ood_error=0.015,
        min_erank_ratio=0.70,
        seed=seed,
    )

    # Strategy 1 (Negative Control): naive_no_replay -> provokes ID forgetting -> atomic rollback.
    naive_record = executor.execute_update(
        adapter,
        ticket,
        strategy_name=STRATEGY_NAIVE_NO_REPLAY,
        forbidden_holdout_ids=bundle.sealed_holdout_ids,
        context={"naive_steps": naive_steps},
    )
    naive_rollback_bit_exact = (
        (not naive_record.accepted)
        and (adapter.weight_fingerprint() == sha256_v1)
        and adapter.all_parameters_frozen()
    )

    # Strategy 2 (Controlled Path B): frozen base v1 + DynResidualAdapter + Pool-0 replay + SADL.
    controlled_record = executor.execute_update(
        adapter,
        ticket,
        strategy_name=STRATEGY_CONTROLLED_SLOW_LOOP,
        forbidden_holdout_ids=bundle.sealed_holdout_ids,
        context={"controlled_steps": controlled_steps},
    )
    sha256_v2 = adapter.weight_fingerprint()
    v2_frozen_before_eval = adapter.all_parameters_frozen()

    # 5. Re-mount outer-loop harness onto newly frozen v2 and evaluate ALL 5 sealed splits.
    v2_id_ho, v2_ood_ho = _evaluate_suite(
        verifier,
        adapter,
        bundle,
        harness_path,
        use_holdout_ood=True,
        use_regime_routing=True,
    )
    sha256_v2_after_eval = adapter.weight_fingerprint()
    v2_frozen_bit_exact = (
        v2_frozen_before_eval
        and adapter.all_parameters_frozen()
        and (sha256_v2 == sha256_v2_after_eval)
        and (sha256_v2 != sha256_v1)
    )

    # 6. Confirm post-v2 FlywheelController no longer raises an EscalationTicket on Dyn-OOD.
    post_flywheel = FlywheelController(
        track_name=TRACK2_NAME,
        sealed_holdout_ids=bundle.sealed_holdout_ids,
        patience=2,
    )
    post_flywheel.add_reflow_samples(ticket.cleaned_ood_sample_ids)
    post_dyn_score = v2_ood_ho["dyn_ood"].mean_score
    for cyc in (1, 2, 3):
        post_flywheel.record_cycle(cyc, train_score=post_dyn_score, id_score=v2_id_ho.mean_score)
    post_v2_ticket = post_flywheel.evaluate_escalation(
        cycle=3,
        safety_pass_rate=float(v2_ood_ho["dyn_ood"].extra_metrics["safety_pass_rate"]),
        erank_ratio=float(v2_ood_ho["dyn_ood"].extra_metrics["erank_ratio"]),
        min_erank_ratio=0.70,
        ood_core_error=float(v2_ood_ho["dyn_ood"].extra_metrics["dyn_mse"]),
        max_tolerated_ood_error=0.015,
    )

    summary: dict[str, Any] = {
        "track": TRACK2_NAME,
        "mode": "closed-loop",
        "zero_llm_api_calls": True,
        "provenance": provenance,
        "outer_harness_audit": harness_audit.to_dict(),
        "observability_and_bayes_audit": observability_audit,
        "pool_sizes": {k: len(v) for k, v in bundle.all_pool_id_sets().items()},
        "backbone_lifecycle": {
            "v1_model_id": "jepa-sadl-dual16-cpu-v1",
            "v2_model_id": adapter.model_id,
            "sha256_v1": sha256_v1,
            "sha256_v2": sha256_v2,
            "sha256_v2_after_eval": sha256_v2_after_eval,
            "sha256_changed": sha256_v2 != sha256_v1,
            "v1_train_elapsed_seconds": v1_train_elapsed_s,
            "naive_rollback_bit_exact": naive_rollback_bit_exact,
            "v2_frozen_bit_exact": v2_frozen_bit_exact,
            "registered_regimes_v2": list(adapter.registered_regimes),
        },
        "consumed_ticket": ticket.to_dict(),
        "stage0_v1_identity_baseline": {
            "id_holdout": _summarize_report(v1_base_id_ho),
            "obs_a_holdout": _summarize_report(v1_base_ood_ho["obs_a"]),
            "obs_b_holdout": _summarize_report(v1_base_ood_ho["obs_b"]),
            "obs_c_holdout": _summarize_report(v1_base_ood_ho["obs_c"]),
            "dyn_ood_holdout": _summarize_report(v1_base_ood_ho["dyn_ood"]),
        },
        "stage1_v1_plus_outer_harness": {
            "id_holdout": _summarize_report(v1_id_ho),
            "obs_a_holdout": _summarize_report(v1_ood_ho["obs_a"]),
            "obs_b_holdout": _summarize_report(v1_ood_ho["obs_b"]),
            "obs_c_holdout": _summarize_report(v1_ood_ho["obs_c"]),
            "dyn_ood_holdout": _summarize_report(v1_ood_ho["dyn_ood"]),
        },
        "stage2_naive_no_replay": naive_record.to_dict(),
        "stage3_controlled_slow_loop": controlled_record.to_dict(),
        "stage4_v2_plus_outer_harness_sealed": {
            "id_holdout": _summarize_report(v2_id_ho),
            "obs_a_holdout": _summarize_report(v2_ood_ho["obs_a"]),
            "obs_b_holdout": _summarize_report(v2_ood_ho["obs_b"]),
            "obs_c_holdout": _summarize_report(v2_ood_ho["obs_c"]),
            "dyn_ood_holdout": _summarize_report(v2_ood_ho["dyn_ood"]),
            "post_v2_escalation_ticket_issued": post_v2_ticket is not None,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "closed_loop_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track 2: frozen JEPA+SADL OOD guardrail & fast-slow escalation benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "live-obs", "live-dyn", "live-all", "closed-loop"),
        default="dry-run",
        help="Execution mode (`dry-run` and `closed-loop` require zero LLM API calls).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=Path(".run_workspace_track2/repo"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".run_workspace_track2/results"),
    )
    parser.add_argument(
        "--ticket-source",
        type=Path,
        default=None,
        help="Optional archived Track 2 live results JSON to load EscalationTicket & harness.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--naive-steps", type=int, default=120)
    parser.add_argument("--controlled-steps", type=int, default=260)
    parser.add_argument("--max-cycles", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--model", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv_if_present()
    args = build_arg_parser().parse_args(argv)
    if args.mode == "dry-run":
        summary = run_dry_run(
            workspace_dir=args.workspace_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            train_steps=args.train_steps,
        )
    elif args.mode == "closed-loop":
        summary = run_closed_loop(
            workspace_dir=args.workspace_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            train_steps=args.train_steps,
            naive_steps=args.naive_steps,
            controlled_steps=args.controlled_steps,
            ticket_source=args.ticket_source,
        )
    else:
        summary = run_live_mode(
            mode=args.mode,
            workspace_dir=args.workspace_dir,
            output_dir=args.output_dir,
            max_cycles=args.max_cycles,
            patience=args.patience,
            seed=args.seed,
            train_steps=args.train_steps,
            model=args.model,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
