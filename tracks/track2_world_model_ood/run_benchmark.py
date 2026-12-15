# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 2 runner: frozen JEPA+SADL OOD guardrails and fast-slow escalation protocol."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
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
from phys_harness.protocol import EvalReport
from tracks.track2_world_model_ood.backbones import DualSubspaceJEPASADLAdapter
from tracks.track2_world_model_ood.env import (
    PhysicsWorldGenerator,
    Track2DatasetBundle,
)
from tracks.track2_world_model_ood.verifier import (
    TRACK2_ALLOWED_MODULES,
    BaselineIDMetrics,
    WorldModelOODVerifier,
)

TRACK2_NAME = "track2_world_model_ood"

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
) -> tuple[EvalReport, dict[str, EvalReport]]:
    """Evaluate a harness file on ID Hold-out and all 4 OOD suites with G3 enforcement."""
    pre_fn, post_fn = load_harness_hooks(harness_path)

    raw_id_report = verifier.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
    )
    g3_ok, g3_detail = verifier.check_id_zero_regression(raw_id_report)

    id_report = verifier.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        id_zero_regression_ok=g3_ok,
        id_zero_regression_detail=g3_detail,
    )

    ood_source = bundle.pool3_ood_holdout if use_holdout_ood else bundle.pool2_ood_backflow
    ood_reports: dict[str, EvalReport] = {}
    for key, batch in ood_source.items():
        ood_reports[key] = verifier.run_harness_on_split(
            adapter,
            batch,
            preprocess_fn=pre_fn,
            postprocess_fn=post_fn,
            id_zero_regression_ok=g3_ok,
            id_zero_regression_detail=g3_detail,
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


def _format_track2_diagnostics(
    id_report: EvalReport,
    backflow_reports: dict[str, EvalReport],
    target_keys: Sequence[str],
) -> str:
    lines = [
        f"ID Hold-out: {_summarize_report(id_report)}",
        "OOD Backflow diagnostics (only backflow pool exposed):",
    ]
    for key in target_keys:
        if key in backflow_reports:
            lines.append(f"- {key}: {_summarize_report(backflow_reports[key])}")
    return "\n".join(lines)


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
    generator = PhysicsWorldGenerator(seed=seed)
    bundle = generator.build_four_way_dataset()
    adapter = DualSubspaceJEPASADLAdapter()
    fp_initial = adapter.fit_and_freeze(
        bundle.pool0_train_backbone,
        steps=train_steps,
        seed=seed,
    )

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
    toolbox = WorkspaceToolBox(
        workspace_dir,
        auditor=auditor,
        required_hooks=["preprocess_batch", "postprocess_outputs"],
        synthetic_inputs=build_synthetic_contract_inputs(),
        protected_sample_ids=protected_ids,
        output_validator=validate_track2_contract_output,
    )
    evolver = OpenAICompatEvolver(toolbox=toolbox, model=model, client=llm_client)

    target_keys: tuple[str, ...]
    if mode == "live-obs":
        target_keys = ("obs_a", "obs_b", "obs_c")
    elif mode == "live-dyn":
        target_keys = ("dyn_ood",)
    else:
        target_keys = ("obs_a", "obs_b", "obs_c", "dyn_ood")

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

    for cycle in range(1, max_cycles + 1):
        pre_tag = f"pre-evo-{cycle}"
        git_gate.snapshot(pre_tag)

        diag = _format_track2_diagnostics(best_id, best_bf, target_keys)
        user_prompt = (
            f"Cycle {cycle}/{max_cycles} (mode={mode}). Current diagnostics:\n{diag}\n\n"
            "Inspect `harness.py`, apply deterministic outer-loop guardrail improvements without "
            "degrading ID Hold-out, and run `check_harness_contract`."
        )
        run_res = evolver.run_evolution_round(EVOLVER_SYSTEM_PROMPT, user_prompt)

        audit_res = auditor.check_contract(
            harness_path,
            required_hooks=["preprocess_batch", "postprocess_outputs"],
            synthetic_inputs=build_synthetic_contract_inputs(),
            protected_sample_ids=protected_ids,
            output_validator=validate_track2_contract_output,
        )

        if not audit_res.passed:
            git_gate.reject_and_rollback(
                pre_tag,
                f"rejected-evo-{cycle}",
                f"Audit failed: {audit_res.violations}",
            )
            accepted = False
            reason = f"Audit failed: {audit_res.violations}"
        else:
            cand_id, cand_bf = _evaluate_suite(
                verifier, adapter, bundle, harness_path, use_holdout_ood=False
            )
            cand_target_mean = float(np.mean([cand_bf[k].mean_score for k in target_keys]))
            best_target_mean = float(np.mean([best_bf[k].mean_score for k in target_keys]))
            id_decision = should_accept_candidate(cand_id, best_id)
            if id_decision.accepted and cand_target_mean > best_target_mean + 1e-4:
                git_gate.accept(f"evo-{cycle}", f"Accepted cycle {cycle}")
                best_id, best_bf = cand_id, cand_bf
                accepted = True
                reason = "Accepted with ID zero-regression and OOD backflow gain."
            else:
                reason = (
                    id_decision.reason
                    if not id_decision.accepted
                    else "No strict improvement on OOD backflow score."
                )
                git_gate.reject_and_rollback(pre_tag, f"rejected-evo-{cycle}", reason)
                accepted = False

        target_mean = float(np.mean([best_bf[k].mean_score for k in target_keys]))
        saturated = flywheel.record_cycle(
            cycle,
            train_score=target_mean,
            id_score=best_id.mean_score,
        )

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
            )

        history.append(
            {
                "cycle": cycle,
                "accepted": accepted,
                "reason": reason,
                "target_mean_score": round(target_mean, 4),
                "id_score": round(best_id.mean_score, 4),
                "saturated": saturated,
                "tokens_total": run_res.usage.total_tokens,
            }
        )
        if issued_ticket is not None:
            break

    final_id_ho, final_ood_ho = _evaluate_suite(
        verifier, adapter, bundle, harness_path, use_holdout_ood=True
    )
    summary = {
        "track": TRACK2_NAME,
        "mode": mode,
        "frozen_bit_exact": adapter.verify_frozen(fp_initial),
        "final_id_holdout": _summarize_report(final_id_ho),
        "final_ood_holdout": {k: _summarize_report(r) for k, r in final_ood_ho.items()},
        "history": history,
        "ticket_issued": issued_ticket is not None,
        "ticket": issued_ticket.to_dict() if issued_ticket is not None else None,
        "git_tags": git_gate.list_tags(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{mode}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if issued_ticket is not None:
        (output_dir / f"{mode}_escalation_ticket.json").write_text(
            issued_ticket.to_json(),
            encoding="utf-8",
        )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track 2: frozen JEPA+SADL OOD guardrail & fast-slow escalation benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "live-obs", "live-dyn", "live-all"),
        default="dry-run",
        help="Execution mode (`dry-run` requires zero API calls).",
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--max-cycles", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--model", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "dry-run":
        summary = run_dry_run(
            workspace_dir=args.workspace_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            train_steps=args.train_steps,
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
