# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 1 runner connecting phys_harness SDK to nuScenes-mini multi-sensor calibration."""

from __future__ import annotations

import argparse
import copy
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

from phys_harness.audit import HarnessAuditor
from phys_harness.evolver import OpenAICompatEvolver, WorkspaceToolBox
from phys_harness.flywheel import FlywheelController
from phys_harness.gate_git import WorkspaceGitGate, should_accept_candidate
from phys_harness.protocol import EvalReport
from tracks.track1_nuscenes_calib.data_loader import (
    NuScenesRigRecord,
    build_schema_fixture,
    load_nuscenes_mini,
)
from tracks.track1_nuscenes_calib.dataset import CalibTask, Track1Benchmark, build_track1_benchmark
from tracks.track1_nuscenes_calib.verifier import REQUIRED_OUTPUT_KEYS, NuScenesCalibVerifier

TRACK1_NAME = "track1_nuscenes_calib"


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


_INDUSTRIAL_SOLVER_PATTERNS: tuple[tuple[str, str], ...] = (
    ("cv2.solvePnPRansac", "solvePnPRansac"),
    ("cv2.solvePnP", "solvePnP("),
    ("cv2.Rodrigues", "Rodrigues"),
    ("scipy.optimize.least_squares", "least_squares"),
    ("scipy.spatial.transform.Rotation", "Rotation"),
    ("np.linalg.svd", "linalg.svd"),
)


def detect_industrial_solvers(source: str) -> list[str]:
    """Identify which industrial solver operators are referenced in a candidate harness.py."""
    found: list[str] = []
    for label, token in _INDUSTRIAL_SOLVER_PATTERNS:
        if token in source:
            found.append(label)
    return found


def _holdout_category(fault_profile: str) -> str:
    if fault_profile == "ood_type1_inverted_extrinsic_keys":
        return "ood_type1"
    if fault_profile.startswith("ood_type2_"):
        return "ood_type2"
    return "regular_unseen"


def _summarize_calib_report(tasks: Sequence[CalibTask], report: EvalReport) -> dict[str, Any]:
    reproj_vals: list[float] = []
    rot_vals: list[float] = []
    trans_vals: list[float] = []
    per_sample: list[dict[str, Any]] = []

    for task, res in zip(tasks, report.sample_results, strict=True):
        m = res.metrics
        reproj = m.get("reproj_median_px")
        rot = m.get("rot_err_deg")
        trans = m.get("trans_err_m")
        if reproj is not None and np.isfinite(reproj) and reproj < 1e5:
            reproj_vals.append(float(reproj))
        if rot is not None and np.isfinite(rot):
            rot_vals.append(float(rot))
        if trans is not None and np.isfinite(trans):
            trans_vals.append(float(trans))

        per_sample.append(
            {
                "sample_id": task.sample_id,
                "scene_name": task.scene_name,
                "camera_channel": task.camera_channel,
                "fault_profile": task.fault_profile,
                "category": _holdout_category(task.fault_profile),
                "passed": res.passed,
                "score": round(res.score, 6),
                "reproj_median_px": (
                    round(float(reproj), 4)
                    if reproj is not None and np.isfinite(reproj) and reproj < 1e5
                    else None
                ),
                "rot_err_deg": (
                    round(float(rot), 4) if rot is not None and np.isfinite(rot) else None
                ),
                "trans_err_m": (
                    round(float(trans), 5) if trans is not None and np.isfinite(trans) else None
                ),
                "failed_gates": [g.name for g in res.gate_results if not g.passed],
            }
        )

    return {
        "pass": f"{report.pass_count}/{report.total_count}",
        "pass_count": report.pass_count,
        "total_count": report.total_count,
        "mean_score": round(report.mean_score, 6),
        "mean_reproj_px": round(float(np.mean(reproj_vals)), 4) if reproj_vals else None,
        "mean_rot_deg": round(float(np.mean(rot_vals)), 4) if rot_vals else None,
        "mean_trans_m": round(float(np.mean(trans_vals)), 5) if trans_vals else None,
        "samples": per_sample,
    }


def _summarize_holdout_by_category(
    tasks: Sequence[CalibTask],
    report: EvalReport,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[tuple[CalibTask, Any]]] = {
        "regular_unseen": [],
        "ood_type1": [],
        "ood_type2": [],
    }
    for task, res in zip(tasks, report.sample_results, strict=True):
        grouped[_holdout_category(task.fault_profile)].append((task, res))

    out: dict[str, dict[str, Any]] = {}
    for cat, pairs in grouped.items():
        if not pairs:
            continue
        pass_cnt = sum(1 for _, r in pairs if r.passed)
        scores = [r.score for _, r in pairs]
        reproj = [
            float(r.metrics["reproj_median_px"])
            for _, r in pairs
            if "reproj_median_px" in r.metrics
            and np.isfinite(r.metrics["reproj_median_px"])
            and r.metrics["reproj_median_px"] < 1e5
        ]
        rots = [
            float(r.metrics["rot_err_deg"])
            for _, r in pairs
            if "rot_err_deg" in r.metrics and np.isfinite(r.metrics["rot_err_deg"])
        ]
        trans = [
            float(r.metrics["trans_err_m"])
            for _, r in pairs
            if "trans_err_m" in r.metrics and np.isfinite(r.metrics["trans_err_m"])
        ]
        out[cat] = {
            "pass": f"{pass_cnt}/{len(pairs)}",
            "pass_count": pass_cnt,
            "total_count": len(pairs),
            "mean_score": round(float(np.mean(scores)), 6),
            "mean_reproj_px": round(float(np.mean(reproj)), 4) if reproj else None,
            "mean_rot_deg": round(float(np.mean(rots)), 4) if rots else None,
            "mean_trans_m": round(float(np.mean(trans)), 5) if trans else None,
        }
    return out

TRACK1_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "collections",
        "cv2",
        "dataclasses",
        "functools",
        "itertools",
        "math",
        "numpy",
        "scipy",
        "typing",
    }
)

EVOLVER_SYSTEM_PROMPT = """You are a deterministic calibration harness engineer for phys-harness.
Your job is to edit `harness.py` so that `adapt_calibration(raw_task: dict) -> dict` recovers
accurate `lidar -> cam` extrinsics and normalized sensor metadata under noisy 3D-2D correspondences
(15%-25% strong outliers) and messy OEM configurations.

Engineering requirements:
1. Prioritize orchestrating robust industrial solvers:
   - `cv2.solvePnPRansac` / `cv2.Rodrigues` for outlier-resistant pose initialization;
   - `scipy.optimize.least_squares(..., loss="soft_l1" or "huber")` for nonlinear pose refinement;
   - `scipy.spatial.transform.Rotation` or SVD polar projection to guarantee exact SO(3) manifold.
2. Normalize OEM configuration anomalies cleanly:
   - translation units (`m` vs `mm`), timestamp units (`s` / `ms` / `us`),
   - quaternion order (`wxyz` vs `xyzw`), chained ego transforms (`lidar_to_ego`, `cam_to_ego`),
   - NaN/Inf distortion sanitization (fall back to finite zero coefficients),
   - extrinsic direction / coordinate-frame conventions when indicated by task metadata.
3. Strict rules:
   - Return keys: `R` (3x3 SO(3)), `t` (3,), `K` (3x3), `timestamp_s` (float seconds), `distortion`.
   - NEVER hardcode sample IDs, tokens, or lookup tables.
   - Always call `check_harness_contract` before finishing your edit.
"""


def make_oracle_prediction(task: CalibTask) -> dict[str, Any]:
    """Construct the exact ground-truth Oracle prediction for verifier sanity checks."""
    gt = task.ground_truth
    return {
        "R": np.asarray(gt["R"], dtype=np.float64).copy(),
        "t": np.asarray(gt["t"], dtype=np.float64).copy(),
        "K": np.asarray(gt["K"], dtype=np.float64).copy(),
        "timestamp_s": float(gt["timestamp_s"]),
        "distortion": np.asarray(gt["distortion"], dtype=np.float64).copy(),
    }


def build_synthetic_contract_input() -> dict[str, Any]:
    """Generate a lightweight synthetic input (zero real dataset I/O) for contract checks."""
    k = np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    trans = np.array([0.0, 0.0, 1.5], dtype=np.float64)

    rng = np.random.default_rng(7)
    pts_3d = np.column_stack(
        [
            rng.uniform(-4.0, 4.0, size=24),
            rng.uniform(-2.0, 2.0, size=24),
            rng.uniform(6.0, 20.0, size=24),
        ]
    )
    pts_cam = (rot @ pts_3d.T).T + trans
    proj = (k @ pts_cam.T).T
    pts_2d = proj[:, :2] / proj[:, 2:3]

    return {
        "camera_channel": "CAM_SYNTHETIC",
        "image_size": [1600, 900],
        "K": k.tolist(),
        "points_3d": pts_3d.tolist(),
        "points_2d": pts_2d.tolist(),
        "init_R": rot.tolist(),
        "init_t": trans.tolist(),
        "timestamp": 1_700_000_000_000_000,
        "timestamp_unit": "us",
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        "lidar_frame": "FLU",
        "translation_unit": "m",
    }


def validate_contract_output(_hook_name: str, output: Any) -> tuple[bool, str]:
    """Validate structure of ``adapt_calibration`` output during synthetic contract checks."""
    if not isinstance(output, dict):
        return False, f"Expected dict output, got {type(output).__name__}"
    missing = [key for key in REQUIRED_OUTPUT_KEYS if key not in output]
    if missing:
        return False, f"Missing required keys: {missing}"
    rot = np.asarray(output["R"], dtype=np.float64)
    trans = np.asarray(output["t"], dtype=np.float64).reshape(-1)
    intrinsic = np.asarray(output["K"], dtype=np.float64)
    dist = np.asarray(output["distortion"], dtype=np.float64)
    if rot.shape != (3, 3):
        return False, f"Expected R shape (3, 3), got {rot.shape}"
    if trans.shape != (3,):
        return False, f"Expected t shape (3,), got {trans.shape}"
    if intrinsic.shape != (3, 3):
        return False, f"Expected K shape (3, 3), got {intrinsic.shape}"
    if dist.ndim != 1 or dist.size < 4:
        return False, f"Expected 1D distortion with >= 4 coeffs, got shape {dist.shape}"
    return True, "ok"


def load_adapt_fn_from_file(harness_path: Path | str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Dynamically load ``adapt_calibration`` from a candidate harness.py file."""
    path = Path(harness_path).resolve()
    mod_name = f"_track1_harness_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "adapt_calibration", None)
    if fn is None or not callable(fn):
        raise AttributeError(f"'{path}' does not export callable adapt_calibration()")
    return fn


def evaluate_callable_on_tasks(
    verifier: NuScenesCalibVerifier,
    split_name: str,
    tasks: Sequence[CalibTask],
    adapt_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> EvalReport:
    """Run ``adapt_fn`` on every task (isolating exceptions per sample) and score via verifier."""
    predictions: list[Any] = []
    for task in tasks:
        try:
            pred = adapt_fn(copy.deepcopy(task.raw_task))
        except Exception as exc:  # noqa: BLE001
            pred = {"_runtime_error": f"{type(exc).__name__}: {exc}"}
        predictions.append(pred)
    return verifier.evaluate_batch(
        split_name=split_name,
        samples=tasks,
        predictions=predictions,
        sample_ids=[t.sample_id for t in tasks],
    )


def _format_failure_diagnostics(tasks: Sequence[CalibTask], report: EvalReport) -> str:
    """Summarize failed train/reflow tasks without leaking sealed hold-out details."""
    lines = [
        f"Split `{report.split_name}`: pass={report.pass_count}/{report.total_count}, "
        f"mean_score={report.mean_score:.4f}"
    ]
    for task, res in zip(tasks, report.sample_results, strict=True):
        if res.passed:
            continue
        failed_gates = [f"{g.name}({g.detail})" for g in res.gate_results if not g.passed]
        keys = sorted(task.raw_task.keys())
        lines.append(
            f"- {task.sample_id} [camera={task.camera_channel}, raw_keys={keys}, "
            f"frame={task.raw_task.get('lidar_frame')}, "
            f"t_unit={task.raw_task.get('translation_unit')}, "
            f"ts_unit={task.raw_task.get('timestamp_unit')}, "
            f"dir={task.raw_task.get('extrinsic_direction', 'lidar_to_cam')}]: "
            f"score={res.score:.4f}; failed={'; '.join(failed_gates)}"
        )
    return "\n".join(lines)


def load_benchmark_data_with_audit(
    *,
    data_root: Path | None,
    use_fixture: bool,
    fixture_dir: Path,
    seed: int,
) -> tuple[Track1Benchmark, dict[str, Any]]:
    """Load nuScenes-mini records and return both benchmark splits and data-source audit info."""
    if use_fixture:
        resolved_root = build_schema_fixture(
            fixture_dir, num_scenes=8, samples_per_scene=2, seed=seed
        )
        source_kind = "offline_schema_fixture"
    else:
        if data_root is None:
            raise ValueError("Provide --data-root or set --use-fixture.")
        resolved_root = data_root
        source_kind = "official_nuscenes_mini"

    records: list[NuScenesRigRecord] = load_nuscenes_mini(
        resolved_root, max_samples_per_scene=2, num_points=84, seed=seed
    )
    benchmark = build_track1_benchmark(records, seed=seed)

    pcd_dir = resolved_root / "samples" / "LIDAR_TOP"
    pcd_files = list(pcd_dir.glob("*.pcd.bin")) if pcd_dir.is_dir() else []
    real_pcd_records = sum(1 for r in records if r.points_source == "real_pcd_bin")
    sampled_records = sum(1 for r in records if r.points_source != "real_pcd_bin")
    unique_scenes = sorted({r.scene_token for r in records})
    unique_cameras = sorted({r.camera_channel for r in records})

    audit_info = {
        "source_kind": source_kind,
        "data_root": str(resolved_root),
        "total_rig_records": len(records),
        "unique_scene_count": len(unique_scenes),
        "unique_cameras": unique_cameras,
        "lidar_pcd_bin_files_found": len(pcd_files),
        "records_using_real_pcd_bin": real_pcd_records,
        "records_using_frustum_sampled": sampled_records,
        "uses_real_lidar_pcd": real_pcd_records > 0,
    }
    return benchmark, audit_info


def load_benchmark_data(
    *,
    data_root: Path | None,
    use_fixture: bool,
    fixture_dir: Path,
    seed: int,
) -> Track1Benchmark:
    """Load nuScenes-mini records from real data_root or offline schema-identical fixture."""
    benchmark, _ = load_benchmark_data_with_audit(
        data_root=data_root,
        use_fixture=use_fixture,
        fixture_dir=fixture_dir,
        seed=seed,
    )
    return benchmark


def run_dry_run(
    benchmark: Track1Benchmark,
    output_dir: Path,
    data_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-API dry-run: verify data split, baseline audit/scores, and Oracle upper bound."""
    verifier = NuScenesCalibVerifier()
    baseline_path = Path(__file__).resolve().parent / "baseline_harness.py"
    auditor = HarnessAuditor(allowed_modules=TRACK1_ALLOWED_MODULES)

    protected_ids = benchmark.holdout_sample_ids + benchmark.train_sample_ids
    audit_res = auditor.check_contract(
        baseline_path,
        required_hooks=["adapt_calibration"],
        synthetic_inputs={"adapt_calibration": build_synthetic_contract_input()},
        protected_sample_ids=protected_ids,
        output_validator=validate_contract_output,
    )

    baseline_fn = load_adapt_fn_from_file(baseline_path)

    baseline_train = evaluate_callable_on_tasks(
        verifier, "train", benchmark.train_tasks, baseline_fn
    )
    baseline_holdout = evaluate_callable_on_tasks(
        verifier, "holdout", benchmark.holdout_tasks, baseline_fn
    )
    baseline_ood = evaluate_callable_on_tasks(
        verifier, "ood_backflow", benchmark.ood_backflow_tasks, baseline_fn
    )

    oracle_train = verifier.evaluate_batch(
        "train",
        benchmark.train_tasks,
        [make_oracle_prediction(t) for t in benchmark.train_tasks],
        sample_ids=benchmark.train_sample_ids,
    )
    oracle_holdout = verifier.evaluate_batch(
        "holdout",
        benchmark.holdout_tasks,
        [make_oracle_prediction(t) for t in benchmark.holdout_tasks],
        sample_ids=benchmark.holdout_sample_ids,
    )
    oracle_ood = verifier.evaluate_batch(
        "ood_backflow",
        benchmark.ood_backflow_tasks,
        [make_oracle_prediction(t) for t in benchmark.ood_backflow_tasks],
        sample_ids=benchmark.ood_backflow_sample_ids,
    )

    summary = {
        "track": TRACK1_NAME,
        "mode": "dry-run",
        "data_audit": data_audit or {},
        "splits": {
            "train_count": len(benchmark.train_tasks),
            "holdout_count": len(benchmark.holdout_tasks),
            "ood_backflow_count": len(benchmark.ood_backflow_tasks),
            "train_scenes": sorted(benchmark.train_scene_tokens),
            "holdout_scenes": sorted(benchmark.holdout_scene_tokens),
            "ood_backflow_scenes": sorted(benchmark.ood_backflow_scene_tokens),
        },
        "baseline_contract_audit": audit_res.to_dict(),
        "baseline": {
            "train": {
                "pass": f"{baseline_train.pass_count}/{baseline_train.total_count}",
                "mean_score": round(baseline_train.mean_score, 6),
            },
            "holdout": {
                "pass": f"{baseline_holdout.pass_count}/{baseline_holdout.total_count}",
                "mean_score": round(baseline_holdout.mean_score, 6),
            },
            "ood_backflow": {
                "pass": f"{baseline_ood.pass_count}/{baseline_ood.total_count}",
                "mean_score": round(baseline_ood.mean_score, 6),
            },
        },
        "oracle": {
            "train": {
                "pass": f"{oracle_train.pass_count}/{oracle_train.total_count}",
                "mean_score": round(oracle_train.mean_score, 6),
            },
            "holdout": {
                "pass": f"{oracle_holdout.pass_count}/{oracle_holdout.total_count}",
                "mean_score": round(oracle_holdout.mean_score, 6),
            },
            "ood_backflow": {
                "pass": f"{oracle_ood.pass_count}/{oracle_ood.total_count}",
                "mean_score": round(oracle_ood.mean_score, 6),
            },
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "dry_run_summary.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_evolution_mode(
    benchmark: Track1Benchmark,
    *,
    mode: str,
    workspace_dir: Path,
    output_dir: Path,
    max_cycles: int,
    patience: int,
    model: str | None = None,
    llm_client: Any = None,
    data_audit: dict[str, Any] | None = None,
    post_reflow_max_cycles: int = 4,
) -> dict[str, Any]:
    """Run static or flywheel outer-loop harness evolution using phys_harness SDK."""
    load_dotenv_if_present()
    verifier = NuScenesCalibVerifier()
    auditor = HarnessAuditor(allowed_modules=TRACK1_ALLOWED_MODULES)
    protected_ids = benchmark.holdout_sample_ids + benchmark.train_sample_ids

    if workspace_dir.exists():
        shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    baseline_src = Path(__file__).resolve().parent / "baseline_harness.py"
    harness_path = workspace_dir / "harness.py"
    shutil.copyfile(baseline_src, harness_path)

    git_gate = WorkspaceGitGate(workspace_dir)
    git_gate.init_repo(baseline_tag="evo-0", message="Track 1 baseline harness")

    toolbox = WorkspaceToolBox(
        workspace_dir,
        auditor=auditor,
        required_hooks=["adapt_calibration"],
        synthetic_inputs={"adapt_calibration": build_synthetic_contract_input()},
        protected_sample_ids=protected_ids,
        output_validator=validate_contract_output,
    )
    evolver = OpenAICompatEvolver(
        toolbox=toolbox,
        model=model,
        client=llm_client,
        max_turns=8,
    )
    flywheel = FlywheelController(
        track_name=TRACK1_NAME,
        sealed_holdout_ids=benchmark.holdout_sample_ids,
        patience=patience,
    )

    active_train_tasks: list[CalibTask] = list(benchmark.train_tasks)
    reflow_injected = False
    post_reflow_cycles_run = 0

    best_fn = load_adapt_fn_from_file(harness_path)
    baseline_train = evaluate_callable_on_tasks(verifier, "train", active_train_tasks, best_fn)
    baseline_holdout = evaluate_callable_on_tasks(
        verifier, "holdout", benchmark.holdout_tasks, best_fn
    )
    best_train = baseline_train
    best_holdout = baseline_holdout

    history: list[dict[str, Any]] = []
    total_in_tokens = 0
    total_out_tokens = 0
    total_reasoning_tokens = 0
    total_elapsed_s = 0.0
    last_feedback = ""

    cycle_budget = max_cycles + (post_reflow_max_cycles if mode == "flywheel" else 0)
    for cycle in range(1, cycle_budget + 1):
        if not reflow_injected and cycle > max_cycles:
            break
        if reflow_injected and post_reflow_cycles_run >= post_reflow_max_cycles:
            break

        t0 = time.perf_counter()
        pre_tag = f"pre-evo-{cycle}"
        git_gate.snapshot(pre_tag)

        diagnostics = _format_failure_diagnostics(active_train_tasks, best_train)
        feedback_block = f"\nPrevious cycle outcome: {last_feedback}\n" if last_feedback else ""
        phase_label = "post_reflow" if reflow_injected else "pre_reflow"
        user_prompt = (
            f"Cycle {cycle} (mode={mode}, phase={phase_label}).{feedback_block}\n"
            f"Current diagnostics on active training tasks:\n{diagnostics}\n\n"
            "Inspect `harness.py`, upgrade it to fix all failing hard gates using robust "
            "industrial solvers (`cv2.solvePnPRansac`, `cv2.Rodrigues`, "
            "`scipy.optimize.least_squares(..., loss='soft_l1')`, "
            "`scipy.spatial.transform.Rotation`), normalize all OEM units/frames/directions "
            "indicated in metadata, and call `check_harness_contract` before finishing."
        )
        run_res = evolver.run_evolution_round(EVOLVER_SYSTEM_PROMPT, user_prompt)

        audit_res = auditor.check_contract(
            harness_path,
            required_hooks=["adapt_calibration"],
            synthetic_inputs={"adapt_calibration": build_synthetic_contract_input()},
            protected_sample_ids=protected_ids,
            output_validator=validate_contract_output,
        )

        git_tag = f"rejected-evo-{cycle}"
        if not audit_res.passed:
            decision_reason = f"Audit failed: {audit_res.violations}"
            git_gate.reject_and_rollback(
                pre_tag=pre_tag,
                reject_tag=git_tag,
                reason=decision_reason,
            )
            accepted = False
        else:
            try:
                cand_fn = load_adapt_fn_from_file(harness_path)
                cand_train = evaluate_callable_on_tasks(
                    verifier, "train", active_train_tasks, cand_fn
                )
                cand_holdout = evaluate_callable_on_tasks(
                    verifier, "holdout", benchmark.holdout_tasks, cand_fn
                )
            except Exception as exc:  # noqa: BLE001
                decision_reason = f"Runtime evaluation error: {type(exc).__name__}: {exc}"
                git_gate.reject_and_rollback(
                    pre_tag=pre_tag,
                    reject_tag=git_tag,
                    reason=decision_reason,
                )
                accepted = False
            else:
                decision = should_accept_candidate(
                    candidate_id_report=cand_train,
                    best_id_report=best_train,
                    require_strict_improvement=True,
                )
                accepted = decision.accepted
                decision_reason = decision.reason
                if accepted:
                    git_tag = f"evo-{cycle}"
                    git_gate.accept(git_tag, f"Accepted cycle {cycle}: {decision.reason}")
                    best_train = cand_train
                    best_holdout = cand_holdout
                else:
                    git_gate.reject_and_rollback(
                        pre_tag=pre_tag,
                        reject_tag=git_tag,
                        reason=decision.reason,
                    )

        last_feedback = decision_reason
        if reflow_injected:
            post_reflow_cycles_run += 1

        saturated = flywheel.record_cycle(
            cycle,
            train_score=best_train.mean_score,
            id_score=best_holdout.mean_score,
        )
        # Also treat 100% pass on active training split with high score (>= 0.985) + 1 stagnant
        # round or patience stagnant rounds as saturated.
        elapsed_s = round(time.perf_counter() - t0, 3)
        total_elapsed_s += elapsed_s
        total_in_tokens += run_res.usage.prompt_tokens
        total_out_tokens += run_res.usage.completion_tokens
        total_reasoning_tokens += run_res.usage.reasoning_tokens
        current_source = harness_path.read_text(encoding="utf-8")

        history.append(
            {
                "cycle": cycle,
                "phase": phase_label,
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
                "reason": decision_reason,
                "train_pass": f"{best_train.pass_count}/{best_train.total_count}",
                "train_score": round(best_train.mean_score, 6),
                "holdout_pass": f"{best_holdout.pass_count}/{best_holdout.total_count}",
                "holdout_score": round(best_holdout.mean_score, 6),
                "holdout_by_category": _summarize_holdout_by_category(
                    benchmark.holdout_tasks, best_holdout
                ),
                "detected_solvers": detect_industrial_solvers(current_source),
                "saturated": saturated,
                "reflow_injected": reflow_injected,
            }
        )

        if mode == "static" and saturated:
            break

        if mode == "flywheel" and not reflow_injected and (saturated or cycle >= max_cycles):
            flywheel.add_reflow_samples(benchmark.ood_backflow_sample_ids)
            active_train_tasks = list(benchmark.train_tasks) + list(benchmark.ood_backflow_tasks)
            reflow_injected = True
            cur_fn = load_adapt_fn_from_file(harness_path)
            best_train = evaluate_callable_on_tasks(verifier, "train", active_train_tasks, cur_fn)
            # Reset saturation tracker for post-reflow phase while preserving sealed holdout guard.
            flywheel = FlywheelController(
                track_name=TRACK1_NAME,
                sealed_holdout_ids=benchmark.holdout_sample_ids,
                patience=patience,
            )
            flywheel.add_reflow_samples(benchmark.ood_backflow_sample_ids)
            last_feedback = (
                "Static phase saturated. OOD Backflow Pool injected (zero Hold-out leakage); "
                "diagnose and fix new OOD failures without regressing existing tasks."
            )
        elif mode == "flywheel" and reflow_injected and saturated:
            break

    final_source = harness_path.read_text(encoding="utf-8")
    summary = {
        "track": TRACK1_NAME,
        "mode": mode,
        "model": evolver.model,
        "data_audit": data_audit or {},
        "splits": {
            "train_count": len(benchmark.train_tasks),
            "holdout_count": len(benchmark.holdout_tasks),
            "ood_backflow_count": len(benchmark.ood_backflow_tasks),
            "train_scenes": sorted(benchmark.train_scene_tokens),
            "holdout_scenes": sorted(benchmark.holdout_scene_tokens),
            "ood_backflow_scenes": sorted(benchmark.ood_backflow_scene_tokens),
        },
        "reflow_injected": reflow_injected,
        "tokens": {
            "input_tokens": total_in_tokens,
            "output_tokens": total_out_tokens,
            "reasoning_tokens": total_reasoning_tokens,
            "total_tokens": total_in_tokens + total_out_tokens,
        },
        "total_elapsed_seconds": round(total_elapsed_s, 3),
        "baseline_train": _summarize_calib_report(benchmark.train_tasks, baseline_train),
        "baseline_holdout": _summarize_calib_report(benchmark.holdout_tasks, baseline_holdout),
        "baseline_holdout_by_category": _summarize_holdout_by_category(
            benchmark.holdout_tasks, baseline_holdout
        ),
        "final_train": _summarize_calib_report(active_train_tasks, best_train),
        "final_holdout": _summarize_calib_report(benchmark.holdout_tasks, best_holdout),
        "final_holdout_by_category": _summarize_holdout_by_category(
            benchmark.holdout_tasks, best_holdout
        ),
        "detected_solvers": detect_industrial_solvers(final_source),
        "history": history,
        "git_tags": git_gate.list_tags(),
        "final_harness_source": final_source,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{mode}_summary.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track 1: nuScenes-mini multi-sensor calibration benchmark runner."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/nuscenes_mini"),
        help="Path to official nuScenes v1.0-mini root directory.",
    )
    parser.add_argument(
        "--use-fixture",
        action="store_true",
        help="Use schema-identical offline fixture instead of external nuScenes files.",
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "static", "flywheel", "both"),
        default="dry-run",
        help="Execution mode (dry-run requires zero API calls; both runs static + flywheel).",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=Path(".run_workspace_track1/repo"),
        help="Isolated workspace directory for outer-loop harness evolution.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".run_workspace_track1/results"),
        help="Directory to archive JSON summaries (ignored by Git).",
    )
    parser.add_argument("--max-cycles", type=int, default=5)
    parser.add_argument("--post-reflow-max-cycles", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv_if_present()
    args = build_arg_parser().parse_args(argv)
    fixture_dir = args.output_dir.parent / "fixture"
    benchmark, data_audit = load_benchmark_data_with_audit(
        data_root=args.data_root,
        use_fixture=args.use_fixture,
        fixture_dir=fixture_dir,
        seed=args.seed,
    )

    if args.mode == "dry-run":
        summary = run_dry_run(benchmark, args.output_dir, data_audit=data_audit)
    elif args.mode == "both":
        static_res = run_evolution_mode(
            benchmark,
            mode="static",
            workspace_dir=args.workspace_dir / "static",
            output_dir=args.output_dir,
            max_cycles=args.max_cycles,
            patience=args.patience,
            model=args.model,
            data_audit=data_audit,
            post_reflow_max_cycles=args.post_reflow_max_cycles,
        )
        flywheel_res = run_evolution_mode(
            benchmark,
            mode="flywheel",
            workspace_dir=args.workspace_dir / "flywheel",
            output_dir=args.output_dir,
            max_cycles=args.max_cycles,
            patience=args.patience,
            model=args.model,
            data_audit=data_audit,
            post_reflow_max_cycles=args.post_reflow_max_cycles,
        )
        total_in = static_res["tokens"]["input_tokens"] + flywheel_res["tokens"]["input_tokens"]
        total_out = (
            static_res["tokens"]["output_tokens"] + flywheel_res["tokens"]["output_tokens"]
        )
        total_reasoning = static_res["tokens"].get("reasoning_tokens", 0) + flywheel_res[
            "tokens"
        ].get("reasoning_tokens", 0)
        summary = {
            "track": TRACK1_NAME,
            "mode": "both",
            "model": static_res["model"],
            "data_audit": data_audit,
            "splits": static_res["splits"],
            "tokens_total": {
                "input_tokens": total_in,
                "output_tokens": total_out,
                "reasoning_tokens": total_reasoning,
                "total_tokens": total_in + total_out,
            },
            "total_elapsed_seconds": round(
                static_res["total_elapsed_seconds"] + flywheel_res["total_elapsed_seconds"], 3
            ),
            "static": static_res,
            "flywheel": flywheel_res,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "both_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        summary = run_evolution_mode(
            benchmark,
            mode=args.mode,
            workspace_dir=args.workspace_dir,
            output_dir=args.output_dir,
            max_cycles=args.max_cycles,
            patience=args.patience,
            model=args.model,
            data_audit=data_audit,
            post_reflow_max_cycles=args.post_reflow_max_cycles,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
