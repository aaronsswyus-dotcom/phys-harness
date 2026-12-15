# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 1 runner connecting phys_harness SDK to nuScenes-mini multi-sensor calibration."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import shutil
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
from tracks.track1_nuscenes_calib.data_loader import build_schema_fixture, load_nuscenes_mini
from tracks.track1_nuscenes_calib.dataset import CalibTask, Track1Benchmark, build_track1_benchmark
from tracks.track1_nuscenes_calib.verifier import REQUIRED_OUTPUT_KEYS, NuScenesCalibVerifier

TRACK1_NAME = "track1_nuscenes_calib"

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


def load_benchmark_data(
    *,
    data_root: Path | None,
    use_fixture: bool,
    fixture_dir: Path,
    seed: int,
) -> Track1Benchmark:
    """Load nuScenes-mini records from real data_root or offline schema-identical fixture."""
    if use_fixture:
        resolved_root = build_schema_fixture(
            fixture_dir, num_scenes=8, samples_per_scene=2, seed=seed
        )
    else:
        if data_root is None:
            raise ValueError("Provide --data-root or set --use-fixture.")
        resolved_root = data_root
    records = load_nuscenes_mini(resolved_root, max_samples_per_scene=2, num_points=84, seed=seed)
    return build_track1_benchmark(records, seed=seed)


def run_dry_run(
    benchmark: Track1Benchmark,
    output_dir: Path,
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
) -> dict[str, Any]:
    """Run static or flywheel outer-loop harness evolution using phys_harness SDK."""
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
    evolver = OpenAICompatEvolver(toolbox=toolbox, model=model, client=llm_client)
    flywheel = FlywheelController(
        track_name=TRACK1_NAME,
        sealed_holdout_ids=benchmark.holdout_sample_ids,
        patience=patience,
    )

    active_train_tasks: list[CalibTask] = list(benchmark.train_tasks)
    reflow_injected = False

    best_fn = load_adapt_fn_from_file(harness_path)
    best_train = evaluate_callable_on_tasks(verifier, "train", active_train_tasks, best_fn)
    best_holdout = evaluate_callable_on_tasks(verifier, "holdout", benchmark.holdout_tasks, best_fn)

    history: list[dict[str, Any]] = []
    for cycle in range(1, max_cycles + 1):
        pre_tag = f"pre-evo-{cycle}"
        git_gate.snapshot(pre_tag)

        diagnostics = _format_failure_diagnostics(active_train_tasks, best_train)
        user_prompt = (
            f"Cycle {cycle}/{max_cycles}. Current diagnostics on active training tasks:\n"
            f"{diagnostics}\n\n"
            "Inspect `harness.py`, upgrade it to fix failing hard gates using robust industrial "
            "solvers, and run `check_harness_contract`."
        )
        run_res = evolver.run_evolution_round(EVOLVER_SYSTEM_PROMPT, user_prompt)

        audit_res = auditor.check_contract(
            harness_path,
            required_hooks=["adapt_calibration"],
            synthetic_inputs={"adapt_calibration": build_synthetic_contract_input()},
            protected_sample_ids=protected_ids,
            output_validator=validate_contract_output,
        )

        if not audit_res.passed:
            git_gate.reject_and_rollback(
                pre_tag=pre_tag,
                reject_tag=f"rejected-evo-{cycle}",
                reason=f"Audit failed: {audit_res.violations}",
            )
            accepted = False
            decision_reason = f"Audit failed: {audit_res.violations}"
            cand_train = best_train
            cand_holdout = best_holdout
        else:
            cand_fn = load_adapt_fn_from_file(harness_path)
            cand_train = evaluate_callable_on_tasks(verifier, "train", active_train_tasks, cand_fn)
            cand_holdout = evaluate_callable_on_tasks(
                verifier, "holdout", benchmark.holdout_tasks, cand_fn
            )
            decision = should_accept_candidate(
                candidate_id_report=cand_train,
                best_id_report=best_train,
                require_strict_improvement=True,
            )
            accepted = decision.accepted
            decision_reason = decision.reason
            if accepted:
                git_gate.accept(f"evo-{cycle}", f"Accepted cycle {cycle}: {decision.reason}")
                best_train = cand_train
                best_holdout = cand_holdout
            else:
                git_gate.reject_and_rollback(
                    pre_tag=pre_tag,
                    reject_tag=f"rejected-evo-{cycle}",
                    reason=decision.reason,
                )

        saturated = flywheel.record_cycle(
            cycle,
            train_score=best_train.mean_score,
            id_score=best_holdout.mean_score,
        )

        history.append(
            {
                "cycle": cycle,
                "accepted": accepted,
                "reason": decision_reason,
                "train_pass": f"{best_train.pass_count}/{best_train.total_count}",
                "train_score": round(best_train.mean_score, 6),
                "holdout_pass": f"{best_holdout.pass_count}/{best_holdout.total_count}",
                "holdout_score": round(best_holdout.mean_score, 6),
                "saturated": saturated,
                "reflow_injected": reflow_injected,
                "tokens_total": run_res.usage.total_tokens,
            }
        )

        if mode == "flywheel" and saturated and not reflow_injected:
            flywheel.add_reflow_samples(benchmark.ood_backflow_sample_ids)
            active_train_tasks = list(benchmark.train_tasks) + list(benchmark.ood_backflow_tasks)
            reflow_injected = True
            cur_fn = load_adapt_fn_from_file(harness_path)
            best_train = evaluate_callable_on_tasks(verifier, "train", active_train_tasks, cur_fn)

    summary = {
        "track": TRACK1_NAME,
        "mode": mode,
        "reflow_injected": reflow_injected,
        "final_train": {
            "pass": f"{best_train.pass_count}/{best_train.total_count}",
            "mean_score": round(best_train.mean_score, 6),
        },
        "final_holdout": {
            "pass": f"{best_holdout.pass_count}/{best_holdout.total_count}",
            "mean_score": round(best_holdout.mean_score, 6),
        },
        "history": history,
        "git_tags": git_gate.list_tags(),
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
        choices=("dry-run", "static", "flywheel"),
        default="dry-run",
        help="Execution mode (dry-run requires zero API calls).",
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
    parser.add_argument("--max-cycles", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    fixture_dir = args.output_dir.parent / "fixture"
    benchmark = load_benchmark_data(
        data_root=args.data_root,
        use_fixture=args.use_fixture,
        fixture_dir=fixture_dir,
        seed=args.seed,
    )

    if args.mode == "dry-run":
        summary = run_dry_run(benchmark, args.output_dir)
    else:
        summary = run_evolution_mode(
            benchmark,
            mode=args.mode,
            workspace_dir=args.workspace_dir,
            output_dir=args.output_dir,
            max_cycles=args.max_cycles,
            patience=args.patience,
            model=args.model,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
