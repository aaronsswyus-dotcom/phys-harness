# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""CLI entrypoint for Track 3 Sim-to-Real stress test (mock dry-run & cloud GPU hf-intact)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tracks.track3_sim2real_intact.adapters import (
    CheckpointNotFoundError,
    CheckpointSpec,
    DeterministicMockIntactAdapter,
    ExternalSunJEPAAdapter,
    OfficialIntactHFAdapter,
)
from tracks.track3_sim2real_intact.perturbations import Sim2RealPerturbationSuite
from tracks.track3_sim2real_intact.verifier import (
    Sim2RealBenchmarkSummary,
    evaluate_sim2real_suite,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tracks.track3_sim2real_intact.run_benchmark",
        description=(
            "Track 3 (Lane B): Official INTACT/SADL & SUN-JEPA Drop-in Sim-to-Real stress test."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "hf-intact"),
        default="mock",
        help="Model backend: 'mock' (CPU CI dry-run) or 'hf-intact' (official real checkpoint).",
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "full"),
        default="dry-run",
        help="Evaluation scale: 'dry-run' (fast local acceptance) or 'full' (extended rollout).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Local checkpoint dir or file (.safetensors/.pt/.pth/.ckpt) "
            "for --backend hf-intact."
        ),
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="DavidSunok/SADL",
        help="Hugging Face repository ID used for metadata & download guidance.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected 64-hex SHA-256 hash of the checkpoint file.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="Execution device ('cpu', 'cuda', or 'auto').",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".run_workspace_track3",
        help="Workspace directory for standardized JSON benchmark reports.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for perturbation episodes.",
    )
    parser.add_argument(
        "--latency-budget-ms",
        type=float,
        default=25.0,
        help="Production LatencyGate p95 budget in milliseconds.",
    )
    return parser


def build_adapter_from_args(args: argparse.Namespace) -> ExternalSunJEPAAdapter:
    """Instantiate requested backend strictly without silent fallback to mock weights."""
    if args.backend == "hf-intact":
        if not args.checkpoint:
            raise CheckpointNotFoundError(
                "Flag '--checkpoint <path>' is required when running '--backend hf-intact'.\n"
                "Silent fallback to mock weights is strictly forbidden.\n"
                f"Download official weights first:\n"
                f"  huggingface-cli download {args.repo_id} --local-dir ./checkpoints/sadl\n"
                "Then run:\n"
                "  python -m tracks.track3_sim2real_intact.run_benchmark "
                "--backend hf-intact --checkpoint ./checkpoints/sadl --device cuda"
            )
        spec = CheckpointSpec(
            repo_id=str(args.repo_id),
            checkpoint_path=Path(args.checkpoint),
            expected_sha256=args.expected_sha256,
            device=str(args.device),
        )
        return OfficialIntactHFAdapter(Path(args.checkpoint), spec=spec, device=str(args.device))

    if args.checkpoint is not None:
        raise ValueError(
            "Received '--checkpoint' alongside '--backend mock'. "
            "Pass '--backend hf-intact --checkpoint <path>' to evaluate real weights "
            "(silent mock fallback is forbidden)."
        )
    return DeterministicMockIntactAdapter(seed=2026, device=str(args.device))


def run_track3_benchmark(
    args: argparse.Namespace,
) -> tuple[Sim2RealBenchmarkSummary, Path]:
    """Execute Track 3 Sim-to-Real stress test and persist JSON artifacts."""
    t0 = time.perf_counter()
    adapter = build_adapter_from_args(args)
    suite = Sim2RealPerturbationSuite(seed=int(args.seed))
    num_steps = 10 if args.mode == "dry-run" else 24
    guarded_candidates = 24 if args.mode == "dry-run" else 48

    summary = evaluate_sim2real_suite(
        adapter,
        suite,
        num_steps=num_steps,
        latency_budget_ms=float(args.latency_budget_ms),
        guarded_candidates=guarded_candidates,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "backend": args.backend,
        "mode": args.mode,
        "device": str(adapter.device),
        "seed": int(args.seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        **summary.to_dict(),
    }

    report_path = out_dir / "sim2real_benchmark_report.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Persist all emitted EscalationTickets for downstream slow-loop JEPA RSI ingestion.
    all_tickets = [
        t.to_dict()
        for stats in summary.harness_results.values()
        for t in stats.escalation_tickets
    ]
    tickets_path = out_dir / "escalation_tickets.json"
    tickets_path.write_text(
        json.dumps(all_tickets, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary, report_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary, report_path = run_track3_benchmark(args)

    print(f"Track 3 Sim-to-Real Benchmark ({args.backend} / {args.mode})")
    print(f"Model ID: {summary.model_id}")
    print(f"Frozen SHA-256: {summary.weight_fingerprint_after}")
    print()
    print(summary.format_summary_table())
    print()
    print(f"Saved JSON report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
