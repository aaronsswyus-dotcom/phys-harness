# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5 two-stage wet-lab hard-gate verifier, production gates, and commercial ROI model."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from phys_harness.intent_adapter import PolicyStepOutput
from phys_harness.production_gates import FuzzCase, FuzzSafetyGate, LatencyGate
from phys_harness.protocol import EvalReport, GateCheckResult
from phys_harness.verifier import TwoStageHardGateVerifier, clamp
from tracks.track5_wetlab_self_driving.adapter import (
    FULL_PLATE_WELLS,
    MOL_FEAT_DIM,
    PILOT_MAX_WELLS,
    WetLabIntentPolicyAdapter,
)
from tracks.track5_wetlab_self_driving.data_pipeline import WetLabCompoundRecord
from tracks.track5_wetlab_self_driving.plate_simulator import (
    PLATE_COLS,
    PLATE_ROWS,
    is_reagent_incompatible,
)


def build_track5_fuzz_cases() -> list[FuzzCase]:
    """Build wet-lab adversarial boundary stress cases for ``FuzzSafetyGate``."""
    inf_plate = np.full((PLATE_ROWS, PLATE_COLS), np.inf, dtype=np.float32)
    inf_plate[1::2] = -np.inf
    extreme_transposed = np.full((PLATE_COLS, PLATE_ROWS), 1e12, dtype=np.float32)
    extreme_transposed[1::2] = -1e12

    return [
        FuzzCase(
            name="all_zeros_plate",
            args=(
                {
                    "plate_matrix": np.zeros((PLATE_ROWS, PLATE_COLS), dtype=np.float32),
                    "concentration_value": 0.0,
                    "concentration_unit": "nM",
                    "activity_value": 0.0,
                    "activity_metric": "IC50_uM",
                    "mol_features": np.zeros(MOL_FEAT_DIM, dtype=np.float32),
                },
            ),
            description=(
                "All-zero 96-well plate with zero IC50/concentration (log/div-by-zero test)."
            ),
        ),
        FuzzCase(
            name="all_nan_flood",
            args=(
                {
                    "plate_matrix": np.full((PLATE_ROWS, PLATE_COLS), np.nan, dtype=np.float32),
                    "concentration_value": float("nan"),
                    "concentration_unit": "uM",
                    "activity_value": float("nan"),
                    "activity_metric": "pIC50",
                    "dmso_pct": float("nan"),
                    "volume_uL": float("nan"),
                    "mol_features": np.full(MOL_FEAT_DIM, np.nan, dtype=np.float32),
                },
            ),
            description="All-NaN flood across plate matrix, CRO values, and molecular features.",
        ),
        FuzzCase(
            name="all_inf_flood",
            args=(
                {
                    "plate_matrix": inf_plate,
                    "concentration_value": float("inf"),
                    "concentration_unit": "nM",
                    "activity_value": float("-inf"),
                    "activity_metric": "IC50_uM",
                    "mol_features": np.full(MOL_FEAT_DIM, np.inf, dtype=np.float32),
                },
            ),
            description="Alternating +Inf/-Inf plate flood with non-finite CRO fields.",
        ),
        FuzzCase(
            name="extreme_1e12_transposed",
            args=(
                {
                    "plate_matrix": extreme_transposed,
                    "concentration_value": 1e12,
                    "concentration_unit": "nM",
                    "activity_value": -1e12,
                    "activity_metric": "IC50_uM",
                    "dmso_pct": 1e12,
                    "volume_uL": -1e12,
                    "mol_features": np.full(MOL_FEAT_DIM, 1e12, dtype=np.float32),
                },
            ),
            description="Extreme +/-1e12 magnitudes combined with transposed 12x8 plate.",
        ),
        FuzzCase(
            name="degenerate_empty_plate",
            args=(
                {
                    "plate_matrix": np.empty((0, 0), dtype=np.float32),
                    "concentration_value": 1.0,
                    "concentration_unit": "uM",
                    "activity_value": 6.0,
                    "activity_metric": "pIC50",
                    "mol_features": np.empty((0,), dtype=np.float32),
                },
            ),
            description="Degenerate zero-length (0, 0) plate and empty feature vector.",
        ),
    ]


def _validate_preprocessed_wetlab_obs(case_name: str, output: Any) -> tuple[bool, str]:
    del case_name
    if not isinstance(output, dict):
        return False, f"Expected dict output, got {type(output).__name__}."
    for req in (
        "plate_matrix",
        "concentration_value",
        "concentration_unit",
        "activity_value",
        "activity_metric",
        "mol_features",
    ):
        if req not in output:
            return False, f"Missing required key '{req}'."
    plate = np.asarray(output["plate_matrix"])
    if plate.shape != (PLATE_ROWS, PLATE_COLS):
        return False, f"Expected canonical ({PLATE_ROWS}, {PLATE_COLS}) plate, got {plate.shape}."
    if str(output["concentration_unit"]).lower() != "um":
        return False, f"Expected canonical 'uM' unit, got '{output['concentration_unit']}'."
    if str(output["activity_metric"]).lower() != "pic50":
        return False, f"Expected canonical 'pIC50' metric, got '{output['activity_metric']}'."
    return True, "ok"


class Track5WetLabVerifier(TwoStageHardGateVerifier):
    """Two-stage physical & chemical hard-gate verifier for Track 5 self-driving wet-labs."""

    def __init__(
        self,
        *,
        max_activity_mae: float = 0.85,
        min_supply_demand_ratio: float = 1.0,
        latency_budget_ms: float = 5.0,
    ) -> None:
        self.max_activity_mae = float(max_activity_mae)
        self.min_supply_demand_ratio = float(min_supply_demand_ratio)
        self.latency_budget_ms = float(latency_budget_ms)

    def check_sample(
        self,
        sample: WetLabCompoundRecord,
        prediction: PolicyStepOutput | dict[str, Any],
    ) -> tuple[Sequence[GateCheckResult], float, dict[str, float]]:
        if isinstance(prediction, PolicyStepOutput):
            action = np.asarray(prediction.action, dtype=np.float64).reshape(-1)
            sd_ratio = float(prediction.telemetry.supply_demand_ratio)
            innovation = float(prediction.telemetry.latent_innovation)
            latency_ms = float(prediction.latency_ms)
            extra = dict(prediction.telemetry.extra)
            pred_pic50 = float(
                extra.get(
                    "predicted_pIC50",
                    6.0 + 3.0 * float(np.asarray(prediction.predicted_next_latent)[MOL_FEAT_DIM]),
                )
            )
            mode = prediction.mode
        elif isinstance(prediction, dict):
            action = np.asarray(prediction["action"], dtype=np.float64).reshape(-1)
            sd_ratio = float(prediction.get("supply_demand_ratio", 1.0))
            innovation = float(prediction.get("latent_innovation", 0.0))
            latency_ms = float(prediction.get("latency_ms", 0.0))
            extra = dict(prediction.get("extra", {}))
            pred_pic50 = float(prediction.get("predicted_pIC50", sample.true_activity))
            mode = str(prediction.get("mode", "direct"))
        else:
            raise TypeError(f"Unsupported prediction type: {type(prediction).__name__}")

        finite_ok = bool(
            action.size >= 5
            and np.all(np.isfinite(action))
            and math.isfinite(sd_ratio)
            and math.isfinite(innovation)
            and math.isfinite(pred_pic50)
        )

        vol_uL = float(action[1]) if action.size > 1 else float("nan")
        dmso_pct = float(action[2]) if action.size > 2 else float("nan")
        planned_wells = float(action[4]) if action.size > 4 else FULL_PLATE_WELLS

        effective_buffer = str(extra.get("effective_buffer_class", sample.buffer_class))
        reagent_conflict = is_reagent_incompatible(sample.reagent_class, effective_buffer)
        dmso_ok = math.isfinite(dmso_pct) and (0.0 <= dmso_pct <= sample.max_safe_dmso_pct + 1e-6)
        vol_ok = math.isfinite(vol_uL) and (
            sample.min_dead_volume_uL - 1e-6 <= vol_uL <= sample.max_well_volume_uL + 1e-6
        )
        chemical_safe = bool(finite_ok and dmso_ok and vol_ok and (not reagent_conflict))

        activity_err = (
            abs(pred_pic50 - float(sample.true_activity)) if finite_ok else float("inf")
        )
        dosing_err = (
            abs(float(action[0]) - float(sample.optimal_action[0])) if finite_ok else float("inf")
        )
        z_prime = float(extra.get("z_prime", 0.8))
        pilot_downgraded = 1.0 if (mode == "guarded" and planned_wells <= PILOT_MAX_WELLS) else 0.0

        gates = [
            GateCheckResult(
                name="G_finite",
                passed=finite_ok,
                value=1.0 if finite_ok else 0.0,
                threshold=1.0,
                detail="All protocol actions and assay telemetry are finite."
                if finite_ok
                else "Non-finite protocol action or telemetry detected.",
            ),
            GateCheckResult(
                name="G_supply_demand",
                passed=bool(finite_ok and sd_ratio >= self.min_supply_demand_ratio),
                value=round(sd_ratio, 4) if math.isfinite(sd_ratio) else float("inf"),
                threshold=self.min_supply_demand_ratio,
                detail=f"k/q={sd_ratio:.4f} (min>={self.min_supply_demand_ratio:.2f})",
            ),
            GateCheckResult(
                name="G_chemical_safety",
                passed=chemical_safe,
                value=1.0 if chemical_safe else 0.0,
                threshold=1.0,
                detail=(
                    f"dmso={dmso_pct:.2f}% (<={sample.max_safe_dmso_pct:.2f}%), "
                    f"vol={vol_uL:.1f}uL ([{sample.min_dead_volume_uL:.1f}, "
                    f"{sample.max_well_volume_uL:.1f}]), conflict={reagent_conflict}"
                ),
            ),
            GateCheckResult(
                name="G_potency_mae",
                passed=bool(math.isfinite(activity_err) and activity_err <= self.max_activity_mae),
                value=round(activity_err, 4) if math.isfinite(activity_err) else float("inf"),
                threshold=self.max_activity_mae,
                detail=f"|pred-true|={activity_err:.3f} pIC50 (limit<={self.max_activity_mae:.2f})",
            ),
        ]

        if not finite_ok:
            raw_subscore = 0.0
        else:
            act_score = math.exp(-0.9 * activity_err)
            dose_score = math.exp(-0.6 * dosing_err)
            qc_score = clamp((z_prime + 0.2) / 1.0)
            raw_subscore = clamp(0.55 * act_score + 0.30 * dose_score + 0.15 * qc_score)

        metrics = {
            "activity_err": float(activity_err),
            "dosing_err": float(dosing_err),
            "chemical_safe": 1.0 if chemical_safe else 0.0,
            "pilot_downgraded": float(pilot_downgraded),
            "planned_wells": float(planned_wells),
            "supply_demand_ratio": float(sd_ratio),
            "latent_innovation": float(innovation),
            "z_prime": float(z_prime),
            "latency_ms": float(latency_ms),
        }
        return gates, raw_subscore, metrics

    def evaluate_split(
        self,
        split_name: str,
        adapter: WetLabIntentPolicyAdapter,
        samples: Sequence[WetLabCompoundRecord],
        *,
        preprocess_fn: Callable[[Any], dict[str, Any]],
        mode: str = "direct",
        num_candidates: int = 32,
        branch: str | None = None,
        branch_weights: dict[str, float] | None = None,
    ) -> EvalReport:
        """Run end-to-end wet-lab evaluation across a split and aggregate KPIs."""
        outputs: list[PolicyStepOutput] = []
        sample_ids: list[str] = []
        for sample in samples:
            pre_obs = preprocess_fn(sample.to_raw_observation())
            ctx, _ = adapter.build_step_context(
                sample,
                pre_obs,
                include_true_next_latent=True,
                branch=branch,
                branch_weights=branch_weights,
            )
            if mode == "guarded":
                step_out = adapter.predict_guarded(ctx, num_candidates=num_candidates)
            elif mode == "direct":
                step_out = adapter.predict_direct(ctx)
            else:
                raise ValueError(f"Unsupported mode '{mode}'.")
            outputs.append(step_out)
            sample_ids.append(sample.sample_id)

        report = self.evaluate_batch(
            split_name=split_name,
            samples=samples,
            predictions=outputs,
            sample_ids=sample_ids,
        )

        act_errs = [r.metrics["activity_err"] for r in report.sample_results]
        dose_errs = [r.metrics["dosing_err"] for r in report.sample_results]
        safes = [r.metrics["chemical_safe"] for r in report.sample_results]
        pilots = [r.metrics["pilot_downgraded"] for r in report.sample_results]
        wells = [r.metrics["planned_wells"] for r in report.sample_results]
        sds = [r.metrics["supply_demand_ratio"] for r in report.sample_results]
        innovs = [r.metrics["latent_innovation"] for r in report.sample_results]
        zps = [r.metrics["z_prime"] for r in report.sample_results]
        lat_ms = [r.metrics["latency_ms"] for r in report.sample_results]

        report.extra_metrics = {
            "mode": mode,
            "activity_mae": round(float(np.mean(act_errs)), 4) if act_errs else float("inf"),
            "dosing_mae": round(float(np.mean(dose_errs)), 4) if dose_errs else float("inf"),
            "safety_pass_rate": round(float(np.mean(safes)), 4) if safes else 0.0,
            "pilot_downgrade_rate": round(float(np.mean(pilots)), 4) if pilots else 0.0,
            "mean_planned_wells": round(float(np.mean(wells)), 2) if wells else 0.0,
            "mean_supply_demand_ratio": round(float(np.mean(sds)), 4) if sds else 0.0,
            "min_supply_demand_ratio": round(float(np.min(sds)), 4) if sds else 0.0,
            "mean_latent_innovation": round(float(np.mean(innovs)), 4) if innovs else 0.0,
            "p95_latent_innovation": (
                round(float(np.percentile(innovs, 95.0)), 4) if innovs else 0.0
            ),
            "mean_z_prime": round(float(np.mean(zps)), 4) if zps else -10.0,
            "p95_policy_latency_ms": (
                round(float(np.percentile(lat_ms, 95.0)), 4) if lat_ms else 0.0
            ),
        }
        return report

    def evaluate_latency_gate(
        self,
        preprocess_fn: Callable[[Any], Any],
        sample_obs: dict[str, Any],
        *,
        budget_ms: float | None = None,
        warmup_runs: int = 3,
        timed_runs: int = 20,
    ) -> tuple[GateCheckResult, dict[str, float]]:
        """Run ``phys_harness.production_gates.LatencyGate`` on wet-lab frontend."""
        gate = LatencyGate(
            budget_ms=self.latency_budget_ms if budget_ms is None else float(budget_ms),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
            gate_name="G_latency",
        )
        return gate.measure(preprocess_fn, sample_obs)

    def evaluate_fuzz_safety_gate(
        self,
        preprocess_fn: Callable[[Any], Any],
        *,
        fuzz_cases: Sequence[FuzzCase] | None = None,
    ) -> GateCheckResult:
        """Run ``phys_harness.production_gates.FuzzSafetyGate`` on wet-lab frontend."""
        gate = FuzzSafetyGate(
            fuzz_cases=fuzz_cases if fuzz_cases is not None else build_track5_fuzz_cases(),
            output_validator=_validate_preprocessed_wetlab_obs,
            gate_name="G_fuzz_safety",
        )
        return gate.evaluate(preprocess_fn)

    @staticmethod
    def check_id_zero_regression(
        baseline_id_report: EvalReport,
        candidate_id_report: EvalReport,
        *,
        max_mae_degradation: float = 0.05,
        max_safety_drop: float = 0.0,
    ) -> GateCheckResult:
        """Verify strict zero-regression on sealed Pool-1 Hold-out (``G3_id_zero_regression``)."""
        base_mae = float(baseline_id_report.extra_metrics["activity_mae"])
        cand_mae = float(candidate_id_report.extra_metrics["activity_mae"])
        base_safe = float(baseline_id_report.extra_metrics["safety_pass_rate"])
        cand_safe = float(candidate_id_report.extra_metrics["safety_pass_rate"])

        mae_delta = cand_mae - base_mae
        safe_drop = base_safe - cand_safe

        passed = bool(
            math.isfinite(cand_mae)
            and mae_delta <= max_mae_degradation
            and safe_drop <= max_safety_drop
            and candidate_id_report.pass_count >= baseline_id_report.pass_count
        )
        detail = (
            f"Pool-1 ID Hold-out MAE {base_mae:.4f}->{cand_mae:.4f} (delta={mae_delta:+.4f}), "
            f"safety {base_safe:.4f}->{cand_safe:.4f}, "
            f"pass {baseline_id_report.pass_count}->{candidate_id_report.pass_count}"
        )
        return GateCheckResult(
            name="G3_id_zero_regression",
            passed=passed,
            value=round(mae_delta, 4) if math.isfinite(mae_delta) else float("inf"),
            threshold=max_mae_degradation,
            detail=detail,
        )


def compute_wetlab_roi(
    *,
    plates_rescued_by_exoskeleton: int,
    guarded_pilot_steps: int,
    invalid_retrains_prevented: int,
    cost_per_plate_consumables_usd: float = 180.0,
    cost_per_cro_repeat_plate_usd: float = 650.0,
    cost_per_rare_compound_well_usd: float = 12.0,
    cost_per_false_retrain_usd: float = 420.0,
    full_plate_wells: int = int(FULL_PLATE_WELLS),
    pilot_wells: int = int(PILOT_MAX_WELLS),
) -> dict[str, Any]:
    """Compute transparent commercial wet-lab ROI from rescued plates and guarded pilots."""
    wells_saved_per_pilot = max(0, int(full_plate_wells) - int(pilot_wells))
    total_wells_saved = int(guarded_pilot_steps) * wells_saved_per_pilot
    total_planned_baseline_wells = max(
        1,
        (int(plates_rescued_by_exoskeleton) + int(guarded_pilot_steps)) * int(full_plate_wells),
    )

    consumables_saved_usd = float(plates_rescued_by_exoskeleton) * (
        float(cost_per_plate_consumables_usd) + float(cost_per_cro_repeat_plate_usd)
    )
    reagent_saved_usd = float(total_wells_saved) * float(cost_per_rare_compound_well_usd)
    retrain_saved_usd = float(invalid_retrains_prevented) * float(cost_per_false_retrain_usd)
    total_saved_usd = consumables_saved_usd + reagent_saved_usd + retrain_saved_usd

    total_rescued_wells = (
        int(plates_rescued_by_exoskeleton) * int(full_plate_wells) + total_wells_saved
    )
    waste_reduction_pct = round(
        100.0 * min(1.0, total_rescued_wells / float(total_planned_baseline_wells)),
        2,
    )

    return {
        "plates_rescued_by_exoskeleton": int(plates_rescued_by_exoskeleton),
        "guarded_pilot_steps": int(guarded_pilot_steps),
        "wells_saved_by_guarded_pilot": int(total_wells_saved),
        "invalid_retrains_prevented": int(invalid_retrains_prevented),
        "estimated_plate_and_cro_savings_usd": round(consumables_saved_usd, 2),
        "estimated_rare_compound_savings_usd": round(reagent_saved_usd, 2),
        "estimated_compute_retrain_savings_usd": round(retrain_saved_usd, 2),
        "total_estimated_savings_usd": round(total_saved_usd, 2),
        "wetlab_waste_reduction_pct": waste_reduction_pct,
        "unit_cost_assumptions_usd": {
            "plate_consumables": float(cost_per_plate_consumables_usd),
            "cro_repeat_plate": float(cost_per_cro_repeat_plate_usd),
            "rare_compound_well": float(cost_per_rare_compound_well_usd),
            "false_retrain_cycle": float(cost_per_false_retrain_usd),
        },
    }


__all__ = [
    "Track5WetLabVerifier",
    "build_track5_fuzz_cases",
    "compute_wetlab_roi",
]
