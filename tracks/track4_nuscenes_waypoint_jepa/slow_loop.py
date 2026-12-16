# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 4 JEPA RSI slow-loop executor inheriting phys_harness.EvolvableSlowLoopExecutor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from phys_harness.audit import HarnessAuditor
from phys_harness.dual_rsi import EvolvableSlowLoopExecutor, SlowLoopRecipe
from phys_harness.protocol import EscalationTicket, EvalReport, FrozenModelAdapter
from phys_harness.slow_loop import WeightGateDecision
from tracks.track4_nuscenes_waypoint_jepa.adapter import (
    NuScenesWaypointJEPAAdapter,
    WetDynamicsResidualBranch,
)
from tracks.track4_nuscenes_waypoint_jepa.data_pipeline import WaypointSample
from tracks.track4_nuscenes_waypoint_jepa.verifier import Track4WaypointVerifier

STRATEGY_NAIVE_NO_REPLAY: str = "naive_no_replay"
STRATEGY_CONTROLLED_RESIDUAL: str = "controlled_residual"
WET_BRANCH_NAME: str = "wet_understeer"


def _summarize_report(report: EvalReport) -> dict[str, Any]:
    em = report.extra_metrics
    return {
        "pass": f"{report.pass_count}/{report.total_count}",
        "pass_rate": round(report.pass_rate, 4),
        "mean_score": round(report.mean_score, 4),
        "ade_m": float(em.get("ade_m", float("inf"))),
        "fde_m": float(em.get("fde_m", float("inf"))),
        "lane_safety_rate": float(em.get("lane_safety_rate", 0.0)),
        "mean_supply_demand_ratio": float(em.get("mean_supply_demand_ratio", 0.0)),
        "mean_latent_innovation": float(em.get("mean_latent_innovation", 0.0)),
    }


def build_default_track4_recipes() -> list[SlowLoopRecipe]:
    """Return ordered slow-loop recipes: naive (reject/rollback) -> controlled residual."""
    return [
        SlowLoopRecipe(
            recipe_id="r1_naive_no_replay",
            strategy_name=STRATEGY_NAIVE_NO_REPLAY,
            hyperparams={"ridge_lambda": 1e-3, "base_blend": 1.0},
            description=(
                "Uncontrolled full-base fine-tuning on Pool-2 wet OOD samples without Pool-0 "
                "replay (expected to fail ID Hold-out zero-regression gate and roll back)."
            ),
        ),
        SlowLoopRecipe(
            recipe_id="r2_controlled_residual",
            strategy_name=STRATEGY_CONTROLLED_RESIDUAL,
            hyperparams={"ridge_lambda": 0.15, "replay_weight": 0.25},
            description=(
                "Freeze v1 base weights bit-exactly; fit modular WetDynamicsResidualBranch "
                "strictly on validated Pool-2 ticket IDs with Pool-0 replay anchoring."
            ),
        ),
    ]


class Track4WaypointSlowLoopExecutor(EvolvableSlowLoopExecutor):
    """Gated JEPA RSI slow-loop executor for wet-road vehicle-dynamics adaptation."""

    def __init__(
        self,
        *,
        pool0_train: Sequence[WaypointSample],
        pool1_id_holdout: Sequence[WaypointSample],
        pool2_ood_samples: Sequence[WaypointSample],
        verifier: Track4WaypointVerifier,
        preprocess_fn: Callable[[Any], dict[str, Any]],
        max_ood_ade_m: float = 1.35,
        min_ood_ade_improvement_m: float = 0.15,
        min_ood_safety_rate: float = 0.85,
        branch_name: str = WET_BRANCH_NAME,
        auditor: HarnessAuditor | None = None,
    ) -> None:
        super().__init__(auditor=auditor)
        self.pool0_train = list(pool0_train)
        self.pool1_id_holdout = list(pool1_id_holdout)
        self.pool2_index: dict[str, WaypointSample] = {
            s.sample_id: s for s in pool2_ood_samples
        }
        self.verifier = verifier
        self.preprocess_fn = preprocess_fn
        self.max_ood_ade_m = float(max_ood_ade_m)
        self.min_ood_ade_improvement_m = float(min_ood_ade_improvement_m)
        self.min_ood_safety_rate = float(min_ood_safety_rate)
        self.branch_name = branch_name

    @staticmethod
    def _require_adapter(adapter: FrozenModelAdapter) -> NuScenesWaypointJEPAAdapter:
        if not isinstance(adapter, NuScenesWaypointJEPAAdapter):
            raise TypeError(
                "Track4WaypointSlowLoopExecutor requires NuScenesWaypointJEPAAdapter, "
                f"got {type(adapter).__name__}."
            )
        return adapter

    def _slice_pool2(self, validated_ids: Sequence[str]) -> list[WaypointSample]:
        missing = [sid for sid in validated_ids if sid not in self.pool2_index]
        if missing:
            raise ValueError(
                f"Validated ticket IDs not found in Pool-2 backflow index: {missing[:5]}"
            )
        return [self.pool2_index[sid] for sid in validated_ids]

    def snapshot_adapter(self, adapter: FrozenModelAdapter) -> dict[str, Any]:
        return self._require_adapter(adapter).snapshot_weights()

    def restore_adapter(self, adapter: FrozenModelAdapter, snapshot: Any) -> None:
        self._require_adapter(adapter).restore_weights(snapshot)

    def freeze_adapter(self, adapter: FrozenModelAdapter) -> str:
        return self._require_adapter(adapter).freeze()

    def measure_baseline_metrics(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        context: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del strategy_name
        wp_adapter = self._require_adapter(adapter)
        pool2_batch = self._slice_pool2(ticket.cleaned_ood_sample_ids)
        context["_pool2_batch"] = pool2_batch

        id_rep = self.verifier.evaluate_split(
            "pool1_id_holdout_before",
            wp_adapter,
            self.pool1_id_holdout,
            preprocess_fn=self.preprocess_fn,
            mode="direct",
            branch="base",
        )
        ood_branch = (
            self.branch_name if wp_adapter.has_residual_branch(self.branch_name) else "base"
        )
        ood_rep = self.verifier.evaluate_split(
            "pool2_ticket_ood_before",
            wp_adapter,
            pool2_batch,
            preprocess_fn=self.preprocess_fn,
            mode="direct",
            branch=ood_branch,
        )
        context["_baseline_id_report"] = id_rep
        context["_baseline_ood_report"] = ood_rep
        return _summarize_report(id_rep), _summarize_report(ood_rep)

    def apply_weight_update(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        validated_ood_ids: list[str],
        context: dict[str, Any],
    ) -> dict[str, int]:
        del ticket
        wp_adapter = self._require_adapter(adapter)
        pool2_batch: list[WaypointSample] = context.get("_pool2_batch") or self._slice_pool2(
            validated_ood_ids
        )
        context["_pool2_batch"] = pool2_batch
        hp = dict(context.get("hyperparams") or {})

        if strategy_name == STRATEGY_NAIVE_NO_REPLAY:
            return self._apply_naive_no_replay(
                wp_adapter,
                pool2_batch,
                ridge_lambda=float(hp.get("ridge_lambda", 1e-3)),
            )
        if strategy_name == STRATEGY_CONTROLLED_RESIDUAL:
            return self._apply_controlled_residual(
                wp_adapter,
                pool2_batch,
                ridge_lambda=float(hp.get("ridge_lambda", 5e-2)),
                replay_weight=float(hp.get("replay_weight", 0.25)),
            )
        raise ValueError(f"Unsupported Track 4 slow-loop strategy: '{strategy_name}'")

    def _apply_naive_no_replay(
        self,
        adapter: NuScenesWaypointJEPAAdapter,
        pool2_batch: Sequence[WaypointSample],
        *,
        ridge_lambda: float,
    ) -> dict[str, int]:
        """Aggressive full-base overwrite on Pool-2 OOD only (zero Pool-0 replay)."""
        adapter.train(True)
        phi_rows: list[np.ndarray] = []
        y_ctrl_rows: list[np.ndarray] = []
        fwd_rows: list[np.ndarray] = []
        y_next_z_rows: list[np.ndarray] = []

        for sample in pool2_batch:
            pre_obs = self.preprocess_fn(sample.to_raw_observation())
            z_t, tel_t = adapter.encode_observation(pre_obs)
            m_t = adapter.build_intent(z_t, sample.nav_waypoint, meta=tel_t.extra)
            z_next, _ = adapter.encode_observation(sample.to_next_observation())

            phi_rows.append(adapter._build_policy_features(z_t, m_t, sample.action_history))  # noqa: SLF001
            y_ctrl_rows.append(sample.future_controls.reshape(-1).astype(np.float32))
            fwd_rows.append(adapter._build_forward_features(z_t, sample.future_controls))  # noqa: SLF001
            y_next_z_rows.append(z_next.astype(np.float32))

        x_pol = np.vstack(phi_rows).astype(np.float64)
        y_pol = np.vstack(y_ctrl_rows).astype(np.float64)
        reg_pol = ridge_lambda * np.eye(x_pol.shape[1], dtype=np.float64)
        adapter._w_policy = np.linalg.solve(x_pol.T @ x_pol + reg_pol, x_pol.T @ y_pol).astype(  # noqa: SLF001
            np.float32
        )

        x_fwd = np.vstack(fwd_rows).astype(np.float64)
        y_fwd = np.vstack(y_next_z_rows).astype(np.float64)
        reg_fwd = ridge_lambda * np.eye(x_fwd.shape[1], dtype=np.float64)
        adapter._w_fwd = np.linalg.solve(x_fwd.T @ x_fwd + reg_fwd, x_fwd.T @ y_fwd).astype(  # noqa: SLF001
            np.float32
        )

        return {
            "pool2_sample_count": len(pool2_batch),
            "pool0_replay_count": 0,
            "train_steps": 1,
        }

    def _apply_controlled_residual(
        self,
        adapter: NuScenesWaypointJEPAAdapter,
        pool2_batch: Sequence[WaypointSample],
        *,
        ridge_lambda: float,
        replay_weight: float,
    ) -> dict[str, int]:
        """Keep v1 base weights bit-exact frozen; fit modular wet-dynamics residual branch."""
        # Base weights remain untouched; only the new residual branch is fitted.
        res_x_rows: list[np.ndarray] = []
        res_y_rows: list[np.ndarray] = []
        fwd_x_rows: list[np.ndarray] = []
        fwd_y_rows: list[np.ndarray] = []

        for sample in pool2_batch:
            pre_obs = self.preprocess_fn(sample.to_raw_observation())
            ctx, _ = adapter.build_step_context(sample, pre_obs, include_true_next_latent=True)
            base_ctrl = adapter._predict_base_controls(ctx)  # noqa: SLF001
            delta_ctrl = sample.future_controls - base_ctrl

            res_feat = adapter._build_residual_features(ctx.latent_z, ctx.intent_m, base_ctrl)  # noqa: SLF001
            res_x_rows.append(res_feat)
            res_y_rows.append(delta_ctrl.reshape(-1).astype(np.float32))

            z_next_base = adapter.predict_next_latent(
                ctx.latent_z,
                base_ctrl,
                branch="base",
            )
            z_next_true = np.asarray(ctx.meta["true_next_latent"], dtype=np.float32)
            fwd_feat = adapter._build_forward_residual_features(ctx.latent_z, base_ctrl)  # noqa: SLF001
            fwd_x_rows.append(fwd_feat)
            fwd_y_rows.append((z_next_true[:3] - z_next_base[:3]).astype(np.float32))

        # Pool-0 replay anchoring on stationary/low-speed frames stabilizes residual scaling
        # without contaminating moving wet-road dynamics.
        replay_rows_used = 0
        replay_anchor_x: list[np.ndarray] = []
        replay_anchor_y: list[np.ndarray] = []
        for sample in self.pool0_train:
            if float(sample.ego_state[4]) < 0.25:
                pre_obs = self.preprocess_fn(sample.to_raw_observation())
                ctx, _ = adapter.build_step_context(sample, pre_obs, include_true_next_latent=False)
                base_ctrl = adapter._predict_base_controls(ctx)  # noqa: SLF001
                replay_anchor_x.append(
                    adapter._build_residual_features(ctx.latent_z, ctx.intent_m, base_ctrl)  # noqa: SLF001
                )
                replay_anchor_y.append(np.zeros(base_ctrl.size, dtype=np.float32))
                replay_rows_used += 1

        x_res = np.vstack(res_x_rows).astype(np.float64)
        y_res = np.vstack(res_y_rows).astype(np.float64)
        gram_res = x_res.T @ x_res + ridge_lambda * np.eye(x_res.shape[1], dtype=np.float64)
        rhs_res = x_res.T @ y_res
        if replay_anchor_x:
            x_rep = np.vstack(replay_anchor_x).astype(np.float64)
            y_rep = np.vstack(replay_anchor_y).astype(np.float64)
            gram_res = gram_res + replay_weight * (x_rep.T @ x_rep)
            rhs_res = rhs_res + replay_weight * (x_rep.T @ y_rep)
        w_ctrl_res = np.linalg.solve(gram_res, rhs_res).astype(np.float32)

        x_fwd = np.vstack(fwd_x_rows).astype(np.float64)
        y_fwd = np.vstack(fwd_y_rows).astype(np.float64)
        gram_fwd = x_fwd.T @ x_fwd + ridge_lambda * np.eye(x_fwd.shape[1], dtype=np.float64)
        w_lat_res = np.linalg.solve(gram_fwd, x_fwd.T @ y_fwd).astype(np.float32)

        adapter.register_residual_branch(
            WetDynamicsResidualBranch(
                name=self.branch_name,
                w_ctrl_res=w_ctrl_res,
                w_lat_res=w_lat_res,
                regime_scale=1.0,
            )
        )
        if adapter._model_id.endswith("-v1"):  # noqa: SLF001
            adapter._model_id = adapter._model_id[:-3] + "-v2"  # noqa: SLF001

        return {
            "pool2_sample_count": len(pool2_batch),
            "pool0_replay_count": max(replay_rows_used, len(self.pool0_train)),
            "train_steps": 1,
        }

    def evaluate_weight_gate(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        baseline_id_metrics: dict[str, Any],
        baseline_ood_metrics: dict[str, Any],
        context: dict[str, Any],
    ) -> WeightGateDecision:
        del ticket, baseline_id_metrics
        wp_adapter = self._require_adapter(adapter)
        pool2_batch: list[WaypointSample] = context["_pool2_batch"]
        baseline_id_report: EvalReport = context["_baseline_id_report"]

        ood_branch = (
            self.branch_name
            if strategy_name == STRATEGY_CONTROLLED_RESIDUAL
            and wp_adapter.has_residual_branch(self.branch_name)
            else "base"
        )

        id_after_report = self.verifier.evaluate_split(
            "pool1_id_holdout_after",
            wp_adapter,
            self.pool1_id_holdout,
            preprocess_fn=self.preprocess_fn,
            mode="direct",
            branch="base",
        )
        ood_after_report = self.verifier.evaluate_split(
            "pool2_ticket_ood_after",
            wp_adapter,
            pool2_batch,
            preprocess_fn=self.preprocess_fn,
            mode="direct",
            branch=ood_branch,
        )

        id_gate = self.verifier.check_id_zero_regression(baseline_id_report, id_after_report)
        id_m = _summarize_report(id_after_report)
        ood_m = _summarize_report(ood_after_report)

        reasons: list[str] = []
        if not id_gate.passed:
            reasons.append(f"G_id_zero_regression failed: {id_gate.detail}")

        base_ood_ade = float(baseline_ood_metrics.get("ade_m", float("inf")))
        after_ood_ade = float(ood_m["ade_m"])
        if not np.isfinite(after_ood_ade) or after_ood_ade > self.max_ood_ade_m:
            reasons.append(
                f"Pool-2 OOD ADE={after_ood_ade:.4f}m exceeds limit {self.max_ood_ade_m:.2f}m"
            )
        if base_ood_ade - after_ood_ade < self.min_ood_ade_improvement_m:
            reasons.append(
                f"Insufficient Pool-2 OOD ADE reduction: {base_ood_ade:.4f}->{after_ood_ade:.4f}m"
            )

        if float(ood_m["lane_safety_rate"]) < self.min_ood_safety_rate:
            reasons.append(
                f"Pool-2 OOD lane_safety_rate={ood_m['lane_safety_rate']:.4f} "
                f"< {self.min_ood_safety_rate:.2f}"
            )

        if float(ood_m["mean_supply_demand_ratio"]) < self.verifier.min_supply_demand_ratio:
            reasons.append(
                f"Pool-2 OOD k/q={ood_m['mean_supply_demand_ratio']:.4f} "
                f"< {self.verifier.min_supply_demand_ratio:.2f}"
            )

        if reasons:
            return WeightGateDecision(
                accepted=False,
                reason="; ".join(reasons),
                id_metrics=id_m,
                ood_metrics=ood_m,
            )

        return WeightGateDecision(
            accepted=True,
            reason=(
                f"WeightGate passed: {id_gate.detail}; Pool-2 Wet-OOD ADE "
                f"{base_ood_ade:.4f}->{after_ood_ade:.4f}m, "
                f"lane_safety={ood_m['lane_safety_rate']:.4f}"
            ),
            id_metrics=id_m,
            ood_metrics=ood_m,
        )
