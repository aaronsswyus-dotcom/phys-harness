# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5 JEPA RSI slow-loop executor inheriting phys_harness.EvolvableSlowLoopExecutor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from phys_harness.audit import HarnessAuditor
from phys_harness.dual_rsi import EvolvableSlowLoopExecutor, SlowLoopRecipe
from phys_harness.protocol import EscalationTicket, EvalReport, FrozenModelAdapter
from phys_harness.slow_loop import WeightGateDecision
from tracks.track5_wetlab_self_driving.adapter import (
    MOL_FEAT_DIM,
    OOD_CHEM_BRANCH_NAME,
    ChemicalDynamicsResidualBranch,
    WetLabIntentPolicyAdapter,
)
from tracks.track5_wetlab_self_driving.data_pipeline import WetLabCompoundRecord
from tracks.track5_wetlab_self_driving.verifier import Track5WetLabVerifier

STRATEGY_NAIVE_NO_REPLAY: str = "naive_no_replay"
STRATEGY_CONTROLLED_RESIDUAL: str = "controlled_residual"


def _summarize_report(report: EvalReport) -> dict[str, Any]:
    em = report.extra_metrics
    return {
        "pass": f"{report.pass_count}/{report.total_count}",
        "pass_rate": round(report.pass_rate, 4),
        "mean_score": round(report.mean_score, 4),
        "activity_mae": float(em.get("activity_mae", float("inf"))),
        "dosing_mae": float(em.get("dosing_mae", float("inf"))),
        "safety_pass_rate": float(em.get("safety_pass_rate", 0.0)),
        "mean_supply_demand_ratio": float(em.get("mean_supply_demand_ratio", 0.0)),
        "mean_latent_innovation": float(em.get("mean_latent_innovation", 0.0)),
    }


def build_default_track5_recipes() -> list[SlowLoopRecipe]:
    """Return ordered slow-loop recipes: naive (reject/rollback) -> controlled residual."""
    return [
        SlowLoopRecipe(
            recipe_id="r1_naive_no_replay",
            strategy_name=STRATEGY_NAIVE_NO_REPLAY,
            hyperparams={"ridge_lambda": 1e-3},
            description=(
                "Aggressive base overwrite strictly on Pool-2 OOD samples without Pool-0 replay "
                "(expected to fail G3_id_zero_regression and roll back bit-exactly to sha256_v1)."
            ),
        ),
        SlowLoopRecipe(
            recipe_id="r2_controlled_residual",
            strategy_name=STRATEGY_CONTROLLED_RESIDUAL,
            hyperparams={"ridge_lambda": 0.25, "replay_weight": 0.08},
            description=(
                "Freeze v1 base weights bit-exactly; fit modular ChemicalDynamicsResidualBranch "
                "strictly on validated Pool-2 OOD ticket IDs with Pool-0 replay anchoring."
            ),
        ),
    ]


class Track5WetLabSlowLoopExecutor(EvolvableSlowLoopExecutor):
    """Gated JEPA RSI slow-loop executor for chemical/biological OOD dynamics adaptation."""

    def __init__(
        self,
        *,
        pool0_train: Sequence[WetLabCompoundRecord],
        pool1_id_holdout: Sequence[WetLabCompoundRecord],
        pool2_ood_samples: Sequence[WetLabCompoundRecord],
        verifier: Track5WetLabVerifier,
        preprocess_fn: Callable[[Any], dict[str, Any]],
        max_ood_mae: float = 0.65,
        min_ood_mae_improvement: float = 0.50,
        min_ood_safety_rate: float = 0.95,
        branch_name: str = OOD_CHEM_BRANCH_NAME,
        auditor: HarnessAuditor | None = None,
    ) -> None:
        super().__init__(auditor=auditor)
        self.pool0_train = list(pool0_train)
        self.pool1_id_holdout = list(pool1_id_holdout)
        self.pool2_index: dict[str, WetLabCompoundRecord] = {
            s.sample_id: s for s in pool2_ood_samples
        }
        self.verifier = verifier
        self.preprocess_fn = preprocess_fn
        self.max_ood_mae = float(max_ood_mae)
        self.min_ood_mae_improvement = float(min_ood_mae_improvement)
        self.min_ood_safety_rate = float(min_ood_safety_rate)
        self.branch_name = branch_name

    @staticmethod
    def _require_adapter(adapter: FrozenModelAdapter) -> WetLabIntentPolicyAdapter:
        if not isinstance(adapter, WetLabIntentPolicyAdapter):
            raise TypeError(
                "Track5WetLabSlowLoopExecutor requires WetLabIntentPolicyAdapter, "
                f"got {type(adapter).__name__}."
            )
        return adapter

    def _slice_pool2(self, validated_ids: Sequence[str]) -> list[WetLabCompoundRecord]:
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
        wl_adapter = self._require_adapter(adapter)
        pool2_batch = self._slice_pool2(ticket.cleaned_ood_sample_ids)
        context["_pool2_batch"] = pool2_batch

        id_rep = self.verifier.evaluate_split(
            "pool1_id_holdout_before",
            wl_adapter,
            self.pool1_id_holdout,
            preprocess_fn=self.preprocess_fn,
            mode="direct",
            branch="base",
        )
        ood_branch = (
            self.branch_name if wl_adapter.has_residual_branch(self.branch_name) else "base"
        )
        ood_rep = self.verifier.evaluate_split(
            "pool2_ticket_ood_before",
            wl_adapter,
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
        wl_adapter = self._require_adapter(adapter)
        pool2_batch: list[WetLabCompoundRecord] = context.get("_pool2_batch") or self._slice_pool2(
            validated_ood_ids
        )
        context["_pool2_batch"] = pool2_batch
        hp = dict(context.get("hyperparams") or {})

        if strategy_name == STRATEGY_NAIVE_NO_REPLAY:
            return self._apply_naive_no_replay(
                wl_adapter,
                pool2_batch,
                ridge_lambda=float(hp.get("ridge_lambda", 1e-3)),
            )
        if strategy_name == STRATEGY_CONTROLLED_RESIDUAL:
            return self._apply_controlled_residual(
                wl_adapter,
                pool2_batch,
                ridge_lambda=float(hp.get("ridge_lambda", 0.25)),
                replay_weight=float(hp.get("replay_weight", 0.08)),
            )
        raise ValueError(f"Unsupported Track 5 slow-loop strategy: '{strategy_name}'")

    def _apply_naive_no_replay(
        self,
        adapter: WetLabIntentPolicyAdapter,
        pool2_batch: Sequence[WetLabCompoundRecord],
        *,
        ridge_lambda: float,
    ) -> dict[str, int]:
        """Aggressive full-base overwrite on Pool-2 OOD only (zero Pool-0 replay)."""
        adapter.train(True)
        pol_x: list[np.ndarray] = []
        pol_y: list[np.ndarray] = []
        fwd_x: list[np.ndarray] = []
        fwd_y: list[np.ndarray] = []

        for sample in pool2_batch:
            pre_obs = self.preprocess_fn(sample.to_raw_observation())
            z_t, tel_t = adapter.encode_observation(pre_obs)
            m_t = adapter.build_intent(z_t, sample.goal_spec(), meta=tel_t.extra)
            pol_x.append(adapter._build_policy_features(z_t, m_t, sample.action_history))  # noqa: SLF001
            pol_y.append(sample.optimal_action.astype(np.float32))
            fwd_x.append(adapter._build_forward_features(z_t, sample.optimal_action))  # noqa: SLF001
            fwd_y.append(
                np.array(
                    [
                        (sample.true_activity - 6.0) / 3.0,
                        (sample.true_activity - 6.0) / 3.0,
                        sample.true_toxicity,
                    ],
                    dtype=np.float32,
                )
            )

        xp = np.vstack(pol_x).astype(np.float64)
        yp = np.vstack(pol_y).astype(np.float64)
        adapter._w_policy = np.linalg.solve(  # noqa: SLF001
            xp.T @ xp + ridge_lambda * np.eye(xp.shape[1], dtype=np.float64),
            xp.T @ yp,
        ).astype(np.float32)

        xf = np.vstack(fwd_x).astype(np.float64)
        yf = np.vstack(fwd_y).astype(np.float64)
        adapter._w_fwd = np.linalg.solve(  # noqa: SLF001
            xf.T @ xf + ridge_lambda * np.eye(xf.shape[1], dtype=np.float64),
            xf.T @ yf,
        ).astype(np.float32)

        return {
            "pool2_sample_count": len(pool2_batch),
            "pool0_replay_count": 0,
            "train_steps": 1,
        }

    def _apply_controlled_residual(
        self,
        adapter: WetLabIntentPolicyAdapter,
        pool2_batch: Sequence[WetLabCompoundRecord],
        *,
        ridge_lambda: float,
        replay_weight: float,
    ) -> dict[str, int]:
        """Keep v1 base weights bit-exact frozen; fit modular chemical OOD residual branch."""
        res_x_rows: list[np.ndarray] = []
        act_y_rows: list[np.ndarray] = []
        fwd_y_rows: list[np.ndarray] = []

        for sample in pool2_batch:
            pre_obs = self.preprocess_fn(sample.to_raw_observation())
            ctx, _ = adapter.build_step_context(sample, pre_obs, include_true_next_latent=True)
            base_act = adapter._predict_base_action(ctx)  # noqa: SLF001
            base_next_z = adapter.predict_next_latent(ctx.latent_z, base_act, branch="base")

            res_x = adapter._build_residual_features(ctx.latent_z)  # noqa: SLF001
            res_x_rows.append(res_x)
            act_y_rows.append((sample.optimal_action - base_act).astype(np.float32))

            true_assay = np.array(
                [
                    (sample.true_activity - 6.0) / 3.0,
                    (sample.true_activity - 6.0) / 3.0,
                    sample.true_toxicity,
                ],
                dtype=np.float32,
            )
            base_assay = base_next_z[MOL_FEAT_DIM : MOL_FEAT_DIM + 3]
            fwd_y_rows.append((true_assay - base_assay).astype(np.float32))

        # Pool-0 replay regularization: stabilize non-bias feature slopes while preserving shift.
        replay_x_rows: list[np.ndarray] = []
        for sample in self.pool0_train:
            pre_obs = self.preprocess_fn(sample.to_raw_observation())
            z_t, _ = adapter.encode_observation(pre_obs)
            rx = adapter._build_residual_features(z_t).copy()  # noqa: SLF001
            rx[-1] = 0.0  # regularize feature slopes only, never suppress OOD regime intercept
            replay_x_rows.append(rx)

        x_res = np.vstack(res_x_rows).astype(np.float64)
        y_act = np.vstack(act_y_rows).astype(np.float64)
        y_fwd = np.vstack(fwd_y_rows).astype(np.float64)

        gram = x_res.T @ x_res + ridge_lambda * np.eye(x_res.shape[1], dtype=np.float64)
        if replay_x_rows:
            x_rep = np.vstack(replay_x_rows).astype(np.float64)
            gram = gram + replay_weight * (x_rep.T @ x_rep)

        w_act_res = np.linalg.solve(gram, x_res.T @ y_act).astype(np.float32)
        w_fwd_res = np.linalg.solve(gram, x_res.T @ y_fwd).astype(np.float32)

        adapter.register_residual_branch(
            ChemicalDynamicsResidualBranch(
                name=self.branch_name,
                w_act_res=w_act_res,
                w_fwd_res=w_fwd_res,
                regime_scale=1.0,
            )
        )
        if adapter._model_id.endswith("-v1"):  # noqa: SLF001
            adapter._model_id = adapter._model_id[:-3] + "-v2"  # noqa: SLF001

        return {
            "pool2_sample_count": len(pool2_batch),
            "pool0_replay_count": len(self.pool0_train),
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
        wl_adapter = self._require_adapter(adapter)
        pool2_batch: list[WetLabCompoundRecord] = context["_pool2_batch"]
        baseline_id_report: EvalReport = context["_baseline_id_report"]

        ood_branch = (
            self.branch_name
            if strategy_name == STRATEGY_CONTROLLED_RESIDUAL
            and wl_adapter.has_residual_branch(self.branch_name)
            else "base"
        )

        id_after_report = self.verifier.evaluate_split(
            "pool1_id_holdout_after",
            wl_adapter,
            self.pool1_id_holdout,
            preprocess_fn=self.preprocess_fn,
            mode="direct",
            branch="base",
        )
        ood_after_report = self.verifier.evaluate_split(
            "pool2_ticket_ood_after",
            wl_adapter,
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
            reasons.append(f"G3_id_zero_regression failed: {id_gate.detail}")

        base_ood_mae = float(baseline_ood_metrics.get("activity_mae", float("inf")))
        after_ood_mae = float(ood_m["activity_mae"])
        if not np.isfinite(after_ood_mae) or after_ood_mae > self.max_ood_mae:
            reasons.append(
                f"Pool-2 OOD activity_mae={after_ood_mae:.4f} exceeds limit {self.max_ood_mae:.2f}"
            )
        if base_ood_mae - after_ood_mae < self.min_ood_mae_improvement:
            reasons.append(
                f"Insufficient Pool-2 OOD MAE gain: {base_ood_mae:.4f}->{after_ood_mae:.4f}"
            )
        if float(ood_m["safety_pass_rate"]) < self.min_ood_safety_rate:
            reasons.append(
                f"Pool-2 OOD safety_pass_rate={ood_m['safety_pass_rate']:.4f} "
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
                f"WeightGate passed: {id_gate.detail}; Pool-2 OOD MAE "
                f"{base_ood_mae:.4f}->{after_ood_mae:.4f}, "
                f"safety={ood_m['safety_pass_rate']:.4f}"
            ),
            id_metrics=id_m,
            ood_metrics=ood_m,
        )


__all__ = [
    "STRATEGY_CONTROLLED_RESIDUAL",
    "STRATEGY_NAIVE_NO_REPLAY",
    "Track5WetLabSlowLoopExecutor",
    "build_default_track5_recipes",
]
