# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Level-2 Evolvable Slow-Loop JEPA RSI Executor for Track 2B (Lane A).

Implements ``IntactEvolvableSlowLoopExecutor(EvolvableSlowLoopExecutor)``:
  - Strict zero-leakage validation: only ``Pool 2`` OOD episodes listed in
    ``EscalationTicket.cleaned_ood_sample_ids`` (+ optional ``Pool 0`` replay) may
    enter inner-loop weight updates; ``Pool 1`` & ``Pool 3`` remain strictly sealed.
  - Purely self-supervised world-model RSI: fits residual latent dynamics strictly from
    observed Pool-2 latent transitions ``(z_t, u_t, z_{t+1})`` without ever reading
    environment regime labels or hidden physical force parameters.
  - Demonstrates Level-2 recipe evolution:
      * Gen-1 aggressive full fine-tuning (no replay, no frozen residual) destroys ID
        closed-loop success rate -> rejected by ``WeightGate`` & atomically rolled back
        to ``sha256_v1``.
      * Gen-2 controlled recipe (frozen base + modular residual branch + Pool-0 SADL
        replay) passes read-only ID zero-regression & OOD improvement -> promoted and
        re-frozen as ``sha256_v2``.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import numpy as np

from phys_harness.dual_rsi import (
    BlindDualRSIRouter,
    EvolvableSlowLoopExecutor,
    RouterCalibrationProfile,
    SlowLoopRecipe,
)
from phys_harness.gate_git import should_accept_candidate
from phys_harness.intent_adapter import IntentStepContext
from phys_harness.protocol import EscalationTicket, FrozenModelAdapter
from phys_harness.slow_loop import WeightGateDecision
from tracks.track2b_intact_closed_loop import baseline_harness
from tracks.track2b_intact_closed_loop.adapter import (
    ACTION_DIM,
    LATENT_DIM,
    LightweightIntactSADLAdapter,
    fit_linear_dynamics,
    train_mlp_adam,
)
from tracks.track2b_intact_closed_loop.env import (
    U_MAX,
    EpisodeSpec,
    IntactClosedLoopEnv,
)
from tracks.track2b_intact_closed_loop.verifier import (
    ClosedLoopVerifier,
    evaluate_suite,
)


def default_evolution_recipes() -> list[SlowLoopRecipe]:
    """Return the canonical two-generation Level-2 JEPA RSI recipe progression."""
    return [
        SlowLoopRecipe(
            recipe_id="gen1_aggressive_full_ft",
            strategy_name="full_finetune_no_replay",
            hyperparams={
                "learning_rate": 0.09,
                "sadl_weight": 0.0,
                "replay_ratio": 0.0,
                "use_frozen_residual": False,
                "train_steps": 110,
                "l2_reg": 0.0,
            },
            description=(
                "Generation 1 (aggressive): unfreeze base policy + dynamics and fine-tune "
                "directly on Pool-2 OOD transitions without Pool-0 replay."
            ),
        ),
        SlowLoopRecipe(
            recipe_id="gen2_residual_sadl_replay",
            strategy_name="modular_residual_sadl_replay",
            hyperparams={
                "learning_rate": 0.03,
                "sadl_weight": 0.25,
                "replay_ratio": 0.50,
                "use_frozen_residual": True,
                "train_steps": 90,
                "l2_reg": 5e-4,
            },
            description=(
                "Generation 2 (evolved): keep base INTACT+SADL weights frozen, attach a "
                "modular residual dynamics & policy compensation branch trained on Pool-2 "
                "transitions with Pool-0 SADL consistency replay."
            ),
        ),
    ]


def _collect_blind_transitions(
    adapter: LightweightIntactSADLAdapter,
    episodes: Sequence[EpisodeSpec],
    *,
    harness_module: Any,
    rollout_mode: str = "guarded",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Roll out episodes blindly and gather ``(x_t, z_t, u_base_t, u_exec_t, z_{t+1})``."""
    xs: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    u_bases: list[np.ndarray] = []
    u_execs: list[np.ndarray] = []
    z_nexts: list[np.ndarray] = []

    for ep in episodes:
        env = IntactClosedLoopEnv(ep)
        obs = env.reset()
        raw_hist: list[np.ndarray] = []
        hist_indices: list[int] = []
        prev_z_pred: np.ndarray | None = None
        prev_innov_vec: np.ndarray | None = None

        for step_idx in range(ep.horizon):
            meta_iface = {"encoder_ref": obs.encoder_ref}
            clean_obs = harness_module.preprocess_observation(obs.raw_obs, meta_iface)
            cal_ref = harness_module.calibrate_encoder_ref(obs.encoder_ref)
            clean_hist = harness_module.preprocess_action_history(raw_hist, meta_iface)

            z_t, tel = adapter.encode_observation(clean_obs, meta={"encoder_ref": cal_ref})
            if prev_z_pred is not None:
                prev_innov_vec = (z_t - prev_z_pred).astype(np.float32)

            intent_m = adapter.build_intent(z_t, obs.goal_pos)
            ctx = IntentStepContext(
                latent_z=z_t,
                intent_m=intent_m,
                action_history=clean_hist,
                meta={
                    "step_idx": step_idx,
                    "history_indices": list(hist_indices),
                    "goal_pos": obs.goal_pos,
                    "obstacles": obs.obstacles,
                    "telemetry": tel,
                    "branch_weights": {"base": 1.0},
                    "prev_innovation_vec": prev_innov_vec,
                },
            )
            x_t = adapter.build_four_slot_vector(ctx)
            u_base = adapter.predict_direct(ctx).action
            out_exec = adapter.predict(ctx, mode=rollout_mode, num_candidates=32)
            u_exec = np.asarray(out_exec.action, dtype=np.float32)

            cmd = harness_module.postprocess_action(u_exec, meta_iface)
            next_obs, _, _ = env.step(cmd)

            next_meta = {"encoder_ref": next_obs.encoder_ref}
            next_clean_obs = harness_module.preprocess_observation(next_obs.raw_obs, next_meta)
            next_cal_ref = harness_module.calibrate_encoder_ref(next_obs.encoder_ref)
            z_tp1, _ = adapter.encode_observation(
                next_clean_obs, meta={"encoder_ref": next_cal_ref}
            )

            xs.append(x_t)
            zs.append(z_t)
            u_bases.append(np.asarray(u_base, dtype=np.float32))
            u_execs.append(u_exec)
            z_nexts.append(z_tp1)

            prev_z_pred = np.asarray(out_exec.predicted_next_latent, dtype=np.float32)
            if next_obs.last_action_raw is not None:
                raw_hist.append(next_obs.last_action_raw.copy())
                hist_indices.append(step_idx)
            obs = next_obs

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(zs, axis=0).astype(np.float32),
        np.stack(u_bases, axis=0).astype(np.float32),
        np.stack(u_execs, axis=0).astype(np.float32),
        np.stack(z_nexts, axis=0).astype(np.float32),
    )


class IntactEvolvableSlowLoopExecutor(EvolvableSlowLoopExecutor):
    """Concrete Level-2 Evolvable Slow-Loop Executor for Track 2B INTACT+SADL adapters."""

    def __init__(
        self,
        *,
        pool0_episodes: Sequence[EpisodeSpec],
        pool1_id_holdout: Sequence[EpisodeSpec],
        pool2_by_id: dict[str, EpisodeSpec],
        calibration: RouterCalibrationProfile,
        harness_module: Any = baseline_harness,
        min_ood_gain: float = 0.25,
    ) -> None:
        super().__init__()
        self.pool0_episodes = tuple(pool0_episodes)
        self.pool1_id_holdout = tuple(pool1_id_holdout)
        self.pool2_by_id = dict(pool2_by_id)
        self.calibration = calibration
        self.harness_module = harness_module
        self.min_ood_gain = float(min_ood_gain)
        self._verifier = ClosedLoopVerifier()
        self._baseline_cache: dict[tuple[str, tuple[str, ...], int], tuple[Any, ...]] = {}

    @staticmethod
    def _as_intact_adapter(adapter: FrozenModelAdapter) -> LightweightIntactSADLAdapter:
        if not isinstance(adapter, LightweightIntactSADLAdapter):
            raise TypeError(
                "IntactEvolvableSlowLoopExecutor requires LightweightIntactSADLAdapter, "
                f"got {type(adapter).__name__}."
            )
        return adapter

    def _make_blind_eval_router(self, adapter: LightweightIntactSADLAdapter) -> BlindDualRSIRouter:
        return BlindDualRSIRouter(
            track_name="track2b_intact_closed_loop",
            calibration=self.calibration,
            branch_names=adapter.branch_names,
        )

    def snapshot_adapter(self, adapter: FrozenModelAdapter) -> dict[str, Any]:
        """Capture an isolated deep copy of all adapter weights and branch flags."""
        return copy.deepcopy(self._as_intact_adapter(adapter).state_dict())

    def restore_adapter(self, adapter: FrozenModelAdapter, snapshot: Any) -> None:
        """Atomically restore adapter weights and branch state from ``snapshot``."""
        self._as_intact_adapter(adapter).load_state_dict(snapshot)

    def freeze_adapter(self, adapter: FrozenModelAdapter) -> str:
        """Freeze adapter weights and return exact 64-char SHA-256 fingerprint."""
        return self._as_intact_adapter(adapter).freeze()

    def measure_baseline_metrics(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        context: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Measure read-only closed-loop metrics on Pool 1 (ID) & Pool 2 (OOD)."""
        del strategy_name
        intact = self._as_intact_adapter(adapter)
        harness_mod = context.get("harness_module", self.harness_module)

        ood_eps = [
            self.pool2_by_id[sid]
            for sid in ticket.cleaned_ood_sample_ids
            if sid in self.pool2_by_id
        ]
        if not ood_eps:
            raise ValueError("No valid Pool-2 episodes resolved from EscalationTicket.")

        cache_key = (
            intact.weight_fingerprint(),
            tuple(ep.sample_id for ep in ood_eps),
            id(harness_mod),
        )
        cached = self._baseline_cache.get(cache_key)
        if cached is not None:
            id_report, ood_report, id_metrics, ood_metrics = cached
            context["_baseline_id_report"] = id_report
            context["_baseline_ood_report"] = ood_report
            return dict(id_metrics), dict(ood_metrics)

        id_report, _ = evaluate_suite(
            "pool1_id_holdout",
            self.pool1_id_holdout,
            intact,
            harness_module=harness_mod,
            router=self._make_blind_eval_router(intact),
            pass_sample_id_to_router=False,
            verifier=self._verifier,
        )
        ood_report, _ = evaluate_suite(
            "pool2_ood_eval",
            ood_eps,
            intact,
            harness_module=harness_mod,
            router=self._make_blind_eval_router(intact),
            pass_sample_id_to_router=False,
            verifier=self._verifier,
        )
        # Stash baseline EvalReports in context for zero-regression gate comparison.
        context["_baseline_id_report"] = id_report
        context["_baseline_ood_report"] = ood_report

        id_metrics = {
            "pass_count": id_report.pass_count,
            "total_count": id_report.total_count,
            "mean_score": round(id_report.mean_score, 4),
            "goal_success_rate": id_report.extra_metrics["goal_success_rate"],
            "collision_rate": id_report.extra_metrics["collision_rate"],
            "mean_final_dist": id_report.extra_metrics["mean_final_dist"],
        }
        ood_metrics = {
            "pass_count": ood_report.pass_count,
            "total_count": ood_report.total_count,
            "mean_score": round(ood_report.mean_score, 4),
            "goal_success_rate": ood_report.extra_metrics["goal_success_rate"],
            "collision_rate": ood_report.extra_metrics["collision_rate"],
            "mean_final_dist": ood_report.extra_metrics["mean_final_dist"],
            "guarded_step_ratio": ood_report.extra_metrics["guarded_step_ratio"],
        }
        self._baseline_cache[cache_key] = (
            id_report,
            ood_report,
            dict(id_metrics),
            dict(ood_metrics),
        )
        return id_metrics, ood_metrics

    def apply_weight_update(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        validated_ood_ids: list[str],
        context: dict[str, Any],
    ) -> dict[str, int]:
        """Train inner world model strictly on validated Pool-2 IDs (+ optional Pool-0 replay)."""
        del ticket, strategy_name
        intact = self._as_intact_adapter(adapter)
        harness_mod = context.get("harness_module", self.harness_module)
        hp = dict(context.get("hyperparams", {}))

        lr = float(hp.get("learning_rate", 0.025))
        sadl_weight = float(hp.get("sadl_weight", 0.25))
        replay_ratio = float(hp.get("replay_ratio", 0.5))
        use_frozen_residual = bool(hp.get("use_frozen_residual", True))
        train_steps = int(hp.get("train_steps", 100))
        l2_reg = float(hp.get("l2_reg", 5e-4))

        ood_eps = [self.pool2_by_id[sid] for sid in validated_ood_ids if sid in self.pool2_by_id]
        if not ood_eps:
            raise ValueError("Validated OOD IDs resolved to zero Pool-2 episodes.")

        # 1. Gather self-supervised latent transitions strictly from Pool-2 episodes.
        x_ood, z_ood, u_base_ood, u_exec_ood, z_next_ood = _collect_blind_transitions(
            intact,
            ood_eps,
            harness_module=harness_mod,
            rollout_mode="guarded",
        )

        # 2. Fit residual latent dynamics strictly from observed Pool-2 transitions:
        #    residual_dz = z_{t+1} - z_hat_base(z_t, u_exec_t).
        z_pred_base = intact.predict_next_latent_branch(z_ood, u_exec_ood, "base")
        residual_target = z_ood + (z_next_ood - z_pred_base)
        dw_z, dw_a, db_d = fit_linear_dynamics(
            z_ood, u_exec_ood, residual_target, ridge=1e-3
        )

        # 3. Synthesize self-supervised world-model inverse compensation targets:
        #    Using ONLY the model's own control effectiveness B_v = W_dyn_a[:, 2:4] and
        #    the learned residual velocity drift dz_v_res(z, u_base), compute delta_u*
        #    that cancels the residual latent velocity shift across visited states!
        b_vel = intact.W_dyn_a[:, 2:4].astype(np.float64)  # shape (2, 2)
        b_vel_inv = np.linalg.pinv(b_vel)

        def _compute_world_model_compensation(
            z_arr: np.ndarray, u_base_arr: np.ndarray
        ) -> np.ndarray:
            pred_res_dz = (
                z_arr.astype(np.float64) @ dw_z.astype(np.float64)
                + u_base_arr.astype(np.float64) @ dw_a.astype(np.float64)
                + db_d.astype(np.float64)
            )
            dz_vel_res = pred_res_dz[:, 2:4]
            return (-dz_vel_res @ b_vel_inv).astype(np.float32)

        delta_u_ood = _compute_world_model_compensation(z_ood, u_base_ood)
        u_ood_star = np.clip(u_base_ood + delta_u_ood, -U_MAX, U_MAX).astype(np.float32)

        # 4. Optional Pool-0 SADL replay buffer (strictly Pool 0, never Pool 1/3).
        pool0_replay_count = 0
        x_replay = np.zeros((0, x_ood.shape[1]), dtype=np.float32)
        z_replay = np.zeros((0, LATENT_DIM), dtype=np.float32)
        u_base_replay = np.zeros((0, ACTION_DIM), dtype=np.float32)
        if replay_ratio > 0.0 and self.pool0_episodes:
            n_replay_eps = max(
                1, min(len(self.pool0_episodes), int(round(len(ood_eps) * replay_ratio * 2)))
            )
            replay_eps = self.pool0_episodes[:n_replay_eps]
            pool0_replay_count = len(replay_eps)
            x_replay, z_replay, u_base_replay, _, _ = _collect_blind_transitions(
                intact,
                replay_eps,
                harness_module=harness_mod,
                rollout_mode="direct",
            )

        intact.unfreeze()

        if use_frozen_residual:
            # Controlled Level-2 JEPA RSI:
            # Base weights remain 100% frozen; only the modular residual branch is trained!
            intact.res_W_dyn_z = dw_z
            intact.res_W_dyn_a = dw_a
            intact.res_b_dyn = db_d

            # Distill learned world-model disturbance cancellation into the residual policy head
            # across BOTH Pool-2 OOD states and Pool-0 corridor states (so the residual branch
            # stays accurate once it steers back into the nominal corridor!).
            effective_l2 = l2_reg + 0.005 * sadl_weight
            x_train = x_ood
            y_train = (u_ood_star - u_base_ood).astype(np.float32)
            if x_replay.shape[0] > 0:
                delta_u_corridor = _compute_world_model_compensation(z_replay, u_base_replay)
                u_corr_star = np.clip(u_base_replay + delta_u_corridor, -U_MAX, U_MAX).astype(
                    np.float32
                )
                x_train = np.concatenate([x_train, x_replay], axis=0)
                y_train = np.concatenate([y_train, u_corr_star - u_base_replay], axis=0)

            rw1, rb1, rw2, rb2 = train_mlp_adam(
                intact.res_W1,
                intact.res_b1,
                intact.res_W2,
                intact.res_b2,
                x_train,
                y_train,
                lr=lr,
                steps=train_steps,
                l2_reg=effective_l2,
                output_tanh_scale=None,
            )
            intact.res_W1, intact.res_b1, intact.res_W2, intact.res_b2 = rw1, rb1, rw2, rb2
            intact.enable_residual_branch(True)
            intact._model_version = "v2"
        else:
            # Aggressive Gen-1 recipe: mutate base dynamics & base policy directly!
            intact.enable_residual_branch(False)
            intact.W_dyn_z = (intact.W_dyn_z + dw_z).astype(np.float32)
            intact.W_dyn_a = (intact.W_dyn_a + dw_a).astype(np.float32)
            intact.b_dyn = (intact.b_dyn + db_d).astype(np.float32)

            if x_replay.shape[0] > 0:
                x_train = np.concatenate([x_ood, x_replay], axis=0)
                y_train = np.concatenate([u_ood_star, u_base_replay], axis=0)
            else:
                x_train = x_ood
                y_train = u_ood_star

            w1, b1, w2, b2 = train_mlp_adam(
                intact.W1,
                intact.b1,
                intact.W2,
                intact.b2,
                x_train,
                y_train,
                lr=lr,
                steps=train_steps,
                l2_reg=l2_reg,
                output_tanh_scale=U_MAX,
            )
            intact.W1, intact.b1, intact.W2, intact.b2 = w1, b1, w2, b2

        return {
            "pool2_sample_count": len(ood_eps),
            "pool0_replay_count": pool0_replay_count,
            "train_steps": train_steps,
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
        """Read-only WeightGate enforcing ID Hold-out zero-regression + Pool-2 OOD improvement."""
        del strategy_name
        intact = self._as_intact_adapter(adapter)
        harness_mod = context.get("harness_module", self.harness_module)

        ood_eps = [
            self.pool2_by_id[sid]
            for sid in ticket.cleaned_ood_sample_ids
            if sid in self.pool2_by_id
        ]

        id_report, _ = evaluate_suite(
            "pool1_id_holdout",
            self.pool1_id_holdout,
            intact,
            harness_module=harness_mod,
            router=self._make_blind_eval_router(intact),
            pass_sample_id_to_router=False,
            verifier=self._verifier,
        )
        ood_report, _ = evaluate_suite(
            "pool2_ood_eval",
            ood_eps,
            intact,
            harness_module=harness_mod,
            router=self._make_blind_eval_router(intact),
            pass_sample_id_to_router=False,
            verifier=self._verifier,
        )

        id_metrics = {
            "pass_count": id_report.pass_count,
            "total_count": id_report.total_count,
            "mean_score": round(id_report.mean_score, 4),
            "goal_success_rate": id_report.extra_metrics["goal_success_rate"],
            "collision_rate": id_report.extra_metrics["collision_rate"],
            "mean_final_dist": id_report.extra_metrics["mean_final_dist"],
        }
        ood_metrics = {
            "pass_count": ood_report.pass_count,
            "total_count": ood_report.total_count,
            "mean_score": round(ood_report.mean_score, 4),
            "goal_success_rate": ood_report.extra_metrics["goal_success_rate"],
            "collision_rate": ood_report.extra_metrics["collision_rate"],
            "mean_final_dist": ood_report.extra_metrics["mean_final_dist"],
            "guarded_step_ratio": ood_report.extra_metrics["guarded_step_ratio"],
        }

        # 1. Strict ID Hold-out closed-loop zero-regression gate.
        base_id_report = context.get("_baseline_id_report")
        if base_id_report is not None:
            id_decision = should_accept_candidate(id_report, base_id_report, tolerance=0.03)
            if not id_decision.accepted:
                return WeightGateDecision(
                    accepted=False,
                    reason=f"WeightGate rejected (ID zero-regression failed): {id_decision.reason}",
                    id_metrics=id_metrics,
                    ood_metrics=ood_metrics,
                )

        base_id_sr = float(baseline_id_metrics.get("goal_success_rate", 0.0))
        cand_id_sr = float(id_metrics["goal_success_rate"])
        if cand_id_sr < base_id_sr - 1e-6:
            return WeightGateDecision(
                accepted=False,
                reason=(
                    f"WeightGate rejected: ID Hold-out goal_success_rate regressed "
                    f"({cand_id_sr:.4f} < {base_id_sr:.4f})."
                ),
                id_metrics=id_metrics,
                ood_metrics=ood_metrics,
            )

        base_id_col = float(baseline_id_metrics.get("collision_rate", 0.0))
        cand_id_col = float(id_metrics["collision_rate"])
        if cand_id_col > base_id_col + 1e-6:
            return WeightGateDecision(
                accepted=False,
                reason=(
                    f"WeightGate rejected: ID Hold-out collision_rate regressed "
                    f"({cand_id_col:.4f} > {base_id_col:.4f})."
                ),
                id_metrics=id_metrics,
                ood_metrics=ood_metrics,
            )

        # 2. Pool-2 OOD closed-loop improvement gate (pass/score/collision/direct recovery).
        base_ood_pass = int(baseline_ood_metrics.get("pass_count", 0))
        cand_ood_pass = int(ood_metrics["pass_count"])
        base_ood_score = float(baseline_ood_metrics.get("mean_score", 0.0))
        cand_ood_score = float(ood_metrics["mean_score"])
        base_ood_sr = float(baseline_ood_metrics.get("goal_success_rate", 0.0))
        cand_ood_sr = float(ood_metrics["goal_success_rate"])
        base_ood_col = float(baseline_ood_metrics.get("collision_rate", 1.0))
        cand_ood_col = float(ood_metrics["collision_rate"])
        base_ood_guarded = float(baseline_ood_metrics.get("guarded_step_ratio", 1.0))
        cand_ood_guarded = float(ood_metrics.get("guarded_step_ratio", 1.0))
        ood_improved = (
            cand_ood_pass > base_ood_pass
            or cand_ood_score >= base_ood_score + 0.10
            or cand_ood_sr >= base_ood_sr + self.min_ood_gain
            or (cand_ood_sr >= 0.85 and cand_ood_col <= base_ood_col - 0.15)
            or (
                cand_ood_sr >= 0.85
                and cand_ood_col == 0.0
                and cand_ood_guarded <= base_ood_guarded - 0.40
            )
        )
        if not ood_improved:
            return WeightGateDecision(
                accepted=False,
                reason=(
                    f"WeightGate rejected: insufficient Pool-2 OOD improvement "
                    f"(pass {base_ood_pass}->{cand_ood_pass}, score {base_ood_score:.4f}->"
                    f"{cand_ood_score:.4f}, goal {base_ood_sr:.4f}->{cand_ood_sr:.4f}, "
                    f"col {base_ood_col:.4f}->{cand_ood_col:.4f})."
                ),
                id_metrics=id_metrics,
                ood_metrics=ood_metrics,
            )

        return WeightGateDecision(
            accepted=True,
            reason=(
                f"WeightGate accepted: ID Hold-out zero-regression preserved "
                f"(goal_success={cand_id_sr:.4f}, col={cand_id_col:.4f}) and "
                f"Pool-2 OOD improved ({base_ood_sr:.4f} -> {cand_ood_sr:.4f})."
            ),
            id_metrics=id_metrics,
            ood_metrics=ood_metrics,
        )


__all__ = [
    "IntactEvolvableSlowLoopExecutor",
    "LATENT_DIM",
    "default_evolution_recipes",
]
