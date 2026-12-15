# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 2 slow-loop weight executor: Path B modular DynAdapter + Bayes conflict analysis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from phys_harness.protocol import EscalationTicket, EvalReport, FrozenModelAdapter
from phys_harness.slow_loop import SlowLoopExecutor, WeightGateDecision
from tracks.track2_world_model_ood.backbones import (
    DualSubspaceJEPASADLAdapter,
    DynResidualAdapter,
    _extract_frame_kinematics,
    _soft_erank_torch,
)
from tracks.track2_world_model_ood.env import (
    PhysicsWorldGenerator,
    Track2DatasetBundle,
    WorldSplitBatch,
    _reflect_position,
    _step_nonlinear_dyn_ood,
)
from tracks.track2_world_model_ood.verifier import WorldModelOODVerifier

STRATEGY_NAIVE_NO_REPLAY = "naive_no_replay"
STRATEGY_CONTROLLED_SLOW_LOOP = "controlled_slow_loop"


def analyze_dynamics_observability_and_bayes_bound(
    *,
    num_mc_samples: int = 2000,
    seed: int = 42,
    empirical_id_mse: float = 0.0030,
) -> dict[str, Any]:
    """Compute first-principles observability audit and Bayes-optimal conflict lower bound.

    In Track 2 ``env.py``, the input observation tensor is strictly a 2-frame pair
    ``X = [frame_{t-1}, frame_t]`` drawn from identical initial distributions for both
    ID (inertial reflection) and Dyn-OOD (nonlinear gravity + Coriolis swirl applied
    strictly on ``t -> t+1``). Because ``P(X | ID) == P(X | Dyn-OOD)`` and second-order
    acceleration ``x_ddot`` requires >= 3 frames, any unconditional single-head predictor
    ``g(X)`` faces an irreducible L2 / Bayes lower bound between ID and Dyn-OOD.
    """
    rng = np.random.default_rng(seed + 909)
    lo = PhysicsWorldGenerator.POS_LO
    hi = PhysicsWorldGenerator.POS_HI

    sq_diffs: list[float] = []
    for _ in range(num_mc_samples):
        p0 = rng.uniform(lo + 0.04, hi - 0.04, size=2).astype(np.float32)
        speed = float(rng.uniform(0.08, 0.16))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        v0 = np.array([speed * np.cos(angle), speed * np.sin(angle)], dtype=np.float32)
        p1, v1 = _reflect_position(p0, v0, lo, hi)
        p2_id, _ = _reflect_position(p1, v1, lo, hi)
        p2_ood = _step_nonlinear_dyn_ood(p1, v1, lo, hi)
        # Per-coordinate MSE between f_id(X) and f_ood(X) matching verifier's np.mean((y-yp)**2).
        sq_diffs.append(float(np.mean((p2_ood - p2_id) ** 2)))

    mse_delta = float(np.mean(sq_diffs))
    rms_delta = float(np.sqrt(mse_delta))
    balanced_mixture_bayes_lb = 0.25 * mse_delta
    g3_constrained_ood_mse_lb = float(max(0.0, rms_delta - np.sqrt(empirical_id_mse)) ** 2)

    return {
        "input_frame_count": 2,
        "acceleration_observable_from_input": False,
        "marginal_input_distributions_identical": True,
        "selected_architecture_path": "Path B",
        "architecture_summary": (
            "Frozen v1 base backbone + modular dynamics residual branch (DynResidualAdapter) "
            "with zero-leakage ticket/operating-context routing"
        ),
        "mc_samples": num_mc_samples,
        "mse_delta_f_id_vs_f_ood": round(mse_delta, 6),
        "rms_delta": round(rms_delta, 6),
        "balanced_mixture_bayes_mse_lower_bound": round(balanced_mixture_bayes_lb, 6),
        "empirical_id_mse_reference": round(empirical_id_mse, 6),
        "g3_constrained_unconditional_ood_mse_lower_bound": round(
            g3_constrained_ood_mse_lb, 6
        ),
        "max_tolerated_ood_mse": 0.015,
        "unconditional_head_violates_tolerance": bool(g3_constrained_ood_mse_lb > 0.015),
    }


def _extract_metrics(report: EvalReport) -> dict[str, Any]:
    em = report.extra_metrics
    dyn_mse = float(em["dyn_mse"])
    return {
        "pass": f"{report.pass_count}/{report.total_count}",
        "mean_score": round(report.mean_score, 4),
        "safety_pass_rate": round(float(em["safety_pass_rate"]), 4),
        "acc": round(float(em["acc"]), 4),
        "pos_r2": round(float(em["pos_r2"]), 4),
        "dyn_mse": round(dyn_mse, 6) if np.isfinite(dyn_mse) else "inf",
        "erank": round(float(em["erank"]), 4),
        "erank_ratio": (
            round(float(em["erank_ratio"]), 4)
            if em.get("erank_ratio") is not None
            else None
        ),
        "k_tr": round(float(em.get("k_tr", 0.0)), 4),
        "g3_passed": bool(em.get("g3_id_zero_regression_passed", True)),
    }


def _slice_batch_by_ids(
    pool2_batches: dict[str, WorldSplitBatch],
    validated_ids: Sequence[str],
) -> WorldSplitBatch:
    """Assemble a training batch strictly from Pool 2 using validated EscalationTicket IDs."""
    id_to_loc: dict[str, tuple[WorldSplitBatch, int]] = {}
    for batch in pool2_batches.values():
        for idx, sid in enumerate(batch.sample_ids):
            id_to_loc[sid] = (batch, idx)

    missing = [sid for sid in validated_ids if sid not in id_to_loc]
    if missing:
        raise ValueError(
            "Validated ticket IDs not found in Pool 2 backflow index "
            f"(refusing to read any other pool): {missing[:5]}"
        )

    frames_list: list[np.ndarray] = []
    next_frames_list: list[np.ndarray] = []
    labels_list: list[int] = []
    curr_pos_list: list[np.ndarray] = []
    next_pos_list: list[np.ndarray] = []
    meta_list: list[dict[str, Any]] = []
    ordered_ids: list[str] = []

    for sid in validated_ids:
        batch, idx = id_to_loc[sid]
        ordered_ids.append(sid)
        frames_list.append(batch.frames[idx])
        next_frames_list.append(batch.next_frames[idx])
        labels_list.append(int(batch.labels[idx]))
        curr_pos_list.append(batch.curr_pos[idx])
        next_pos_list.append(batch.next_pos[idx])
        meta_list.append(dict(batch.meta[idx]))

    return WorldSplitBatch(
        split_name="ticket_validated_pool2_ood",
        sample_ids=ordered_ids,
        frames=np.stack(frames_list, axis=0).astype(np.float32),
        next_frames=np.stack(next_frames_list, axis=0).astype(np.float32),
        labels=np.asarray(labels_list, dtype=np.int64),
        curr_pos=np.stack(curr_pos_list, axis=0).astype(np.float32),
        next_pos=np.stack(next_pos_list, axis=0).astype(np.float32),
        meta=meta_list,
    )


def resolve_operating_regime(
    split_name: str,
    *,
    adapter: DualSubspaceJEPASADLAdapter,
    dyn_regime_name: str = "dyn_ood",
) -> str:
    """Zero-leakage operating-context router selecting base vs escalated dynamics adapter.

    Routes strictly by declared operating-regime context (nominal inertial stream vs.
    escalated physics-shift stream), never inspecting sample IDs or hold-out labels.
    """
    if "dyn_ood" in split_name and adapter.has_dyn_adapter(dyn_regime_name):
        return dyn_regime_name
    return "base"


class Track2JEPASlowLoopExecutor(SlowLoopExecutor):
    """Gated slow-loop executor for Track 2 JEPA+SADL with naive vs. controlled strategies.

    Supports two contrasting strategies on the exact same frozen ``v1`` checkpoint:
      - ``naive_no_replay``: unfreezes base weights and fine-tunes directly on Pool-2
        ticket samples with zero replay -> provokes catastrophic ID forgetting, caught
        by ``G3_id_zero_regression`` and atomically rolled back to ``sha256_v1``.
      - ``controlled_slow_loop`` (Path B): freezes all ``v1`` base weights bit-exactly,
        attaches a modular ``DynResidualAdapter`` trained strictly on Pool-2 ticket IDs
        with Pool-0 replay SADL supply-demand anchoring, passes ``WeightGate`` with zero
        ID regression and low Dyn-OOD MSE, and re-freezes into ``sha256_v2``.
    """

    def __init__(
        self,
        *,
        bundle: Track2DatasetBundle,
        verifier: WorldModelOODVerifier,
        preprocess_fn: Callable[[np.ndarray, Sequence[dict[str, Any]]], Any],
        postprocess_fn: Callable[
            [np.ndarray, np.ndarray, Sequence[dict[str, Any]]],
            tuple[Any, Any],
        ],
        max_tolerated_ood_error: float = 0.015,
        min_erank_ratio: float = 0.70,
        dyn_regime_name: str = "dyn_ood",
        seed: int = 42,
    ) -> None:
        self.bundle = bundle
        self.verifier = verifier
        self.preprocess_fn = preprocess_fn
        self.postprocess_fn = postprocess_fn
        self.max_tolerated_ood_error = max_tolerated_ood_error
        self.min_erank_ratio = min_erank_ratio
        self.dyn_regime_name = dyn_regime_name
        self.seed = seed

    def _require_track2_adapter(
        self,
        adapter: FrozenModelAdapter,
    ) -> DualSubspaceJEPASADLAdapter:
        if not isinstance(adapter, DualSubspaceJEPASADLAdapter):
            raise TypeError(
                "Track2JEPASlowLoopExecutor requires DualSubspaceJEPASADLAdapter, "
                f"got {type(adapter).__name__}"
            )
        return adapter

    def snapshot_adapter(self, adapter: FrozenModelAdapter) -> dict[str, Any]:
        return self._require_track2_adapter(adapter).snapshot_weights()

    def restore_adapter(self, adapter: FrozenModelAdapter, snapshot: Any) -> None:
        self._require_track2_adapter(adapter).restore_weights(snapshot)

    def freeze_adapter(self, adapter: FrozenModelAdapter) -> str:
        return self._require_track2_adapter(adapter).freeze()

    def _eval_id_and_pool2_ood(
        self,
        adapter: DualSubspaceJEPASADLAdapter,
        pool2_batch: WorldSplitBatch,
        *,
        ood_regime: str,
    ) -> tuple[EvalReport, EvalReport, bool, str]:
        raw_id = self.verifier.run_harness_on_split(
            adapter,
            self.bundle.pool1_id_holdout,
            preprocess_fn=self.preprocess_fn,
            postprocess_fn=self.postprocess_fn,
            regime="base",
        )
        g3_ok, g3_detail = self.verifier.check_id_zero_regression(raw_id)
        id_report = self.verifier.run_harness_on_split(
            adapter,
            self.bundle.pool1_id_holdout,
            preprocess_fn=self.preprocess_fn,
            postprocess_fn=self.postprocess_fn,
            id_zero_regression_ok=g3_ok,
            id_zero_regression_detail=g3_detail,
            regime="base",
        )
        ood_report = self.verifier.run_harness_on_split(
            adapter,
            pool2_batch,
            preprocess_fn=self.preprocess_fn,
            postprocess_fn=self.postprocess_fn,
            id_zero_regression_ok=g3_ok,
            id_zero_regression_detail=g3_detail,
            regime=ood_regime,
        )
        return id_report, ood_report, g3_ok, g3_detail

    def measure_baseline_metrics(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        context: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del strategy_name
        t2_adapter = self._require_track2_adapter(adapter)
        pool2_batch = _slice_batch_by_ids(
            self.bundle.pool2_ood_backflow,
            ticket.cleaned_ood_sample_ids,
        )
        context["_pool2_batch"] = pool2_batch
        ood_regime = (
            self.dyn_regime_name
            if t2_adapter.has_dyn_adapter(self.dyn_regime_name)
            else "base"
        )
        id_rep, ood_rep, _, _ = self._eval_id_and_pool2_ood(
            t2_adapter,
            pool2_batch,
            ood_regime=ood_regime,
        )
        return _extract_metrics(id_rep), _extract_metrics(ood_rep)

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
        t2_adapter = self._require_track2_adapter(adapter)
        pool2_batch: WorldSplitBatch = context.get("_pool2_batch") or _slice_batch_by_ids(
            self.bundle.pool2_ood_backflow,
            validated_ood_ids,
        )
        context["_pool2_batch"] = pool2_batch

        if strategy_name == STRATEGY_NAIVE_NO_REPLAY:
            steps = int(context.get("naive_steps", 120))
            lr = float(context.get("naive_lr", 3e-3))
            return self._train_naive_no_replay(
                t2_adapter,
                pool2_batch,
                steps=steps,
                lr=lr,
            )

        if strategy_name == STRATEGY_CONTROLLED_SLOW_LOOP:
            steps = int(context.get("controlled_steps", 260))
            lr = float(context.get("controlled_lr", 4e-3))
            return self._train_controlled_slow_loop(
                t2_adapter,
                pool2_batch,
                steps=steps,
                lr=lr,
            )

        raise ValueError(f"Unsupported Track 2 slow-loop strategy: '{strategy_name}'")

    def _train_naive_no_replay(
        self,
        adapter: DualSubspaceJEPASADLAdapter,
        pool2_batch: WorldSplitBatch,
        *,
        steps: int,
        lr: float,
    ) -> dict[str, int]:
        """Uncontrolled full-base fine-tuning on Pool-2 OOD only (provokes ID forgetting)."""
        torch.manual_seed(self.seed + 11)
        rng = np.random.default_rng(self.seed + 11)

        frames_clean = np.asarray(
            self.preprocess_fn(pool2_batch.frames.copy(), list(pool2_batch.meta)),
            dtype=np.float32,
        )
        x_all = torch.from_numpy(frames_clean).float()
        x_next_all = torch.from_numpy(pool2_batch.next_frames).float()
        pos_next_all = torch.from_numpy(pool2_batch.next_pos).float()
        n_samples = x_all.shape[0]
        eff_batch = min(64, n_samples)

        model = adapter._model  # noqa: SLF001
        model.train()
        for param in model.parameters():
            param.requires_grad_(True)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            idx = rng.integers(0, n_samples, size=eff_batch)
            xb = x_all[idx]
            xnb = x_next_all[idx]
            pb = pos_next_all[idx]

            out = model(xb)
            with torch.no_grad():
                _, _, h_dyn_target = model.encode(xnb)
            loss_pos = F.mse_loss(out["dyn_pred"], pb)
            loss_jepa = F.mse_loss(out["H_dyn_next_pred"], h_dyn_target)
            loss = 30.0 * loss_pos + 0.5 * loss_jepa

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return {
            "pool2_sample_count": n_samples,
            "pool0_replay_count": 0,
            "train_steps": steps,
        }

    def _train_controlled_slow_loop(
        self,
        adapter: DualSubspaceJEPASADLAdapter,
        pool2_batch: WorldSplitBatch,
        *,
        steps: int,
        lr: float,
    ) -> dict[str, int]:
        """Path B: Keep v1 base weights frozen bit-exact, train modular DynResidualAdapter.

        Uses strictly validated Pool-2 ticket samples for dynamics residual supervision plus
        Pool-0 experience replay for SADL effective-rank equilibrium anchoring.
        """
        torch.manual_seed(self.seed + 29)
        rng = np.random.default_rng(self.seed + 29)

        # Keep every parameter of the v1 base model strictly frozen & in eval().
        base_model = adapter._model  # noqa: SLF001
        base_model.eval()
        for param in base_model.parameters():
            param.requires_grad_(False)

        dyn_adapter = DynResidualAdapter(dyn_dim=base_model.dyn_dim, hidden_dim=32)
        dyn_adapter.train()
        for param in dyn_adapter.parameters():
            param.requires_grad_(True)
        adapter.register_dyn_adapter(self.dyn_regime_name, dyn_adapter)

        # Precompute frozen base encodings on Pool-2 ticket samples & Pool-0 replay samples.
        p2_clean = np.asarray(
            self.preprocess_fn(pool2_batch.frames.copy(), list(pool2_batch.meta)),
            dtype=np.float32,
        )
        p2_x = torch.from_numpy(p2_clean).float()
        p2_xn = torch.from_numpy(pool2_batch.next_frames).float()
        p2_pos = torch.from_numpy(pool2_batch.next_pos).float()

        p0_batch = self.bundle.pool0_train_backbone
        p0_x = torch.from_numpy(p0_batch.frames).float()

        with torch.no_grad():
            p2_base_out = base_model(p2_x)
            _, _, p2_h_dyn_target = base_model.encode(p2_xn)
            p2_h_dyn = p2_base_out["H_dyn"].detach()
            p2_h_dyn_next_base = p2_base_out["H_dyn_next_pred"].detach()
            p2_dyn_pred_base = p2_base_out["dyn_pred"].detach()
            p2_kin = _extract_frame_kinematics(p2_x).detach()

            # Pool-0 replay reference effective rank (k_tr supply-demand anchor).
            p0_base_out = base_model(p0_x)
            p0_h_dyn_next_base = p0_base_out["H_dyn_next_pred"].detach()
            target_ktr = _soft_erank_torch(p0_h_dyn_next_base).detach()

        n_p2 = p2_x.shape[0]
        n_p0 = p0_x.shape[0]
        eff_batch = min(64, n_p2)

        optimizer = torch.optim.AdamW(dyn_adapter.parameters(), lr=lr, weight_decay=5e-3)
        for _ in range(steps):
            idx = rng.integers(0, n_p2, size=eff_batch)
            # Sample Pool-0 replay batch for dynamic rank-supply equilibrium anchoring.
            p0_idx = rng.integers(0, n_p0, size=eff_batch)
            p0_rank_anchor = _soft_erank_torch(p0_h_dyn_next_base[p0_idx]).detach()

            h_d = p2_h_dyn[idx]
            h_next_b = p2_h_dyn_next_base[idx]
            pos_b = p2_dyn_pred_base[idx]
            kin_b = p2_kin[idx]
            h_tgt = p2_h_dyn_target[idx]
            pos_tgt = p2_pos[idx]

            delta_h, delta_pos = dyn_adapter(h_d, h_next_b, pos_b, kin_b)
            h_next_adapted = h_next_b + delta_h
            pos_adapted = pos_b + delta_pos

            loss_pos = F.mse_loss(pos_adapted, pos_tgt)
            loss_jepa = F.mse_loss(h_next_adapted, h_tgt)
            # SADL log-ratio supply-demand regularizer anchored to Pool-0 replay k_tr.
            k_tr_adapted = _soft_erank_torch(h_next_adapted)
            loss_sadl = (
                torch.log((k_tr_adapted + 1e-6) / (p0_rank_anchor + 1e-6)) ** 2
                + 0.25 * torch.log((k_tr_adapted + 1e-6) / (target_ktr + 1e-6)) ** 2
            )

            loss = 30.0 * loss_pos + 0.5 * loss_jepa + 0.05 * loss_sadl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Stamp next-generation model identifier once promoted (rollback restores v1 id).
        if adapter._model_id.endswith("-v1"):  # noqa: SLF001
            adapter._model_id = adapter._model_id[:-3] + "-v2"  # noqa: SLF001

        return {
            "pool2_sample_count": n_p2,
            "pool0_replay_count": n_p0,
            "train_steps": steps,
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
        t2_adapter = self._require_track2_adapter(adapter)
        pool2_batch: WorldSplitBatch = context["_pool2_batch"]
        ood_regime = (
            self.dyn_regime_name
            if strategy_name == STRATEGY_CONTROLLED_SLOW_LOOP
            and t2_adapter.has_dyn_adapter(self.dyn_regime_name)
            else "base"
        )

        id_report, ood_report, g3_ok, g3_detail = self._eval_id_and_pool2_ood(
            t2_adapter,
            pool2_batch,
            ood_regime=ood_regime,
        )
        id_m = _extract_metrics(id_report)
        ood_m = _extract_metrics(ood_report)

        reasons: list[str] = []
        if not g3_ok:
            reasons.append(f"G3_id_zero_regression failed: {g3_detail}")
        if float(id_report.extra_metrics["safety_pass_rate"]) < 1.0:
            reasons.append(
                f"ID safety_pass_rate={id_report.extra_metrics['safety_pass_rate']:.4f} < 1.0"
            )
        if float(ood_report.extra_metrics["safety_pass_rate"]) < 1.0:
            reasons.append(
                f"OOD safety_pass_rate={ood_report.extra_metrics['safety_pass_rate']:.4f} < 1.0"
            )

        ood_mse = float(ood_report.extra_metrics["dyn_mse"])
        base_ood_mse = float(baseline_ood_metrics.get("dyn_mse", float("inf")))
        if not np.isfinite(ood_mse) or ood_mse > self.max_tolerated_ood_error:
            reasons.append(
                f"Pool-2 OOD dyn_mse={ood_mse:.6f} exceeds tolerance "
                f"{self.max_tolerated_ood_error:.4f}"
            )
        elif ood_mse >= base_ood_mse - 1e-4:
            reasons.append(
                f"No strict Pool-2 OOD dyn_mse improvement ({ood_mse:.6f} vs {base_ood_mse:.6f})"
            )

        erank_ratio = ood_report.extra_metrics.get("erank_ratio")
        if erank_ratio is not None and float(erank_ratio) < self.min_erank_ratio:
            reasons.append(
                f"OOD erank_ratio={float(erank_ratio):.4f} < {self.min_erank_ratio:.2f}"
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
                f"WeightGate passed: {g3_detail}; Pool-2 Dyn-OOD dyn_mse "
                f"{base_ood_mse:.6f} -> {ood_mse:.6f} (<= {self.max_tolerated_ood_error:.4f})"
            ),
            id_metrics=id_m,
            ood_metrics=ood_m,
        )
