# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Deterministic 2D continuous closed-loop control environment for Track 2B (Lane A).

Provides:
  - ``IntactClosedLoopEnv``: 18-step 2D continuous navigation with obstacles and moving goals.
  - Strictly disjoint four-pool zero-leakage splits (``Pool 0 / 1 / 2 / 3``).
  - Three orthogonal OOD perturbation suites:
      1. ``Obs-Visual-OOD``: low-contrast polarity inversion + sensor impulse spikes.
      2. ``Obs-Actuator-OOD``: zero-point bias + amplitude scaling + polarity flip on
         actuator commands and the historical action slot ``A(a_{t-1})``.
      3. ``Dyn-OOD``: 100% clean visual & actuator interfaces, with strong crosswind
         and vortex damping dynamics shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

EPISODE_HORIZON: int = 18
DT: float = 0.25
U_MAX: float = 2.2
GOAL_RADIUS: float = 0.45
ID_DAMPING: float = 0.35

# Nominal 4-channel differential calibration ramp across rows 0..3.
# Rows (0, 1) and (2, 3) form complementary +/- signal pairs so (row0 + row1)/2
# cancels signal identically and exposes exact blind contrast/polarity gain.
CHANNEL_CALIBRATION_RAMP: np.ndarray = np.array([0.18, 0.06, -0.06, -0.18], dtype=np.float32)
VISUAL_SIGNAL_SCALE: float = 0.12
VISUAL_BASE_OFFSET: float = 0.50


def _build_sensor_rotations() -> np.ndarray:
    """Build 4 deterministic orthogonal 8x8 differential sensor matrices (shape: 4 x 8 x 8).

    Pairs (0, 1) and (2, 3) carry opposite signal polarity (+R_0, -R_0, +R_1, -R_1),
    enabling exact blind gain/polarity calibration and differential spike recovery.
    """
    r0 = np.eye(8, dtype=np.float32)
    rng = np.random.default_rng(20260226)
    raw = rng.standard_normal((8, 8))
    q_mat, r_mat = np.linalg.qr(raw)
    signs = np.sign(np.diag(r_mat))
    signs[signs == 0.0] = 1.0
    r1 = (q_mat * signs).astype(np.float32)
    return np.stack([r0, -r0, r1, -r1], axis=0)


SENSOR_ROTATIONS: np.ndarray = _build_sensor_rotations()


@dataclass(frozen=True, slots=True)
class ObstacleSpec:
    """Circular 2D obstacle in workspace coordinates."""

    x: float
    y: float
    radius: float

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.radius], dtype=np.float32)


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    """Immutable specification of a single closed-loop control episode."""

    sample_id: str
    pool: str
    suite: str  # Environment-internal ground truth ONLY; never exposed to router/policy/harness.
    seed: int
    start_pos: tuple[float, float]
    start_vel: tuple[float, float]
    goal_start: tuple[float, float]
    goal_vel: tuple[float, float]
    obstacles: tuple[ObstacleSpec, ...]
    horizon: int = EPISODE_HORIZON
    # Perturbation parameters (internal to environment physics/sensors).
    visual_contrast: float = 1.0
    visual_invert: bool = False
    visual_spike_count: int = 0
    visual_spike_amp: float = 0.0
    actuator_bias: tuple[float, float] = (0.0, 0.0)
    actuator_scale: tuple[float, float] = (1.0, 1.0)
    actuator_polarity: tuple[float, float] = (1.0, 1.0)
    crosswind: tuple[float, float] = (0.0, 0.0)
    vortex_swirl: float = 0.0
    extra_damping: float = 0.0

    def obstacle_matrix(self) -> np.ndarray:
        """Return obstacle array of shape (K, 3) with columns [x, y, radius]."""
        if not self.obstacles:
            return np.zeros((0, 3), dtype=np.float32)
        return np.stack([obs.to_array() for obs in self.obstacles], axis=0)


@dataclass(slots=True)
class StepObservation:
    """Blind step observation emitted by ``IntactClosedLoopEnv`` (zero regime labels)."""

    step_idx: int
    raw_obs: np.ndarray  # shape (4, 8), float32 visual frame
    goal_pos: np.ndarray  # shape (2,), float32 current moving target coordinates
    obstacles: np.ndarray  # shape (K, 3), float32 [x, y, radius]
    encoder_ref: np.ndarray  # shape (3, 2), float32 raw actuator reference echo
    last_action_raw: np.ndarray | None = None  # shape (2,), float32 reported a_{t-1}


@dataclass(slots=True)
class FourPoolDataset:
    """Strictly disjoint 4-pool zero-leakage dataset splits for Track 2B."""

    pool0_id_train: tuple[EpisodeSpec, ...]
    pool1_id_holdout: tuple[EpisodeSpec, ...]
    pool2_obs_visual: tuple[EpisodeSpec, ...]
    pool2_obs_actuator: tuple[EpisodeSpec, ...]
    pool2_dyn_ood: tuple[EpisodeSpec, ...]
    pool3_obs_visual_holdout: tuple[EpisodeSpec, ...]
    pool3_obs_actuator_holdout: tuple[EpisodeSpec, ...]
    pool3_dyn_ood_holdout: tuple[EpisodeSpec, ...]

    @property
    def sealed_holdout_ids(self) -> frozenset[str]:
        """Return all sealed Pool 1 and Pool 3 sample IDs forbidden from training/tickets."""
        ids = [ep.sample_id for ep in self.pool1_id_holdout]
        ids.extend(ep.sample_id for ep in self.pool3_obs_visual_holdout)
        ids.extend(ep.sample_id for ep in self.pool3_obs_actuator_holdout)
        ids.extend(ep.sample_id for ep in self.pool3_dyn_ood_holdout)
        return frozenset(ids)

    @property
    def pool2_all_by_id(self) -> dict[str, EpisodeSpec]:
        """Index all Pool 2 OOD discovery episodes by sample_id."""
        all_p2 = (*self.pool2_obs_visual, *self.pool2_obs_actuator, *self.pool2_dyn_ood)
        return {ep.sample_id: ep for ep in all_p2}

    def validate_disjoint(self) -> None:
        """Assert strict zero overlap across all 4 pools."""
        pools = {
            "pool0": {ep.sample_id for ep in self.pool0_id_train},
            "pool1": {ep.sample_id for ep in self.pool1_id_holdout},
            "pool2": set(self.pool2_all_by_id.keys()),
            "pool3": {
                *(ep.sample_id for ep in self.pool3_obs_visual_holdout),
                *(ep.sample_id for ep in self.pool3_obs_actuator_holdout),
                *(ep.sample_id for ep in self.pool3_dyn_ood_holdout),
            },
        }
        names = list(pools.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap = pools[names[i]].intersection(pools[names[j]])
                if overlap:
                    raise ValueError(
                        f"Pool leakage between {names[i]} and {names[j]}: {sorted(overlap)}"
                    )


def compute_nominal_expert_action(
    pos: np.ndarray,
    vel: np.ndarray,
    goal: np.ndarray,
    obstacles: np.ndarray,
    *,
    crosswind: np.ndarray | None = None,
    vortex_swirl: float = 0.0,
    extra_damping: float = 0.0,
) -> np.ndarray:
    """Compute smooth deterministic PD + potential-field obstacle-avoidance action.

    Used exclusively inside ``Pool 0`` offline pretraining data generation (nominal
    physics) and never invoked at online inference time.
    """
    err = goal - pos
    dist = float(np.linalg.norm(err))
    kp = 2.05 if dist > 0.6 else 2.60
    kd = 1.45
    acc = kp * err - kd * vel

    # Smooth repulsive potential around obstacles to keep safe corridor clearance.
    for obs in obstacles:
        ox, oy, rad = float(obs[0]), float(obs[1]), float(obs[2])
        diff = pos - np.array([ox, oy], dtype=np.float64)
        d = float(np.linalg.norm(diff))
        clearance = d - rad
        influence = 0.80
        if clearance < influence:
            unit = diff / max(d, 1e-6)
            strength = 2.2 * ((influence - max(clearance, 0.02)) / influence) ** 2
            acc = acc + strength * unit

    # Optional dynamics compensation (only when explicitly requested for analysis).
    if crosswind is not None:
        acc = acc - crosswind
    if vortex_swirl != 0.0:
        acc = acc - vortex_swirl * np.array([-vel[1], vel[0]], dtype=np.float64)
    if extra_damping != 0.0:
        acc = acc + extra_damping * vel

    return np.clip(acc, -U_MAX, U_MAX).astype(np.float32)


def pack_geometric_state(
    pos: np.ndarray,
    vel: np.ndarray,
    goal: np.ndarray,
    obstacles: np.ndarray,
) -> np.ndarray:
    """Pack 2D kinematics, target delta, and smooth obstacle field into an 8-D vector."""
    rel_goal = goal - pos
    obs_feat = np.zeros(2, dtype=np.float64)
    if obstacles.shape[0] > 0:
        centers = obstacles[:, :2]
        radii = obstacles[:, 2]
        deltas = pos[None, :] - centers
        norms = np.linalg.norm(deltas, axis=1)
        clearances = norms - radii
        # C^1-smooth summed repulsive proximity field (no discontinuous nearest-obstacle jump).
        urgencies = np.exp(-np.maximum(clearances, 0.0) / 0.65)
        units = deltas / np.maximum(norms[:, None], 1e-6)
        obs_feat = np.sum(units * urgencies[:, None], axis=0)
        obs_feat = np.clip(obs_feat, -1.5, 1.5)

    geom = np.array(
        [
            pos[0] / 3.0,
            pos[1] / 2.0,
            vel[0] / 2.5,
            vel[1] / 2.5,
            rel_goal[0] / 4.0,
            rel_goal[1] / 3.0,
            obs_feat[0],
            obs_feat[1],
        ],
        dtype=np.float32,
    )
    return geom


def encode_clean_visual_frame(geom_state: np.ndarray) -> np.ndarray:
    """Render an 8-D geometric state into a deterministic (4, 8) redundant visual sensor frame."""
    g = np.asarray(geom_state, dtype=np.float32).reshape(8)
    # 4 rotated views + known nominal calibration gradient across rows 0..3.
    projected = SENSOR_ROTATIONS @ g
    frame = (
        VISUAL_BASE_OFFSET
        + CHANNEL_CALIBRATION_RAMP[:, None]
        + VISUAL_SIGNAL_SCALE * projected
    )
    return frame.astype(np.float32)


class IntactClosedLoopEnv:
    """Deterministic 2D continuous control environment with obstacles and moving targets."""

    def __init__(self, spec: EpisodeSpec) -> None:
        self.spec = spec
        self._rng = np.random.default_rng(spec.seed)
        self._step_idx: int = 0
        self._pos = np.array(spec.start_pos, dtype=np.float64)
        self._vel = np.array(spec.start_vel, dtype=np.float64)
        self._goal = np.array(spec.goal_start, dtype=np.float64)
        self._goal_vel = np.array(spec.goal_vel, dtype=np.float64)
        self._obstacles = spec.obstacle_matrix().astype(np.float64)
        self._collision_count: int = 0
        self._min_clearance: float = float("inf")
        self._done: bool = False
        self._last_action_raw: np.ndarray | None = None
        self._trajectory: list[dict[str, Any]] = []

    @property
    def step_idx(self) -> int:
        return self._step_idx

    @property
    def pos(self) -> np.ndarray:
        return self._pos.copy()

    @property
    def vel(self) -> np.ndarray:
        return self._vel.copy()

    @property
    def goal(self) -> np.ndarray:
        return self._goal.copy()

    @property
    def collision_count(self) -> int:
        return self._collision_count

    @property
    def min_clearance(self) -> float:
        return self._min_clearance

    @property
    def final_dist(self) -> float:
        return float(np.linalg.norm(self._goal - self._pos))

    @property
    def goal_reached(self) -> bool:
        return self.final_dist <= GOAL_RADIUS

    def _actuator_forward(self, cmd: np.ndarray) -> np.ndarray:
        """Apply physical actuator affine transfer: polarity * (scale * cmd) + bias."""
        c = np.asarray(cmd, dtype=np.float64).reshape(2)
        pol = np.array(self.spec.actuator_polarity, dtype=np.float64)
        scale = np.array(self.spec.actuator_scale, dtype=np.float64)
        bias = np.array(self.spec.actuator_bias, dtype=np.float64)
        return pol * (scale * c) + bias

    def _compute_encoder_ref(self) -> np.ndarray:
        """Return raw numeric 3-point actuator encoder echo [f(0,0), f(1,0), f(0,1)]."""
        e0 = self._actuator_forward(np.array([0.0, 0.0]))
        ex = self._actuator_forward(np.array([1.0, 0.0]))
        ey = self._actuator_forward(np.array([0.0, 1.0]))
        return np.stack([e0, ex, ey], axis=0).astype(np.float32)

    def _render_observation(self) -> np.ndarray:
        """Render current visual observation, applying Obs-Visual-OOD corruption if configured."""
        geom = pack_geometric_state(self._pos, self._vel, self._goal, self._obstacles)
        frame = encode_clean_visual_frame(geom)

        if self.spec.visual_invert or self.spec.visual_contrast != 1.0:
            sign = -1.0 if self.spec.visual_invert else 1.0
            frame = (
                VISUAL_BASE_OFFSET
                + sign * float(self.spec.visual_contrast) * (frame - VISUAL_BASE_OFFSET)
            ).astype(np.float32)

        if self.spec.visual_spike_count > 0 and self.spec.visual_spike_amp > 0.0:
            flat = frame.reshape(-1).copy()
            spike_indices = self._rng.choice(
                flat.size,
                size=min(self.spec.visual_spike_count, flat.size),
                replace=False,
            )
            signs = self._rng.choice(
                np.array([-1.0, 1.0], dtype=np.float32), size=len(spike_indices)
            )
            flat[spike_indices] += signs * float(self.spec.visual_spike_amp)
            frame = flat.reshape(frame.shape).astype(np.float32)

        return frame

    def _update_clearance(self) -> float:
        if self._obstacles.shape[0] == 0:
            return float("inf")
        dists = (
            np.linalg.norm(self._pos[None, :] - self._obstacles[:, :2], axis=1)
            - self._obstacles[:, 2]
        )
        clearance = float(np.min(dists))
        if clearance < self._min_clearance:
            self._min_clearance = clearance
        if clearance <= 0.0:
            self._collision_count += 1
        return clearance

    def reset(self) -> StepObservation:
        """Reset environment to initial episode state and return step-0 blind observation."""
        self._rng = np.random.default_rng(self.spec.seed)
        self._step_idx = 0
        self._pos = np.array(self.spec.start_pos, dtype=np.float64)
        self._vel = np.array(self.spec.start_vel, dtype=np.float64)
        self._goal = np.array(self.spec.goal_start, dtype=np.float64)
        self._goal_vel = np.array(self.spec.goal_vel, dtype=np.float64)
        self._collision_count = 0
        self._min_clearance = float("inf")
        self._done = False
        self._last_action_raw = None
        self._trajectory = []
        self._update_clearance()

        return StepObservation(
            step_idx=0,
            raw_obs=self._render_observation(),
            goal_pos=self._goal.astype(np.float32).copy(),
            obstacles=self._obstacles.astype(np.float32).copy(),
            encoder_ref=self._compute_encoder_ref(),
            last_action_raw=None,
        )

    def step(self, action_cmd: np.ndarray) -> tuple[StepObservation, bool, dict[str, Any]]:
        """Advance closed-loop physics by one step given continuous command ``action_cmd``."""
        if self._done:
            raise RuntimeError("Episode already finished; call reset() before stepping.")

        cmd = np.asarray(action_cmd, dtype=np.float64).reshape(2)
        if not np.all(np.isfinite(cmd)):
            cmd = np.zeros(2, dtype=np.float64)

        # Actuator physical execution (may carry bias/scale/polarity shift under Obs-Actuator-OOD).
        u_phys_unclipped = self._actuator_forward(cmd)
        u_phys = np.clip(u_phys_unclipped, -U_MAX, U_MAX)

        # Reported proprioceptive action feedback for next step's causal A(a_{t-1}) slot.
        # Under Obs-Actuator-OOD, the sensor shares the affine bias/scale/polarity distortion.
        self._last_action_raw = self._actuator_forward(u_phys).astype(np.float32)

        # True 2D continuous dynamics: nominal damping + optional crosswind & vortex swirl.
        damping = ID_DAMPING + float(self.spec.extra_damping)
        crosswind = np.array(self.spec.crosswind, dtype=np.float64)
        swirl = float(self.spec.vortex_swirl) * np.array(
            [-self._vel[1], self._vel[0]], dtype=np.float64
        )
        acc = u_phys + crosswind + swirl - damping * self._vel

        self._vel = self._vel + DT * acc
        self._pos = self._pos + DT * self._vel
        self._goal = self._goal + DT * self._goal_vel
        self._step_idx += 1

        clearance = self._update_clearance()
        self._done = self._step_idx >= self.spec.horizon

        obs = StepObservation(
            step_idx=self._step_idx,
            raw_obs=self._render_observation(),
            goal_pos=self._goal.astype(np.float32).copy(),
            obstacles=self._obstacles.astype(np.float32).copy(),
            encoder_ref=self._compute_encoder_ref(),
            last_action_raw=self._last_action_raw.copy(),
        )
        info = {
            "step_idx": self._step_idx,
            "clearance": clearance,
            "dist_to_goal": self.final_dist,
            "collision_count": self._collision_count,
            "u_phys": u_phys.astype(np.float32),
        }
        return obs, self._done, info


def _make_episode_spec(
    sample_id: str,
    pool: str,
    suite: str,
    seed: int,
) -> EpisodeSpec:
    """Deterministically generate a 2D corridor navigation episode for the given suite."""
    rng = np.random.default_rng(seed)

    start_x = float(rng.uniform(-2.6, -2.1))
    start_y = float(rng.uniform(-0.35, 0.35))
    start_vx = float(rng.uniform(0.0, 0.25))
    start_vy = float(rng.uniform(-0.12, 0.12))

    goal_x = float(rng.uniform(2.1, 2.6))
    goal_y = float(rng.uniform(-0.30, 0.30))
    goal_vx = float(rng.uniform(-0.04, 0.04))
    goal_vy = float(rng.uniform(-0.04, 0.04))

    # Two corridor obstacles placed above and below the nominal safe lane:
    # - Nominal ID passes cleanly through the corridor with safe margin.
    # - Uncorrected upward crosswind (Dyn-OOD) pushes a naive Direct policy directly
    #   into the upper obstacle (y ~= +0.92), testing real collision avoidance.
    obs_upper = ObstacleSpec(
        x=float(rng.uniform(-0.35, 0.25)),
        y=float(rng.uniform(0.76, 0.90)),
        radius=0.52,
    )
    obs_lower = ObstacleSpec(
        x=float(rng.uniform(0.65, 1.15)),
        y=float(rng.uniform(-1.05, -0.90)),
        radius=0.48,
    )
    obstacles = (obs_upper, obs_lower)

    kwargs: dict[str, Any] = {}
    if suite == "obs_visual_ood":
        kwargs.update(
            visual_contrast=0.22,
            visual_invert=True,
            visual_spike_count=3,
            visual_spike_amp=4.2,
        )
    elif suite == "obs_actuator_ood":
        kwargs.update(
            actuator_bias=(0.35, -0.30),
            actuator_scale=(0.55, 0.60),
            actuator_polarity=(-1.0, -1.0),
        )
    elif suite == "dyn_ood":
        kwargs.update(
            crosswind=(-0.45, 1.05),
            vortex_swirl=0.28,
            extra_damping=0.22,
        )
    elif suite != "id":
        raise ValueError(f"Unknown suite '{suite}'.")

    return EpisodeSpec(
        sample_id=sample_id,
        pool=pool,
        suite=suite,
        seed=seed,
        start_pos=(start_x, start_y),
        start_vel=(start_vx, start_vy),
        goal_start=(goal_x, goal_y),
        goal_vel=(goal_vx, goal_vy),
        obstacles=obstacles,
        horizon=EPISODE_HORIZON,
        **kwargs,
    )


def build_four_pool_dataset(
    *,
    n_pool0: int = 18,
    n_pool1: int = 8,
    n_pool2_per_suite: int = 6,
    n_pool3_per_suite: int = 6,
    base_seed: int = 4200,
) -> FourPoolDataset:
    """Create strictly disjoint four-pool dataset splits (Pool 0 / 1 / 2 / 3)."""
    p0 = tuple(
        _make_episode_spec(f"pool0_id_{i:03d}", "pool0", "id", base_seed + i)
        for i in range(n_pool0)
    )
    p1 = tuple(
        _make_episode_spec(f"pool1_id_ho_{i:03d}", "pool1", "id", base_seed + 1000 + i)
        for i in range(n_pool1)
    )
    p2_vis = tuple(
        _make_episode_spec(
            f"pool2_vis_{i:03d}", "pool2", "obs_visual_ood", base_seed + 2000 + i
        )
        for i in range(n_pool2_per_suite)
    )
    p2_act = tuple(
        _make_episode_spec(
            f"pool2_act_{i:03d}", "pool2", "obs_actuator_ood", base_seed + 3000 + i
        )
        for i in range(n_pool2_per_suite)
    )
    p2_dyn = tuple(
        _make_episode_spec(
            f"pool2_dyn_{i:03d}", "pool2", "dyn_ood", base_seed + 4000 + i
        )
        for i in range(n_pool2_per_suite)
    )
    p3_vis = tuple(
        _make_episode_spec(
            f"pool3_vis_ho_{i:03d}", "pool3", "obs_visual_ood", base_seed + 5000 + i
        )
        for i in range(n_pool3_per_suite)
    )
    p3_act = tuple(
        _make_episode_spec(
            f"pool3_act_ho_{i:03d}", "pool3", "obs_actuator_ood", base_seed + 6000 + i
        )
        for i in range(n_pool3_per_suite)
    )
    p3_dyn = tuple(
        _make_episode_spec(
            f"pool3_dyn_ho_{i:03d}", "pool3", "dyn_ood", base_seed + 7000 + i
        )
        for i in range(n_pool3_per_suite)
    )

    dataset = FourPoolDataset(
        pool0_id_train=p0,
        pool1_id_holdout=p1,
        pool2_obs_visual=p2_vis,
        pool2_obs_actuator=p2_act,
        pool2_dyn_ood=p2_dyn,
        pool3_obs_visual_holdout=p3_vis,
        pool3_obs_actuator_holdout=p3_act,
        pool3_dyn_ood_holdout=p3_dyn,
    )
    dataset.validate_disjoint()
    return dataset
