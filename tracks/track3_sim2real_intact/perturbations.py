# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Deterministic, auditable Sim-to-Real hardware interface perturbation suite for Track 3.

Covers four core tabletop manipulation (Push-T / Cube) Sim-to-Real mismatch families:
  1. ``cam_photometric_shift``: illumination color-temperature / exposure / gamma distortion.
  2. ``cam_extrinsic_crop_jitter``: camera mount shift / zoom / small rotation viewport drift.
  3. ``actuator_history_mismatch``: INTACT action-history slot ``A(a_{t-1})`` bias, scale,
     polarity inversion, and 1-step communication delay (strictly preserving causal indices).
  4. ``physical_friction_mass_shift``: true contact dynamics shift (clean camera & actuator
     interfaces, mutated object friction/mass/slip) designed to trigger ``EscalationTicket``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from phys_harness.intent_adapter import validate_causal_history

PERTURBATION_NAMES: tuple[str, ...] = (
    "cam_photometric_shift",
    "cam_extrinsic_crop_jitter",
    "actuator_history_mismatch",
    "physical_friction_mass_shift",
)

INTERFACE_TAX_PERTURBATIONS: tuple[str, ...] = (
    "cam_photometric_shift",
    "cam_extrinsic_crop_jitter",
    "actuator_history_mismatch",
)


@dataclass(slots=True)
class PhotometricShiftConfig:
    """Parameters for deterministic camera photometric / color-temperature distortion."""

    channel_gains: tuple[float, float, float] = (1.28, 0.72, 0.34)
    exposure_scale: float = 0.42
    gamma: float = 2.05
    color_mix_alpha: float = 0.58
    ambient_bias: tuple[float, float, float] = (0.14, 0.11, 0.08)
    color_temp_kelvin: int = 3100

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_gains": list(self.channel_gains),
            "exposure_scale": float(self.exposure_scale),
            "gamma": float(self.gamma),
            "color_mix_alpha": float(self.color_mix_alpha),
            "ambient_bias": list(self.ambient_bias),
            "color_temp_kelvin": int(self.color_temp_kelvin),
        }

    def color_matrix(self) -> np.ndarray:
        """Return invertible 3x3 RGB color-temperature + channel-mixing matrix."""
        a = float(self.color_mix_alpha)
        # Mix toward warm luminance while keeping matrix strictly invertible.
        luma = np.array(
            [
                [0.50, 0.35, 0.15],
                [0.45, 0.40, 0.15],
                [0.40, 0.35, 0.25],
            ],
            dtype=np.float64,
        )
        mix = (1.0 - a) * np.eye(3, dtype=np.float64) + a * luma
        gains = np.diag(np.asarray(self.channel_gains, dtype=np.float64))
        return gains @ mix


@dataclass(slots=True)
class ExtrinsicCropJitterConfig:
    """Parameters for deterministic camera extrinsic mount drift (shift, zoom, rotation)."""

    shift_x: float = 3.2
    shift_y: float = -2.6
    zoom: float = 0.65
    angle_deg: float = 28.0
    border_fill: float | None = None
    mount_id: str = "wrist_overhead_mount_revB"

    def to_dict(self) -> dict[str, Any]:
        return {
            "shift_x": float(self.shift_x),
            "shift_y": float(self.shift_y),
            "zoom": float(self.zoom),
            "angle_deg": float(self.angle_deg),
            "border_fill": float(self.border_fill) if self.border_fill is not None else None,
            "mount_id": self.mount_id,
        }


@dataclass(slots=True)
class ActuatorHistoryMismatchConfig:
    """Parameters for INTACT historical action slot A(a_{t-1}) & actuator interface drift."""

    zero_offset: tuple[float, float] = (0.16, -0.14)
    amplitude_scale: tuple[float, float] = (1.60, 0.58)
    polarity_sign: tuple[float, float] = (-1.0, 1.0)
    delay_steps: int = 1
    bus_id: str = "can_fd_arm_bus_0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "zero_offset": list(self.zero_offset),
            "amplitude_scale": list(self.amplitude_scale),
            "polarity_sign": list(self.polarity_sign),
            "delay_steps": int(self.delay_steps),
            "bus_id": self.bus_id,
        }


@dataclass(slots=True)
class PhysicalDynamicsShiftConfig:
    """Parameters for true contact-dynamics shift (friction / mass / slip mutation)."""

    friction_scale: float = 3.2
    mass_scale: float = 2.9
    contact_slip_bias: tuple[float, float] = (-0.16, 0.19)
    surface_id: str = "high_friction_silicone_mat"

    def to_dict(self) -> dict[str, Any]:
        return {
            "friction_scale": float(self.friction_scale),
            "mass_scale": float(self.mass_scale),
            "contact_slip_bias": list(self.contact_slip_bias),
            "surface_id": self.surface_id,
        }


def apply_affine_viewport_warp(
    image: np.ndarray,
    *,
    shift_x: float,
    shift_y: float,
    zoom: float,
    angle_deg: float,
    border_fill: float | None = None,
) -> np.ndarray:
    """Pure-NumPy deterministic 2D bilinear affine viewport transform on (H, W, C) arrays.

    Maps canonical input coordinates ``(x_in, y_in)`` to perturbed output coordinates via:
        ``x_out = zoom * (cos(theta) * (x_in - cx) - sin(theta) * (y_in - cy)) + cx + shift_x``
        ``y_out = zoom * (sin(theta) * (x_in - cx) + cos(theta) * (y_in - cy)) + cy + shift_y``
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image (H, W, C), got shape {arr.shape}.")
    h, w, c = arr.shape
    if h == 0 or w == 0 or c == 0:
        return arr.copy()
    safe_zoom = float(zoom) if abs(float(zoom)) > 1e-6 else 1.0

    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    theta = math.radians(float(angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )
    dx = (xs - cx - float(shift_x)) / safe_zoom
    dy = (ys - cy - float(shift_y)) / safe_zoom
    src_x = cos_t * dx + sin_t * dy + cx
    src_y = -sin_t * dx + cos_t * dy + cy

    return _bilinear_sample(arr, src_x, src_y, border_fill=border_fill)


def invert_affine_viewport_warp(
    image: np.ndarray,
    *,
    shift_x: float,
    shift_y: float,
    zoom: float,
    angle_deg: float,
) -> np.ndarray:
    """Exact inverse of ``apply_affine_viewport_warp`` via pure-NumPy bilinear resampling."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D image (H, W, C), got shape {arr.shape}.")
    h, w, c = arr.shape
    if h == 0 or w == 0 or c == 0:
        return arr.copy()
    safe_zoom = float(zoom) if abs(float(zoom)) > 1e-6 else 1.0

    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    theta = math.radians(float(angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )
    dx = xs - cx
    dy = ys - cy
    rx = cos_t * dx - sin_t * dy
    ry = sin_t * dx + cos_t * dy
    src_x = safe_zoom * rx + cx + float(shift_x)
    src_y = safe_zoom * ry + cy + float(shift_y)

    return _bilinear_sample(arr, src_x, src_y, border_fill=None)


def _bilinear_sample(
    arr: np.ndarray,
    src_x: np.ndarray,
    src_y: np.ndarray,
    *,
    border_fill: float | None,
) -> np.ndarray:
    """Vectorized bilinear interpolation with optional constant out-of-bounds fill."""
    h, w, _ = arr.shape
    in_bounds = (src_x >= 0.0) & (src_x <= (w - 1)) & (src_y >= 0.0) & (src_y <= (h - 1))

    x_clamped = np.clip(src_x, 0.0, float(w - 1))
    y_clamped = np.clip(src_y, 0.0, float(h - 1))

    x0 = np.floor(x_clamped).astype(np.int64)
    y0 = np.floor(y_clamped).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (x_clamped - x0)[..., None].astype(np.float32)
    wy = (y_clamped - y0)[..., None].astype(np.float32)

    top_left = arr[y0, x0]
    top_right = arr[y0, x1]
    bot_left = arr[y1, x0]
    bot_right = arr[y1, x1]

    out = (
        top_left * (1.0 - wx) * (1.0 - wy)
        + top_right * wx * (1.0 - wy)
        + bot_left * (1.0 - wx) * wy
        + bot_right * wx * wy
    )
    if border_fill is not None:
        out = np.where(in_bounds[..., None], out, np.float32(border_fill))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@dataclass(slots=True)
class TabletopTransitionSample:
    """Single auditable tabletop manipulation step for Sim-to-Real stress testing."""

    sample_id: str
    scenario: str
    step_idx: int
    obs: np.ndarray
    goal_obs: np.ndarray
    clean_obs: np.ndarray
    action_history: list[np.ndarray]
    history_indices: list[int]
    history_action_ids: list[str]
    target_action_id: str
    oracle_action: np.ndarray
    state: np.ndarray
    goal_state: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


class TabletopPushTEnv:
    """Lightweight deterministic tabletop Push-T / Cube kinematics + RGB renderer.

    State vector: ``[ee_x, ee_y, obj_x, obj_y]`` in normalized workspace ``[-0.75, 0.75]``.
    Action vector: ``[vx, vy]`` end-effector velocity command in ``[-1.0, 1.0]``.
    Rendered frame: ``(image_size, image_size, 3)`` float32 RGB in ``[0, 1]``.
    """

    def __init__(
        self,
        *,
        image_size: int = 24,
        dt: float = 0.25,
        task_name: str = "push_t",
    ) -> None:
        self.image_size = int(image_size)
        self.dt = float(dt)
        self.task_name = task_name
        coords = np.linspace(-1.0, 1.0, self.image_size, dtype=np.float32)
        self._grid_y, self._grid_x = np.meshgrid(coords, coords, indexing="ij")
        # Subtle multi-frequency tabletop calibration texture so clean ID visual rank is rich.
        self._bg_r = 0.14 + 0.06 * np.sin(3.0 * math.pi * self._grid_x) * np.cos(
            2.0 * math.pi * self._grid_y
        )
        self._bg_g = 0.16 + 0.06 * np.cos(2.5 * math.pi * self._grid_x + 0.4) * np.sin(
            3.0 * math.pi * self._grid_y
        )
        self._bg_b = 0.18 + 0.06 * np.sin(2.0 * math.pi * (self._grid_x - self._grid_y))

    def render_state(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
    ) -> np.ndarray:
        """Deterministically render tabletop Push-T / Cube RGB image from continuous state."""
        ee_x, ee_y, obj_x, obj_y = [float(v) for v in state[:4]]
        goal_x, goal_y = float(goal_state[2]), float(goal_state[3])

        gx = self._grid_x
        gy = self._grid_y

        # Red channel: end-effector pusher disc.
        ee_blob = np.exp(-((gx - ee_x) ** 2 + (gy - ee_y) ** 2) / (2.0 * 0.16**2))
        # Blue channel: T-block / Cube object (stem + crossbar for Push-T geometry).
        obj_stem = np.exp(-((gx - obj_x) ** 2 + (gy - obj_y) ** 2) / (2.0 * 0.18**2))
        obj_bar = 0.65 * np.exp(
            -((gx - (obj_x + 0.12)) ** 2 + (gy - (obj_y - 0.08)) ** 2) / (2.0 * 0.14**2)
        )
        obj_blob = np.clip(obj_stem + obj_bar, 0.0, 1.0)
        # Green channel: target goal zone + corner tabletop fiducials.
        goal_blob = np.exp(-((gx - goal_x) ** 2 + (gy - goal_y) ** 2) / (2.0 * 0.17**2))
        fiducial = (
            0.35 * np.exp(-((gx + 0.80) ** 2 + (gy + 0.80) ** 2) / (2.0 * 0.11**2))
            + 0.35 * np.exp(-((gx - 0.80) ** 2 + (gy - 0.80) ** 2) / (2.0 * 0.11**2))
        )

        img = np.stack(
            [
                np.clip(self._bg_r + 0.78 * ee_blob + 0.12 * fiducial, 0.0, 1.0),
                np.clip(self._bg_g + 0.74 * goal_blob + 0.22 * fiducial, 0.0, 1.0),
                np.clip(self._bg_b + 0.80 * obj_blob, 0.0, 1.0),
            ],
            axis=-1,
        )
        return img.astype(np.float32)

    def nominal_step_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Advance tabletop Push-T state under nominal (ID) physical dynamics."""
        s = np.asarray(state, dtype=np.float64)
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        ee_x, ee_y, obj_x, obj_y = s[0], s[1], s[2], s[3]

        ee_x_next = float(np.clip(ee_x + self.dt * a[0], -0.78, 0.78))
        ee_y_next = float(np.clip(ee_y + self.dt * a[1], -0.78, 0.78))

        # Smooth contact coupling between pusher and tabletop block.
        dist_sq = (ee_x - obj_x) ** 2 + (ee_y - obj_y) ** 2
        contact_gain = 0.55 + 0.35 * math.exp(-dist_sq / 0.35)
        obj_x_next = float(np.clip(obj_x + self.dt * contact_gain * a[0], -0.75, 0.75))
        obj_y_next = float(np.clip(obj_y + self.dt * contact_gain * a[1], -0.75, 0.75))
        return np.array([ee_x_next, ee_y_next, obj_x_next, obj_y_next], dtype=np.float32)

    def perturbed_step_state(
        self,
        state: np.ndarray,
        action: np.ndarray,
        *,
        dynamics_shift: PhysicalDynamicsShiftConfig | None = None,
    ) -> np.ndarray:
        """Advance state under nominal or mutated friction/mass/slip dynamics."""
        if dynamics_shift is None:
            return self.nominal_step_state(state, action)

        s = np.asarray(state, dtype=np.float64)
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        ee_x, ee_y, obj_x, obj_y = s[0], s[1], s[2], s[3]

        # Higher friction/mass resists end-effector and block motion + introduces lateral slip.
        eff_inertia = max(float(dynamics_shift.mass_scale), 0.25)
        eff_friction = max(float(dynamics_shift.friction_scale), 0.25)
        damping = 1.0 / (0.35 + 0.65 * eff_friction)
        obj_mobility = 1.0 / (0.30 + 0.70 * eff_inertia * math.sqrt(eff_friction))
        slip_x, slip_y = dynamics_shift.contact_slip_bias

        ee_x_next = float(np.clip(ee_x + self.dt * (damping * a[0] + slip_x), -0.78, 0.78))
        ee_y_next = float(np.clip(ee_y + self.dt * (damping * a[1] + slip_y), -0.78, 0.78))

        dist_sq = (ee_x - obj_x) ** 2 + (ee_y - obj_y) ** 2
        contact_gain = (0.55 + 0.35 * math.exp(-dist_sq / 0.35)) * obj_mobility
        obj_x_next = float(
            np.clip(obj_x + self.dt * (contact_gain * a[0] - 0.85 * slip_y), -0.75, 0.75)
        )
        obj_y_next = float(
            np.clip(obj_y + self.dt * (contact_gain * a[1] + 0.85 * slip_x), -0.75, 0.75)
        )
        return np.array([ee_x_next, ee_y_next, obj_x_next, obj_y_next], dtype=np.float32)

    @staticmethod
    def oracle_policy(
        state: np.ndarray,
        goal_state: np.ndarray,
        prev_action: np.ndarray,
    ) -> np.ndarray:
        """Deterministic intent-conditioned tabletop pushing action with smooth momentum."""
        s = np.asarray(state, dtype=np.float64)
        g = np.asarray(goal_state, dtype=np.float64)
        prev_a = np.asarray(prev_action, dtype=np.float64)
        delta_obj = g[2:4] - s[2:4]
        delta_ee = (s[2:4] - s[0:2]) * 0.25
        raw = 0.78 * delta_obj + 0.22 * delta_ee + 0.24 * prev_a
        return np.clip(raw, -0.95, 0.95).astype(np.float32)


class Sim2RealPerturbationSuite:
    """Deterministic, auditable Sim-to-Real perturbation engine for Track 3."""

    def __init__(
        self,
        *,
        seed: int = 42,
        image_size: int = 24,
        history_len: int = 3,
        photometric: PhotometricShiftConfig | None = None,
        extrinsic: ExtrinsicCropJitterConfig | None = None,
        actuator: ActuatorHistoryMismatchConfig | None = None,
        dynamics: PhysicalDynamicsShiftConfig | None = None,
    ) -> None:
        self.seed = int(seed)
        self.image_size = int(image_size)
        self.history_len = int(history_len)
        self.photometric = photometric or PhotometricShiftConfig()
        self.extrinsic = extrinsic or ExtrinsicCropJitterConfig()
        self.actuator = actuator or ActuatorHistoryMismatchConfig()
        self.dynamics = dynamics or PhysicalDynamicsShiftConfig()
        self.env = TabletopPushTEnv(image_size=self.image_size)

    def apply_cam_photometric_shift(
        self,
        obs: np.ndarray,
        *,
        cfg: PhotometricShiftConfig | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Apply deterministic illumination color-temperature, exposure, and gamma distortion."""
        c = cfg or self.photometric
        arr = np.clip(np.asarray(obs, dtype=np.float64), 0.0, 1.0)
        color_mat = c.color_matrix()
        # Apply RGB color-temperature matrix -> exposure -> gamma -> ambient glare offset.
        mixed = np.einsum("hwc,dc->hwd", arr, color_mat)
        exposed = np.clip(mixed * float(c.exposure_scale), 1e-6, 1.0)
        gamma_compressed = np.power(exposed, float(c.gamma))
        bias = np.asarray(c.ambient_bias, dtype=np.float64).reshape(1, 1, 3)
        perturbed = np.clip(gamma_compressed + bias, 0.0, 1.0).astype(np.float32)
        audit = {
            "perturbation": "cam_photometric_shift",
            "seed": self.seed,
            "photometric_params": c.to_dict(),
            "color_matrix": color_mat.tolist(),
        }
        return perturbed, audit

    def apply_cam_extrinsic_crop_jitter(
        self,
        obs: np.ndarray,
        *,
        cfg: ExtrinsicCropJitterConfig | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Apply deterministic camera mount shift, zoom, and small-angle viewport drift."""
        c = cfg or self.extrinsic
        warped = apply_affine_viewport_warp(
            obs,
            shift_x=c.shift_x,
            shift_y=c.shift_y,
            zoom=c.zoom,
            angle_deg=c.angle_deg,
            border_fill=c.border_fill,
        )
        audit = {
            "perturbation": "cam_extrinsic_crop_jitter",
            "seed": self.seed,
            "extrinsic_params": c.to_dict(),
        }
        return warped, audit

    def apply_actuator_history_mismatch(
        self,
        action_history: Sequence[np.ndarray],
        history_indices: Sequence[int],
        *,
        step_idx: int,
        history_action_ids: Sequence[str] | None = None,
        target_action_id: str | None = None,
        full_action_buffer: Sequence[np.ndarray] | None = None,
        cfg: ActuatorHistoryMismatchConfig | None = None,
    ) -> tuple[list[np.ndarray], list[int], list[str], dict[str, Any]]:
        """Corrupt INTACT historical action slot A(a_{t-1}) while preserving strict causality."""
        c = cfg or self.actuator
        clean_indices = [int(i) for i in history_indices]
        clean_ids = (
            [str(aid) for aid in history_action_ids]
            if history_action_ids is not None
            else [f"act_{i}" for i in clean_indices]
        )
        # Audit input causality before perturbation.
        validate_causal_history(
            step_idx=step_idx,
            history_indices=clean_indices,
            target_index=step_idx,
            history_action_ids=clean_ids,
            target_action_id=target_action_id,
        )

        delay = max(0, int(c.delay_steps))
        delayed_actions: list[np.ndarray] = []
        delayed_indices: list[int] = []
        delayed_ids: list[str] = []

        scale = np.asarray(c.amplitude_scale, dtype=np.float32)
        polarity = np.asarray(c.polarity_sign, dtype=np.float32)
        offset = np.asarray(c.zero_offset, dtype=np.float32)

        for pos, idx in enumerate(clean_indices):
            src_idx = idx - delay
            if src_idx < 0:
                continue
            if full_action_buffer is not None and 0 <= src_idx < len(full_action_buffer):
                base_a = np.asarray(full_action_buffer[src_idx], dtype=np.float32)
            elif pos - delay >= 0:
                base_a = np.asarray(action_history[pos - delay], dtype=np.float32)
            else:
                base_a = np.asarray(action_history[0], dtype=np.float32)

            corrupted_a = (polarity * (scale * base_a) + offset).astype(np.float32)
            delayed_actions.append(corrupted_a)
            delayed_indices.append(src_idx)
            delayed_ids.append(f"act_{src_idx}")

        # Re-audit causality after applying communication delay (guarantees zero future leakage).
        validate_causal_history(
            step_idx=step_idx,
            history_indices=delayed_indices,
            target_index=step_idx,
            history_action_ids=delayed_ids,
            target_action_id=target_action_id,
        )

        audit = {
            "perturbation": "actuator_history_mismatch",
            "seed": self.seed,
            "actuator_params": c.to_dict(),
            "delay_applied_steps": delay,
            "causal_audit_passed": True,
        }
        return delayed_actions, delayed_indices, delayed_ids, audit

    def apply_actuator_command_mismatch(
        self,
        commanded_action: np.ndarray,
        *,
        cfg: ActuatorHistoryMismatchConfig | None = None,
    ) -> np.ndarray:
        """Apply physical actuator polarity, amplitude scale, and zero-point bias to command."""
        c = cfg or self.actuator
        a = np.asarray(commanded_action, dtype=np.float32)
        scale = np.asarray(c.amplitude_scale, dtype=np.float32)
        polarity = np.asarray(c.polarity_sign, dtype=np.float32)
        offset = np.asarray(c.zero_offset, dtype=np.float32)
        return np.clip(polarity * (scale * a) + offset, -1.5, 1.5).astype(np.float32)

    def apply_physical_friction_mass_shift(
        self,
        state: np.ndarray,
        action: np.ndarray,
        *,
        cfg: PhysicalDynamicsShiftConfig | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute true contact-dynamics shift with clean frontend observation & action slots."""
        c = cfg or self.dynamics
        next_state = self.env.perturbed_step_state(state, action, dynamics_shift=c)
        audit = {
            "perturbation": "physical_friction_mass_shift",
            "seed": self.seed,
            "dynamics_params": c.to_dict(),
            "frontend_obs_clean": True,
            "frontend_action_history_clean": True,
        }
        return next_state, audit

    def generate_scenario_episode(
        self,
        scenario: str,
        *,
        num_steps: int = 12,
        episode_seed: int | None = None,
    ) -> list[TabletopTransitionSample]:
        """Generate a deterministic, causally audited episode for ``clean_id`` or a perturbation.

        Valid ``scenario`` values: ``'clean_id'`` or any entry in ``PERTURBATION_NAMES``.
        """
        valid = {"clean_id", *PERTURBATION_NAMES}
        if scenario not in valid:
            raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {sorted(valid)}.")

        rng = np.random.default_rng(self.seed if episode_seed is None else int(episode_seed))
        # Generate a warm-up history prefix so even step 0 of the evaluation episode has valid
        # strictly-earlier causal action indices [t-H, ..., t-1] with t >= history_len + 1.
        warmup_steps = self.history_len + 2
        total_steps = warmup_steps + int(num_steps)

        goal_state = np.array(
            [
                float(rng.uniform(-0.35, 0.35)),
                float(rng.uniform(-0.35, 0.35)),
                float(rng.uniform(0.18, 0.50)),
                float(rng.uniform(-0.45, 0.45)),
            ],
            dtype=np.float32,
        )
        state = np.array(
            [
                float(rng.uniform(-0.48, -0.10)),
                float(rng.uniform(-0.42, 0.42)),
                float(rng.uniform(-0.42, -0.08)),
                float(rng.uniform(-0.38, 0.38)),
            ],
            dtype=np.float32,
        )

        goal_obs_clean = self.env.render_state(goal_state, goal_state)
        action_buffer: list[np.ndarray] = []
        samples: list[TabletopTransitionSample] = []

        for step_idx in range(total_steps):
            prev_a = (
                action_buffer[-1]
                if action_buffer
                else np.array([0.12, -0.08], dtype=np.float32)
            )
            oracle_a = self.env.oracle_policy(state, goal_state, prev_a)
            clean_obs = self.env.render_state(state, goal_state)

            if step_idx >= warmup_steps:
                hist_indices = list(range(step_idx - self.history_len, step_idx))
                hist_actions = [action_buffer[i].copy() for i in hist_indices]
                hist_ids = [f"{scenario}_a{i:03d}" for i in hist_indices]
                target_id = f"{scenario}_a{step_idx:03d}"

                obs = clean_obs.copy()
                goal_obs = goal_obs_clean.copy()
                meta: dict[str, Any] = {
                    "scenario": scenario,
                    "step_idx": step_idx,
                    "history_indices": list(hist_indices),
                    "history_action_ids": list(hist_ids),
                    "target_action_id": target_id,
                    "calibration": {},
                }

                if scenario == "cam_photometric_shift":
                    obs, audit = self.apply_cam_photometric_shift(clean_obs)
                    goal_obs, _ = self.apply_cam_photometric_shift(goal_obs_clean)
                    meta["calibration"]["photometric"] = audit["photometric_params"]
                    meta["calibration"]["color_matrix"] = audit["color_matrix"]
                    meta["perturbation_audit"] = audit
                elif scenario == "cam_extrinsic_crop_jitter":
                    obs, audit = self.apply_cam_extrinsic_crop_jitter(clean_obs)
                    goal_obs, _ = self.apply_cam_extrinsic_crop_jitter(goal_obs_clean)
                    meta["calibration"]["extrinsic"] = audit["extrinsic_params"]
                    meta["perturbation_audit"] = audit
                elif scenario == "actuator_history_mismatch":
                    (
                        hist_actions,
                        hist_indices,
                        hist_ids,
                        audit,
                    ) = self.apply_actuator_history_mismatch(
                        hist_actions,
                        hist_indices,
                        step_idx=step_idx,
                        history_action_ids=hist_ids,
                        target_action_id=target_id,
                        full_action_buffer=action_buffer,
                    )
                    meta["history_indices"] = list(hist_indices)
                    meta["history_action_ids"] = list(hist_ids)
                    meta["calibration"]["actuator"] = audit["actuator_params"]
                    meta["perturbation_audit"] = audit
                elif scenario == "physical_friction_mass_shift":
                    # Clean frontend obs and action history; physical shift lives in dynamics.
                    meta["perturbation_audit"] = {
                        "perturbation": "physical_friction_mass_shift",
                        "seed": self.seed,
                        "dynamics_params": self.dynamics.to_dict(),
                        "frontend_obs_clean": True,
                        "frontend_action_history_clean": True,
                    }

                validate_causal_history(
                    step_idx=step_idx,
                    history_indices=meta["history_indices"],
                    target_index=step_idx,
                    history_action_ids=meta["history_action_ids"],
                    target_action_id=target_id,
                )

                samples.append(
                    TabletopTransitionSample(
                        sample_id=f"{scenario}_step_{step_idx:03d}",
                        scenario=scenario,
                        step_idx=step_idx,
                        obs=obs,
                        goal_obs=goal_obs,
                        clean_obs=clean_obs,
                        action_history=hist_actions,
                        history_indices=list(meta["history_indices"]),
                        history_action_ids=list(meta["history_action_ids"]),
                        target_action_id=target_id,
                        oracle_action=oracle_a.copy(),
                        state=state.copy(),
                        goal_state=goal_state.copy(),
                        meta=meta,
                    )
                )

            action_buffer.append(oracle_a.copy())
            # Roll state smoothly along nominal trajectory to generate diverse, reachable states.
            state = self.env.nominal_step_state(state, oracle_a)
            # Re-center if object gets close to goal so multi-step trajectories stay informative.
            if float(np.linalg.norm(state[2:4] - goal_state[2:4])) < 0.14:
                goal_state = np.array(
                    [
                        float(rng.uniform(-0.35, 0.35)),
                        float(rng.uniform(-0.35, 0.35)),
                        float(rng.uniform(-0.48, 0.48)),
                        float(rng.uniform(-0.48, 0.48)),
                    ],
                    dtype=np.float32,
                )
                goal_obs_clean = self.env.render_state(goal_state, goal_state)

        return samples
