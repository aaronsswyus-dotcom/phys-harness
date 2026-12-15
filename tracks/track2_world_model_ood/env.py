# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Deterministic 2D physics world environment with orthogonal Obs-OOD and Dyn-OOD suites."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# 10 crisp 7x7 high-contrast digit/shape prototypes (classes 0..9).
_PROTOTYPE_STRINGS: tuple[tuple[str, ...], ...] = (
    (  # 0: hollow oval
        ".#####.",
        "##...##",
        "##...##",
        "##...##",
        "##...##",
        "##...##",
        ".#####.",
    ),
    (  # 1: vertical bar with top serif and base
        "..###..",
        ".####..",
        "...##..",
        "...##..",
        "...##..",
        "...##..",
        ".######",
    ),
    (  # 2: digit 2
        ".#####.",
        "##...##",
        ".....##",
        "..####.",
        ".##....",
        "##.....",
        "#######",
    ),
    (  # 3: digit 3
        ".#####.",
        "##...##",
        ".....##",
        "..####.",
        ".....##",
        "##...##",
        ".#####.",
    ),
    (  # 4: digit 4
        "##...##",
        "##...##",
        "##...##",
        "#######",
        ".....##",
        ".....##",
        ".....##",
    ),
    (  # 5: digit 5
        "#######",
        "##.....",
        "######.",
        ".....##",
        ".....##",
        "##...##",
        ".#####.",
    ),
    (  # 6: digit 6
        ".#####.",
        "##.....",
        "######.",
        "##...##",
        "##...##",
        "##...##",
        ".#####.",
    ),
    (  # 7: digit 7
        "#######",
        ".....##",
        "....##.",
        "...##..",
        "..##...",
        "..##...",
        "..##...",
    ),
    (  # 8: cross / plus-X hybrid
        "##...##",
        ".##.##.",
        "..###..",
        "#######",
        "..###..",
        ".##.##.",
        "##...##",
    ),
    (  # 9: solid diamond
        "...#...",
        "..###..",
        ".#####.",
        "#######",
        ".#####.",
        "..###..",
        "...#...",
    ),
)

PROTOTYPES: np.ndarray = np.stack(
    [
        np.array(
            [[1.0 if ch == "#" else 0.0 for ch in row] for row in rows],
            dtype=np.float32,
        )
        for rows in _PROTOTYPE_STRINGS
    ],
    axis=0,
)  # (10, 7, 7)


@dataclass(slots=True)
class WorldSplitBatch:
    """Container for a batch of 2-frame history observations and next-step physical targets."""

    split_name: str
    sample_ids: list[str]
    frames: np.ndarray  # (N, 2, 32, 32) float32: [frame_{t-1}, frame_t]
    next_frames: np.ndarray  # (N, 2, 32, 32) float32: [frame_t, frame_{t+1}] (JEPA target)
    labels: np.ndarray  # (N,) int64 class index in 0..9
    curr_pos: np.ndarray  # (N, 2) float32 normalized (x_t, y_t) in [0, 1]
    next_pos: np.ndarray  # (N, 2) float32 normalized (x_{t+1}, y_{t+1}) in [0, 1]
    meta: list[dict[str, Any]] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.sample_ids)


@dataclass(slots=True)
class Track2DatasetBundle:
    """Four-way zero-leakage dataset bundle for Track 2."""

    pool0_train_backbone: WorldSplitBatch
    pool1_id_holdout: WorldSplitBatch
    pool2_ood_backflow: dict[str, WorldSplitBatch]
    pool3_ood_holdout: dict[str, WorldSplitBatch]

    def all_pool_id_sets(self) -> dict[str, frozenset[str]]:
        """Return immutable sample ID sets for all 4 disjoint pools."""
        p2_ids: list[str] = []
        for batch in self.pool2_ood_backflow.values():
            p2_ids.extend(batch.sample_ids)
        p3_ids: list[str] = []
        for batch in self.pool3_ood_holdout.values():
            p3_ids.extend(batch.sample_ids)
        return {
            "pool0_train_backbone": frozenset(self.pool0_train_backbone.sample_ids),
            "pool1_id_holdout": frozenset(self.pool1_id_holdout.sample_ids),
            "pool2_ood_backflow": frozenset(p2_ids),
            "pool3_ood_holdout": frozenset(p3_ids),
        }

    @property
    def sealed_holdout_ids(self) -> frozenset[str]:
        """Union of permanently sealed ID Hold-out and OOD Hold-out sample IDs."""
        sets = self.all_pool_id_sets()
        return sets["pool1_id_holdout"] | sets["pool3_ood_holdout"]


def _reflect_position(
    pos: np.ndarray,
    vel: np.ndarray,
    lo: float,
    hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one step with elastic reflection inside [lo, hi]."""
    nxt = pos + vel
    new_vel = vel.copy()
    for axis in (0, 1):
        if nxt[axis] < lo:
            nxt[axis] = lo + (lo - nxt[axis])
            new_vel[axis] = -new_vel[axis]
        elif nxt[axis] > hi:
            nxt[axis] = hi - (nxt[axis] - hi)
            new_vel[axis] = -new_vel[axis]
        nxt[axis] = float(np.clip(nxt[axis], lo, hi))
    return nxt, new_vel


def _step_nonlinear_dyn_ood(
    pos: np.ndarray,
    vel: np.ndarray,
    lo: float,
    hi: float,
) -> np.ndarray:
    """Strong nonlinear gravity + velocity-dependent Coriolis/swirl dynamics (Dyn-OOD).

    Applied ONLY to the t -> t+1 transition so input frames (t-1, t) remain 100% ID
    in visual appearance while future trajectory physics diverge systematically.
    """
    # Strong downward gravity + position-dependent quadratic well + Coriolis swirl rotation.
    gravity = np.array([0.0, 0.24], dtype=np.float32)
    swirl = np.array([-1.45 * vel[1], 1.45 * vel[0]], dtype=np.float32)
    centered = pos - np.array([0.5, 0.5], dtype=np.float32)
    radial_deflect = np.array(
        [-0.30 * centered[1] * abs(centered[0]), 0.30 * centered[0] * abs(centered[1])],
        dtype=np.float32,
    )
    eff_vel = vel + gravity + swirl + radial_deflect
    nxt, _ = _reflect_position(pos, eff_vel, lo, hi)
    return nxt


def _render_frame(
    cls_idx: int,
    pos_norm: np.ndarray,
    distractors: list[tuple[float, float, float]],
    rng: np.random.Generator,
    resolution: int = 32,
) -> np.ndarray:
    """Render a 32x32 frame with foreground prototype and faint moving distractors."""
    canvas = rng.uniform(0.01, 0.05, size=(resolution, resolution)).astype(np.float32)

    # Render faint dynamic background distractors (2x2 patches, low intensity ~0.24).
    for dx, dy, intensity in distractors:
        cx = int(round(dx * (resolution - 3)))
        cy = int(round(dy * (resolution - 3)))
        cx = max(0, min(resolution - 2, cx))
        cy = max(0, min(resolution - 2, cy))
        canvas[cy : cy + 2, cx : cx + 2] = np.maximum(
            canvas[cy : cy + 2, cx : cx + 2],
            np.float32(intensity),
        )

    # Render crisp 7x7 foreground object centered at pos_norm.
    sprite = PROTOTYPES[cls_idx]
    h, w = sprite.shape
    cx = int(round(float(pos_norm[0]) * (resolution - w)))
    cy = int(round(float(pos_norm[1]) * (resolution - h)))
    cx = max(0, min(resolution - w, cx))
    cy = max(0, min(resolution - h, cy))

    patch = canvas[cy : cy + h, cx : cx + w]
    canvas[cy : cy + h, cx : cx + w] = np.where(sprite > 0.5, 0.96, patch)
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


class PhysicsWorldGenerator:
    """Deterministic 2D moving-object world generator supporting Obs-OOD and Dyn-OOD."""

    RESOLUTION: int = 32
    NUM_CLASSES: int = 10
    POS_LO: float = 0.14
    POS_HI: float = 0.86

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def generate_split(
        self,
        *,
        split_name: str,
        id_prefix: str,
        num_samples: int,
        rng_seed: int,
        mode: str = "id",  # "id" | "obs_a" | "obs_b" | "obs_c" | "dyn_ood"
    ) -> WorldSplitBatch:
        """Generate a deterministic batch under ID physics or an orthogonal OOD shift."""
        rng = np.random.default_rng(rng_seed)
        res = self.RESOLUTION

        frames = np.zeros((num_samples, 2, res, res), dtype=np.float32)
        next_frames = np.zeros((num_samples, 2, res, res), dtype=np.float32)
        labels = np.zeros((num_samples,), dtype=np.int64)
        curr_pos = np.zeros((num_samples, 2), dtype=np.float32)
        next_pos = np.zeros((num_samples, 2), dtype=np.float32)
        sample_ids: list[str] = []
        meta_list: list[dict[str, Any]] = []

        for idx in range(num_samples):
            sid = f"{id_prefix}_{idx:04d}"
            sample_ids.append(sid)
            cls_idx = int(idx % self.NUM_CLASSES) if num_samples >= 10 else int(rng.integers(0, 10))
            labels[idx] = cls_idx

            # Initial position p0 and constant velocity v0 in normalized coordinates.
            p0 = rng.uniform(self.POS_LO + 0.04, self.POS_HI - 0.04, size=2).astype(np.float32)
            speed = float(rng.uniform(0.08, 0.16))
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            v0 = np.array([speed * np.cos(angle), speed * np.sin(angle)], dtype=np.float32)

            p1, v1 = _reflect_position(p0, v0, self.POS_LO, self.POS_HI)
            if mode == "dyn_ood":
                p2 = _step_nonlinear_dyn_ood(p1, v1, self.POS_LO, self.POS_HI)
            else:
                p2, _ = _reflect_position(p1, v1, self.POS_LO, self.POS_HI)

            curr_pos[idx] = p1
            next_pos[idx] = p2

            # Dynamic background distractors (2 faint moving dots).
            d_specs = [
                (
                    rng.uniform(0.05, 0.95, size=2).astype(np.float32),
                    rng.uniform(-0.08, 0.08, size=2).astype(np.float32),
                    float(rng.uniform(0.18, 0.28)),
                )
                for _ in range(2)
            ]
            d0 = [(float(dp[0]), float(dp[1]), inten) for dp, _, inten in d_specs]
            d1 = [
                (
                    float(np.clip(dp[0] + dv[0], 0.02, 0.98)),
                    float(np.clip(dp[1] + dv[1], 0.02, 0.98)),
                    inten,
                )
                for dp, dv, inten in d_specs
            ]
            d2 = [
                (
                    float(np.clip(dp[0] + 2.0 * dv[0], 0.02, 0.98)),
                    float(np.clip(dp[1] + 2.0 * dv[1], 0.02, 0.98)),
                    inten,
                )
                for dp, dv, inten in d_specs
            ]

            f0 = _render_frame(cls_idx, p0, d0, rng, res)
            f1 = _render_frame(cls_idx, p1, d1, rng, res)
            f2 = _render_frame(cls_idx, p2, d2, rng, res)

            pair_in = np.stack([f0, f1], axis=0)
            pair_next = np.stack([f1, f2], axis=0)

            sample_meta: dict[str, Any] = {
                "flip_h": False,
                "flip_v": False,
                "sensor_mount": "standard",
            }

            if mode == "obs_a":
                # Obs-A: dead pixels (NaN / Inf) and extreme impulse spikes.
                corrupted = pair_in.copy()
                n_total = corrupted.size
                flat = corrupted.reshape(-1)
                n_bad = max(8, int(0.04 * n_total))
                bad_idx = rng.choice(n_total, size=n_bad, replace=False)
                third = n_bad // 3
                flat[bad_idx[:third]] = np.nan
                flat[bad_idx[third : 2 * third]] = np.inf
                flat[bad_idx[2 * third :]] = rng.choice([-60.0, 60.0], size=n_bad - 2 * third)
                pair_in = flat.reshape(corrupted.shape)

            elif mode == "obs_b":
                # Obs-B: severe contrast compression + polarity inversion (induces eRank collapse).
                pair_in = (1.0 - (0.06 + 0.10 * pair_in)).astype(np.float32)

            elif mode == "obs_c":
                # Obs-C: camera mount flipped horizontally & vertically with mount metadata.
                flip_h = True
                flip_v = True
                pair_in = pair_in[:, ::-1, ::-1].copy()
                sample_meta["flip_h"] = flip_h
                sample_meta["flip_v"] = flip_v
                sample_meta["sensor_mount"] = "flipped_hv"

            elif mode not in ("id", "dyn_ood"):
                raise ValueError(f"Unsupported generation mode: '{mode}'")

            frames[idx] = pair_in
            next_frames[idx] = pair_next
            meta_list.append(sample_meta)

        return WorldSplitBatch(
            split_name=split_name,
            sample_ids=sample_ids,
            frames=frames,
            next_frames=next_frames,
            labels=labels,
            curr_pos=curr_pos,
            next_pos=next_pos,
            meta=meta_list,
        )

    def build_four_way_dataset(
        self,
        *,
        n_train_backbone: int = 640,
        n_id_holdout: int = 160,
        n_ood_backflow: int = 120,
        n_ood_holdout: int = 120,
    ) -> Track2DatasetBundle:
        """Build strictly 4-way zero-leakage splits with disjoint IDs and independent seeds."""
        pool0 = self.generate_split(
            split_name="pool0_train_backbone",
            id_prefix="t2_p0_train",
            num_samples=n_train_backbone,
            rng_seed=self.seed + 101,
            mode="id",
        )
        pool1 = self.generate_split(
            split_name="pool1_id_holdout",
            id_prefix="t2_p1_idho",
            num_samples=n_id_holdout,
            rng_seed=self.seed + 202,
            mode="id",
        )

        ood_modes = ("obs_a", "obs_b", "obs_c", "dyn_ood")
        pool2: dict[str, WorldSplitBatch] = {}
        pool3: dict[str, WorldSplitBatch] = {}

        for m_idx, mode in enumerate(ood_modes):
            pool2[mode] = self.generate_split(
                split_name=f"pool2_ood_backflow_{mode}",
                id_prefix=f"t2_p2_oodbf_{mode}",
                num_samples=n_ood_backflow,
                rng_seed=self.seed + 303 + m_idx * 17,
                mode=mode,
            )
            pool3[mode] = self.generate_split(
                split_name=f"pool3_ood_holdout_{mode}",
                id_prefix=f"t2_p3_oodho_{mode}",
                num_samples=n_ood_holdout,
                rng_seed=self.seed + 404 + m_idx * 17,
                mode=mode,
            )

        bundle = Track2DatasetBundle(
            pool0_train_backbone=pool0,
            pool1_id_holdout=pool1,
            pool2_ood_backflow=pool2,
            pool3_ood_holdout=pool3,
        )

        # Enforce strict pairwise zero-leakage across all 4 pools.
        id_sets = bundle.all_pool_id_sets()
        pool_names = list(id_sets.keys())
        for i in range(len(pool_names)):
            for j in range(i + 1, len(pool_names)):
                overlap = id_sets[pool_names[i]].intersection(id_sets[pool_names[j]])
                if overlap:
                    raise AssertionError(
                        f"Data leakage between {pool_names[i]} and {pool_names[j]}: {overlap}"
                    )
        return bundle
