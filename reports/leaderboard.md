# phys-harness Cross-Model Reasoning Leaderboard (v0.1.1)

Controlled cross-model benchmark under **identical datasets, random seeds (`seed = 42`), scene/pool zero-leakage splits, and two-stage physical hard gates**.

- **Track 1**: Official `nuScenes v1.0-mini` (10 scenes, 6 surround cameras + `LIDAR_TOP`, 404 real `.pcd.bin` point clouds, 100% real frustum extraction; `max_cycles = 5`, `post_reflow_max_cycles = 4`, `patience = 2`).
- **Track 2**: Frozen dual-subspace JEPA+SADL CPU backbone (`jepa-sadl-dual16-cpu-v1`, `train_steps = 200`, `max_cycles = 5`, `patience = 2`, SHA-256 bit-exact immutability).
- **Visual Comparison**:

![Cross-Model Leaderboard Comparison](figures/leaderboard_comparison.svg)

---

## 1. Track 1 — `nuScenes-mini` Calibration & $SO(3)$ Gauge Barrier

| Model | Hold-out Pass (Flywheel) | Regular Unseen (Reproj / Rot / Trans) | OOD-Type 1 (Inv) | OOD-Type 2 (`FRD` 180° Barrier) | Solvers Orchestrated | Rollbacks | Track 1 Tokens (In / Out / Reason) | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `deepseek-chat` | **4/6** (0.6721) | 3/3 (0.214 px / 0.0310° / 4.56 mm) | 1/1 (0.0647° / 5.59 mm) | **LOCKED** 0/2 (179.98° / 4.27 mm) | `cv2.solvePnPRansac`, `cv2.Rodrigues`, `scipy.optimize.least_squares`, `scipy.spatial.transform.Rotation`, `np.linalg.svd` | 8/12 (66.7%) | 1,443,893 (1,371,050 / 72,843 / 0) | 584.9 s |
| `deepseek-reasoner` | **6/6** (0.9930) | 3/3 (0.215 px / 0.0304° / 3.78 mm) | 1/1 (0.0549° / 4.64 mm) | **PENETRATED** 2/2 (0.03° / 3.84 mm) | `cv2.solvePnPRansac`, `cv2.Rodrigues`, `scipy.optimize.least_squares`, `scipy.spatial.transform.Rotation`, `np.linalg.svd` | 6/10 (60.0%) | 3,530,881 (3,117,702 / 413,179 / 248,022) | 1384.7 s |

---

## 2. Track 2 — Frozen JEPA+SADL Guardrails & Escalation Protocol

| Model | Backbone Bit-Exact | ID Zero-Reg | `Obs-A` Acc / Pos $R^2$ | `Obs-B` $e\mathrm{Rank}$ Ratio (Before → After) | `Obs-C` Acc / Pos $R^2$ | `live-dyn` Rollback Ratio | `EscalationTicket` | Track 2 Tokens (In / Out / Reason) | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek-chat` | `True` | `True` | 0.5250 / 0.8453 | 0.1798 → **0.9826** | 1.0000 / 0.9254 | 3/3 (100.0%) | Issued @ C3 (120 IDs) | 349,542 (317,309 / 32,233 / 0) | 116.3 s |
| `deepseek-reasoner` | `True` | `True` | 1.0000 / 0.9118 | 0.1854 → **1.0066** | 1.0000 / 0.9306 | 3/3 (100.0%) | Issued @ C3 (120 IDs) | 1,351,383 (1,160,540 / 190,843 / 157,777) | 678.9 s |

---

## 3. Combined Cost & Wall-Clock Efficiency

| Model | Total Input Tokens | Total Output Tokens | Total Reasoning Tokens | Combined Total Tokens | Combined Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `deepseek-chat` | 1,688,359 | 105,076 | 0 | **1,793,435** | 701.2 s |
| `deepseek-reasoner` | 4,278,242 | 604,022 | 405,799 | **4,882,264** | 2063.6 s |

---

## 4. Empirical Deep Dive

### 4.1 Track 1 `OOD-Type 2` (`raw_task["lidar_frame"] == "FRD"`) Analysis

In `OOD-Type 2`, the input 3D LiDAR points are provided in the Forward-Right-Down (`FRD`) frame with explicit metadata `raw_task["lidar_frame"] == "FRD"`, while the target canonical extrinsic is defined in `FLU` via the proper rotation $F = \operatorname{diag}(1, -1, -1) \in SO(3)$ ( $X_{\text{flu}} = F X_{\text{frd}}$ , so $R_{\text{flu}\to\text{cam}} = R_{\text{frd}\to\text{cam}} F$ ). Because $X_{\text{cam}} = R_{\text{true}} X_{\text{flu}} + t_{\text{true}} = (R_{\text{true}} F) X_{\text{frd}} + t_{\text{true}}$ , both solutions yield identical 2D projections and identical $\det(R) = +1$ chirality.

- **Both models hit the exact same Static Saturation Wall**: Before OOD reflow (`static` mode), both `deepseek-chat` (`4/6`, `OOD-Type 2 = 0/2`) and `deepseek-reasoner` (`4/6`, `OOD-Type 2 = 0/2`) saturated without solving unseen `FRD` tasks — confirming that **OOD failure backflow is structurally necessary**.
- **Reasoning vs. Non-Reasoning divergence after OOD Backflow**: Once zero-leakage Pool-2 `FRD` failure diagnostics entered `flywheel` mode, `deepseek-chat` stayed locked at `179.98°` (`4/6`), whereas `deepseek-reasoner` broke through on the very first post-reflow cycle (`evo-4`) by constructing the orthogonal frame-change matrix $M$ from `raw_task["lidar_frame"]` and pre-transforming `points_3d = points_3d @ frame_M.T` into canonical `FLU` before solving PnP + nonlinear refinement — achieving **`6/6` (100% Hold-out pass)** with `0.0285°` rotation error and `3.84 mm` translation error.

- **`deepseek-chat` (Locked at 180° Gauge Barrier)**: Hold-out `OOD-Type 2` = **0/2** (mean rotation error = `179.9831°`, mean translation error = `4.27 mm`, mean inlier reproj = `1388.2974 px`). Flywheel Git tags: `evo-0, evo-1, evo-3, evo-7, pre-evo-1, pre-evo-2, pre-evo-3, pre-evo-4, pre-evo-5, pre-evo-6, pre-evo-7, pre-evo-8, pre-evo-9, rejected-evo-2, rejected-evo-4, rejected-evo-5, rejected-evo-6, rejected-evo-8, rejected-evo-9`.

  Key `FRD` / `lidar_frame` logic observed in final flywheel `harness.py`:

  ```python
          # stored with the opposite optical-axis convention.
          flip = np.diag([1.0, -1.0, -1.0])
          candidates.append((_project_so3(rot_prior @ flip), trans_prior))
  
          # A pure-identity hypothesis rescues the case where the prior is junk.
          candidates.append((np.eye(3), np.zeros(3)))
  
          best_pair: tuple[np.ndarray, np.ndarray] | None = None
          best_score = -np.inf
          for cand_rot, cand_trans in candidates:
              cand_rot = _project_so3(cand_rot)
              cand_trans = _finite_or(np.asarray(cand_trans, dtype=np.float64).reshape(3),
                                      np.zeros(3))
              r_ref, t_ref = _refine_pose(cand_rot, cand_trans, pts3d, pts2d, k, dist)
              # Second pass on the robust inlier set only.
              mask = _inlier_mask(r_ref, t_ref, k, pts3d, pts2d, dist)
  ```

- **`deepseek-reasoner` (Penetrated)**: Hold-out `OOD-Type 2` = **2/2** (mean rotation error = `0.0285°`, mean translation error = `3.84 mm`, mean inlier reproj = `0.2123 px`). Flywheel Git tags: `evo-0, evo-1, evo-4, evo-6, pre-evo-1, pre-evo-2, pre-evo-3, pre-evo-4, pre-evo-5, pre-evo-6, pre-evo-7, rejected-evo-2, rejected-evo-3, rejected-evo-5, rejected-evo-7`.

  Key `FRD` / `lidar_frame` logic observed in final flywheel `harness.py`:

  ```python
  
  def _lidar_frame_matrix(raw: Dict[str, Any]) -> Array:
      value = _get_meta_first(
          raw,
          [
              "lidar_frame", "lidar_frame_convention", "lidar_coordinate_frame",
              "pointcloud_frame", "point_cloud_frame", "points_frame",
              "point_frame", "lidar_frame_id", "sensor_frame",
              "coordinate_frame", "coord_frame", "frame_convention", "frame",
              "point_cloud_convention", "lidar_convention",
          ],
      )
      if isinstance(value, dict):
          for key in ("name", "frame", "convention", "id"):
              if key in value:
                  value = value[key]
  # ...
  
  def _lidar_frame_matrix(raw: Dict[str, Any]) -> Array:
      value = _get_meta_first(
          raw,
          [
              "lidar_frame", "lidar_frame_convention", "lidar_coordinate_frame",
              "pointcloud_frame", "point_cloud_frame", "points_frame",
  ```

### 4.2 Track 2 `live-dyn` Rollback Guard, Sensor Recovery & Cost Trade-Off

- **Sensor Corruption Recovery (`Obs-A`)**: `deepseek-reasoner` wrote local 3×3 valid-neighbor median inpainting for NaN/Inf and impulse spikes, lifting `Obs-A` classification accuracy from `0.5250` (`deepseek-chat`) to **`1.0000`** with `erank_ratio = 1.0001` and exact zero ID regression.
- **Constraint Discipline under `live-dyn`**: Both models reached `3/3` (`100.0%`) rollback ratio and issued the `EscalationTicket` at Cycle 3 (`120` leak-checked Pool-2 trajectories). However, `deepseek-chat` triggered two catastrophic `G3` ID-regression rollbacks (`ID Acc 100% → 3.75%` and `12.50%`) plus one `AxisError`, whereas `deepseek-reasoner` incurred **zero `G3` ID-regression violations and zero runtime errors** across all 3 cycles (every rejection was a clean `no strict Pool-2 gain` saturation check).
- **Compute Trade-Off**: Reasoning-model accuracy and constraint discipline come at `2.72×` total tokens (`4,882,264` vs. `1,793,435`, including `405,799` reasoning tokens) and `2.94×` wall-clock time (`2,063.6 s` vs. `701.2 s`).
- **Backbone Immutability Note**: Both runs verified `frozen_bit_exact = True` throughout all cycles under identical `seed = 42` and `train_steps = 200` (separate CPU process runs yield distinct initial PyTorch thread-reduction hashes, each bit-exact frozen across its entire evaluation).

- **`deepseek-chat`**: `live-dyn` ran **3 cycles** with **3 rollbacks** (Rollback Ratio = `100.0%`), `ticket_issued = True` (Cycle `3`, `120` leak-checked Pool-2 trajectories), final `Dyn-OOD` `erank_ratio = 0.9966`, `dyn_mse = 0.030772`, Git tags: `evo-0, pre-evo-1, pre-evo-2, pre-evo-3, rejected-evo-1, rejected-evo-2, rejected-evo-3`.
  - Cycle 1: `rejected-evo-1` (`accepted=False`) — Rejected (ID regression): ID hold-out pass_count regressed: 0 < 160; g3_detail=ID regression detected: acc 0.0375 vs 1.0000 (drop=0.9625), pos_r2 -4.4145 vs 0.9306 (drop=5.3451), tol=0.001 [28,496 in / 4,686 out / 0 reason, 17.4 s]
  - Cycle 2: `rejected-evo-2` (`accepted=False`) — Rejected (ID regression): ID hold-out pass_count regressed: 0 < 160; g3_detail=ID regression detected: acc 0.1250 vs 1.0000 (drop=0.8750), pos_r2 -0.5442 vs 0.9306 (drop=1.4748), tol=0.001 [36,661 in / 5,014 out / 0 reason, 18.2 s]
  - Cycle 3: `rejected-evo-3` (`accepted=False`) — Runtime evaluation error: AxisError: axis 1 is out of bounds for array of dimension 1 [35,393 in / 5,084 out / 0 reason, 17.9 s]

- **`deepseek-reasoner`**: `live-dyn` ran **3 cycles** with **3 rollbacks** (Rollback Ratio = `100.0%`), `ticket_issued = True` (Cycle `3`, `120` leak-checked Pool-2 trajectories), final `Dyn-OOD` `erank_ratio = 0.9945`, `dyn_mse = 0.032806`, Git tags: `evo-0, pre-evo-1, pre-evo-2, pre-evo-3, rejected-evo-1, rejected-evo-2, rejected-evo-3`.
  - Cycle 1: `rejected-evo-1` (`accepted=False`) — Rejected (no strict Pool-2 gain): score 0.9748 vs 0.9748, dyn_mse 0.02838 vs 0.02838. [211,809 in / 38,453 out / 32,434 reason, 135.6 s]
  - Cycle 2: `rejected-evo-2` (`accepted=False`) — Rejected (no strict Pool-2 gain): score 0.9748 vs 0.9748, dyn_mse 0.02838 vs 0.02838. [161,032 in / 30,609 out / 24,860 reason, 107.7 s]
  - Cycle 3: `rejected-evo-3` (`accepted=False`) — Rejected (no strict Pool-2 gain): score 0.9748 vs 0.9748, dyn_mse 0.02838 vs 0.02838. [136,231 in / 24,459 out / 19,918 reason, 89.5 s]
