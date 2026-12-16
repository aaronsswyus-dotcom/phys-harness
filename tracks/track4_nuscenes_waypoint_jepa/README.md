# Track 4 (Lane C): `nuScenes-mini` Geometric Exoskeleton × Waypoint-Intent JEPA

Autonomous-driving convergence prototype combining a multi-sensor geometric calibration exoskeleton (`nuScenes v1.0-mini`) with an ego-waypoint intent JEPA planner governed by Dual-RSI (`phys_harness` `v0.3.0-kernel`).

## Architecture Overview

| Module | Kernel Contract | Responsibility |
| :--- | :--- | :--- |
| `data_pipeline.py` | Zero-leakage 4-pool `scene_token` split | Parses official `v1.0-mini/` JSON tables (`scene`, `sample`, `sample_data`, `ego_pose`, `calibrated_sensor`, `sensor`) and real `LIDAR_TOP/*.pcd.bin` point clouds (strict hard validation, zero silent fallback). Builds ego-local causal history $a_{t-H:t-1}$, lookahead navigation waypoint intent $m_t^{\text{nav}}$, BEV sector features, and three long-tail perturbations (`Geo-FRD-Flip`, `Geo-Extrinsic-Yaw-Drift`, `Veh-Dyn-Understeer`). |
| `adapter.py` | `IntentPolicyAdapter` | `NuScenesWaypointJEPAAdapter`: encodes BEV + kinematics with SADL $k / q$ telemetry, builds waypoint intent without target camera images $z_g$, enforces `validate_causal_history()`, provides `predict_direct()` and forward-verified `predict_guarded(num_candidates=32)`, SHA-256 weight fingerprinting, and modular `WetDynamicsResidualBranch`. |
| `baseline_harness.py` | `HarnessAuditor`, `LatencyGate`, `FuzzSafetyGate` | Unprotected pass-through baseline vs. production geometric exoskeleton performing $SO(3)$ `FRD -> FLU` rectification, physical/MAD impulse outlier filtering, extrinsic yaw drift restoration, and fuzz-safe numerical sanitization (`p95 <= 5.0 ms`). |
| `verifier.py` | `TwoStageHardGateVerifier`, `LatencyGate`, `FuzzSafetyGate` | Evaluates `ADE` (m), `FDE` (m), `lane_safety_rate`, `G_latency`, `G_fuzz_safety`, and sealed `Pool 1` `ID Hold-out` zero-regression checks. |
| `slow_loop.py` | `EvolvableSlowLoopExecutor` | `Track4WaypointSlowLoopExecutor`: compares aggressive `naive_no_replay` (rejected by `WeightGate` & atomically rolled back to `sha256_v1`) against `controlled_residual` (frozen `v1` base + Pool-2/Pool-0 residual branch promoted to `sha256_v2`). |
| `run_benchmark.py` | `BlindDualRSIRouter` | End-to-end closed-loop demonstration validating zero-retrain geometric recovery (Stage A) and blind `Guarded` fallback + slow-loop `v2` evolution + blind Bayesian hold-out routing (Stage B). |

## Quick Start

### 1. Fast Offline Fixture Dry-Run (`< 2 s`)

```bash
python -m tracks.track4_nuscenes_waypoint_jepa.run_benchmark --use-fixture --mode dry-run
```

### 2. Real `nuScenes-mini` (10 Scenes + 404 `.pcd.bin`) Dry-Run

```bash
python -m tracks.track4_nuscenes_waypoint_jepa.run_benchmark --data-root data/nuscenes_mini --mode dry-run
```

Artifacts (`track4_benchmark_report.json`, `harness_repair_tickets.json`, `escalation_ticket.json`, `weight_transition_ledger.json`) are saved under `.run_workspace_track4/`.

### 3. Unit Tests (`< 15 s`)

```bash
pytest tests/test_track4_nuscenes_waypoint_jepa.py -v --durations=0
```
