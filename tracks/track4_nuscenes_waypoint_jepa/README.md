# Track 4 (Lane C): `nuScenes-mini` Geometric Exoskeleton × Waypoint-Intent JEPA Convergence

**Plugin Scaffold (`v0.3.0-kernel`)** — Isolated lane converging Track 1's multi-sensor geometric calibration exoskeleton (`nuScenes v1.0-mini`) with an autonomous-driving waypoint-intent JEPA planner governed by Dual-RSI.

## Kernel Contract Mapping

| Kernel Interface | Track 4 Plugin Responsibility |
| :--- | :--- |
| `IntentPolicyAdapter` | Encodes calibrated multi-sensor ego observations into `latent_z`, maps navigation route / target waypoints into abstract `intent_m`, and exposes `Direct` trajectory prediction alongside `Guarded` forward-model verified fallback with strict `validate_causal_history()` enforcement. |
| `BlindDualRSIRouter` | Distinguishes calibration/sensor-frame corruption (triggering `HarnessRepairTicket` for outer geometric/photometric exoskeleton repair) from road-friction / vehicle-dynamics shifts (triggering `EscalationTicket` for inner planner adaptation). |
| `EvolvableSlowLoopExecutor` | Applies gated `SlowLoopRecipe` inner-model updates on leak-checked scene-disjoint escalation queues with `WeightGate` zero-regression verification and SHA-256 checkpoint re-freezing. |
| `LatencyGate` & `FuzzSafetyGate` | Enforces real-time perception-to-planning `G_latency` budgets and `G_fuzz_safety` resilience against corrupted point clouds, NaN calibration fields, and empty frames. |

> Status: Scaffold registered under `v0.3.0-kernel`. All `cv2` / `nuScenes` / driving-specific code stays strictly inside `tracks/track4_nuscenes_waypoint_jepa/` and never enters `phys_harness/`.
