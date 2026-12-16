# Track 2B (Lane A): Pure-CPU `INTACT + SADL` Closed-Loop Control & Blind Dual-RSI Benchmark

Pure-CPU, zero-API closed-loop control benchmark built strictly on top of the `v0.3.0-kernel` contracts in `phys_harness/`, demonstrating end-to-end coordination between outer-loop **Harness RSI** and inner-loop **Level-2 JEPA RSI** without passing any explicit `regime` labels to the router, harness, or policy.

## Architecture & Kernel Contract Mapping

| Kernel Interface | Track 2B Implementation | Responsibility |
| :--- | :--- | :--- |
| `IntentPolicyAdapter` | [`adapter.py`](adapter.py) (`LightweightIntactSADLAdapter`) | Explicit 4-slot INTACT grammar $x_t(m_t) = [z_t,\; m_t,\; z_t \odot m_t,\; A(a_{t-1})]$, mandatory `validate_causal_history()` enforcement on every step, millisecond `predict_direct()`, 32-candidate 3-step forward-verified `predict_guarded()`, SADL `LatentTelemetry(k_supply, q_demand, r_t)`, SHA-256 weight fingerprinting, and modular residual dynamics/policy branch. |
| `BlindDualRSIRouter` | [`verifier.py`](verifier.py) / [`run_benchmark.py`](run_benchmark.py) | Calibrates `RouterCalibrationProfile.from_id_innovations()` strictly from read-only ID rollouts. Operates strictly on dimensionless $k / q$ and one-step innovation $r_t = d(\hat{z}_{t+1}, z_{t+1})$ (zero `regime` tags) to dispatch `HarnessRepairTicket`, trigger millisecond `"direct" -> "guarded"` survival fallback, issue leak-checked `EscalationTicket`, and run blind multi-branch Bayesian switching. |
| `EvolvableSlowLoopExecutor` | [`slow_loop.py`](slow_loop.py) (`IntactEvolvableSlowLoopExecutor`) | Self-supervised Level-2 JEPA RSI over validated `Pool 2` trajectories (+ `Pool 0` SADL replay) with zero leakage from sealed `Pool 1` / `Pool 3`. Rejects and atomically rolls back destructive Gen-1 full fine-tuning to `sha256_v1`, then promotes and re-freezes Gen-2 residual + replay adaptation as `sha256_v2`. |
| `LatencyGate`, `FuzzSafetyGate`, `HarnessAuditor`, `TwoStageHardGateVerifier` | [`verifier.py`](verifier.py) (`ClosedLoopVerifier`, `verify_harness_production_gates`) | Enforces AST/anti-cheat auditing, real-time `G_latency` (`p95 <= 5.0 ms`), `G_fuzz_safety` (all-zero, NaN, Inf, `±1e12`, empty, singular actuator echo), and ID Hold-out closed-loop zero-regression gating. |

## 2D Closed-Loop Environment & Four-Pool Zero-Leakage Splits

[`env.py`](env.py) implements `IntactClosedLoopEnv` (`T = 18` steps, continuous actions $u_t \in [-2.2, 2.2]^2$, circular corridor obstacles, and moving dynamic goals) with strictly disjoint four-pool splits:

- **Pool 0 (`pool0_id_train`)**: Nominal ID episodes used for offline `v1` pretraining, read-only `RouterCalibrationProfile` calibration, and Level-2 slow-loop SADL replay.
- **Pool 1 (`pool1_id_holdout`)**: Sealed read-only ID Hold-out split enforcing zero regression in both outer Harness RSI and inner `WeightGate`.
- **Pool 2 (`pool2_obs_visual`, `pool2_obs_actuator`, `pool2_dyn_ood`)**: Discovery/evolution splits for the three orthogonal OOD suites:
  1. **`Obs-Visual-OOD`**: Low-contrast polarity inversion + sensor impulse spikes corrupting $z_t$ and $z_t \odot m_t$ ($k / q < 1.0$).
  2. **`Obs-Actuator-OOD`**: Zero-point bias, amplitude scaling, and polarity inversion corrupting actuator execution and causal action slot $A(a_{t-1})$ ($k / q < 1.0$).
  3. **`Dyn-OOD`**: 100% clean visual and actuator interfaces ($k / q \ge 1.0$) with strong crosswind, vortex swirl, and extra damping.
- **Pool 3 (`pool3_*_holdout`)**: Sealed read-only OOD Hold-out splits forbidden from entering router ticket queues or slow-loop training.

## Quickstart (Zero LLM API, Pure CPU)

Run the one-click 4-stage closed-loop dry-run benchmark (writes audit artifacts into `.run_workspace_track2b/`):

```bash
python -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run
```

Run the fast unit test suite (`< 15 s` CPU budget) and lint checks:

```bash
ruff check tracks/track2b_intact_closed_loop tests/test_track2b_intact_closed_loop.py
pytest tests/test_track2b_intact_closed_loop.py -v --durations=0
```
