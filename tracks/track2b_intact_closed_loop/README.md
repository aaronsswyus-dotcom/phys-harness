# Track 2B (Lane A): Pure-CPU `INTACT + SADL` Closed-Loop Control & Dual-RSI Benchmark

**Plugin Scaffold (`v0.3.0-kernel`)** — Isolated lane for end-to-end closed-loop control combining an `INTACT + SADL` intent-conditioned world model with both outer **Harness RSI** and inner **JEPA RSI** on local CPU.

## Kernel Contract Mapping

| Kernel Interface | Track 2B Plugin Responsibility |
| :--- | :--- |
| `IntentPolicyAdapter` | Implements `encode_observation`, `build_intent`, `predict_direct`, `predict_guarded`, and `predict_next_latent` over a frozen CPU `INTACT + SADL` world model, enforcing `validate_causal_history()` at every control step. |
| `BlindDualRSIRouter` | Calibrates `RouterCalibrationProfile.from_id_innovations()` on nominal ID rollouts, dispatches `HarnessRepairTicket` on $k / q < 1$ sensor collapse, switches to `"guarded"` mode on transient innovation spikes, and emits `EscalationTicket` + blind Bayesian branch posteriors on persistent dynamics shifts. |
| `EvolvableSlowLoopExecutor` | Evolves `SlowLoopRecipe` candidates (with AST auditing and `WeightGate` atomic rollback) to promote and SHA-256 re-freeze next-generation checkpoints (`v1 → v2`) strictly from leak-checked escalation trajectories. |
| `LatencyGate` & `FuzzSafetyGate` | Enforces real-time `p95_ms` control budget and zero-crash finiteness on adversarial numerical boundary inputs. |

> Status: Scaffold registered under `v0.3.0-kernel`. Track-specific environment and benchmark implementation will land in Lane A without modifying `phys_harness/` core contracts.
