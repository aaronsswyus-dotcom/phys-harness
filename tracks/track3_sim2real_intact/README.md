# Track 3 (Lane B): Official `DavidSunok/SADL` & Future SUN-JEPA Sim-to-Real Stress Test

**Plugin Scaffold (`v0.3.0-kernel`)** — Isolated lane for mounting external pretrained `INTACT + SADL` (e.g., `DavidSunok/SADL` or any future SUN-JEPA checkpoint) under realistic visual, actuation, and contact-dynamics Sim-to-Real perturbations.

## Kernel Contract Mapping

| Kernel Interface | Track 3 Plugin Responsibility |
| :--- | :--- |
| `IntentPolicyAdapter` | Wraps external frozen pretrained checkpoints (local GPU/CPU or remote endpoint) with SHA-256 `weight_fingerprint()` verification, domain-specific intent construction (goal image / latent delta), and zero-search `Direct` vs. predictor-verified `Guarded` rollouts. |
| `BlindDualRSIRouter` | Operates strictly on dimensionless `LatentTelemetry` ($k_{\text{supply}} / q_{\text{demand}}$ and normalized innovation) to separate camera/sensor Sim-to-Real gaps (routed to outer `HarnessRepairTicket`) from physical dynamics mismatches (routed to `EscalationTicket` + blind multi-branch Bayesian selection). |
| `EvolvableSlowLoopExecutor` | Runs gated, AST-audited `SlowLoopRecipe` adaptation (e.g., low-rank or modular dynamics residuals) with atomic rollback on `ID` regression and tamper-evident `WeightTransitionRecord` ledgers. |
| `LatencyGate` & `FuzzSafetyGate` | Enforces deployment-grade real-time `G_latency` budgets and boundary-value `G_fuzz_safety` resilience across sensor dropouts and extreme magnitudes. |

> Status: Scaffold registered under `v0.3.0-kernel`. External weight mounting and simulator bindings remain isolated inside this plugin directory so `phys_harness/` stays 100% dependency-free.
