# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 3 plugin scaffold: Sim-to-Real stress test mounting official SUN-JEPA / SADL weights."""

TRACK_ID = "track3_sim2real_intact"
LANE = "Lane B"
KERNEL_CONTRACTS = (
    "phys_harness.IntentPolicyAdapter",
    "phys_harness.BlindDualRSIRouter",
    "phys_harness.EvolvableSlowLoopExecutor",
    "phys_harness.LatencyGate",
    "phys_harness.FuzzSafetyGate",
)

__all__ = ["KERNEL_CONTRACTS", "LANE", "TRACK_ID"]
