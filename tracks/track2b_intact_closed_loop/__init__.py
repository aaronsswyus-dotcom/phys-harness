# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 2B plugin scaffold: CPU INTACT+SADL closed-loop control and Dual-RSI benchmark."""

TRACK_ID = "track2b_intact_closed_loop"
LANE = "Lane A"
KERNEL_CONTRACTS = (
    "phys_harness.IntentPolicyAdapter",
    "phys_harness.BlindDualRSIRouter",
    "phys_harness.EvolvableSlowLoopExecutor",
    "phys_harness.LatencyGate",
    "phys_harness.FuzzSafetyGate",
)

__all__ = ["KERNEL_CONTRACTS", "LANE", "TRACK_ID"]
