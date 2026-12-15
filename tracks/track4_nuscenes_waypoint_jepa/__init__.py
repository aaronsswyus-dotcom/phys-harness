# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 4 plugin scaffold: nuScenes-mini geometric exoskeleton x waypoint-intent JEPA."""

TRACK_ID = "track4_nuscenes_waypoint_jepa"
LANE = "Lane C"
KERNEL_CONTRACTS = (
    "phys_harness.IntentPolicyAdapter",
    "phys_harness.BlindDualRSIRouter",
    "phys_harness.EvolvableSlowLoopExecutor",
    "phys_harness.LatencyGate",
    "phys_harness.FuzzSafetyGate",
)

__all__ = ["KERNEL_CONTRACTS", "LANE", "TRACK_ID"]
