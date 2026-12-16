# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 2B (Lane A): Pure-CPU INTACT+SADL closed-loop control and blind Dual-RSI benchmark."""

from tracks.track2b_intact_closed_loop.adapter import (
    LightweightIntactSADLAdapter,
    train_frozen_v1_adapter,
)
from tracks.track2b_intact_closed_loop.env import (
    EPISODE_HORIZON,
    GOAL_RADIUS,
    U_MAX,
    EpisodeSpec,
    FourPoolDataset,
    IntactClosedLoopEnv,
    ObstacleSpec,
    StepObservation,
    build_four_pool_dataset,
)
from tracks.track2b_intact_closed_loop.live_dual_rsi import (
    AdversarialMockSlowLoopEvolver,
    ReasoningLLMSlowLoopEvolver,
    Track2BLiveDualRSIPipeline,
)
from tracks.track2b_intact_closed_loop.slow_loop import (
    IntactEvolvableSlowLoopExecutor,
    default_evolution_recipes,
)
from tracks.track2b_intact_closed_loop.verifier import (
    ClosedLoopVerifier,
    EpisodeRolloutResult,
    ProductionGateSummary,
    evaluate_suite,
    rollout_episode,
    verify_harness_production_gates,
)

TRACK_ID = "track2b_intact_closed_loop"
LANE = "Lane A"
KERNEL_CONTRACTS = (
    "phys_harness.IntentPolicyAdapter",
    "phys_harness.BlindDualRSIRouter",
    "phys_harness.EvolvableSlowLoopExecutor",
    "phys_harness.LatencyGate",
    "phys_harness.FuzzSafetyGate",
)

__all__ = [
    "AdversarialMockSlowLoopEvolver",
    "ClosedLoopVerifier",
    "EPISODE_HORIZON",
    "EpisodeRolloutResult",
    "EpisodeSpec",
    "FourPoolDataset",
    "GOAL_RADIUS",
    "IntactClosedLoopEnv",
    "IntactEvolvableSlowLoopExecutor",
    "KERNEL_CONTRACTS",
    "LANE",
    "LightweightIntactSADLAdapter",
    "ObstacleSpec",
    "ProductionGateSummary",
    "ReasoningLLMSlowLoopEvolver",
    "StepObservation",
    "TRACK_ID",
    "Track2BLiveDualRSIPipeline",
    "U_MAX",
    "build_four_pool_dataset",
    "default_evolution_recipes",
    "evaluate_suite",
    "rollout_episode",
    "train_frozen_v1_adapter",
    "verify_harness_production_gates",
]
