# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 3 (Lane B): Official INTACT/SADL & SUN-JEPA Drop-in Sim-to-Real stress test."""

from tracks.track3_sim2real_intact.adapters import (
    CheckpointNotFoundError,
    CheckpointSpec,
    CheckpointValidationError,
    DeterministicMockIntactAdapter,
    ExternalSunJEPAAdapter,
    MissingOptionalDependencyError,
    OfficialIntactHFAdapter,
    compute_latent_innovation,
    compute_spectral_effective_rank,
)
from tracks.track3_sim2real_intact.baseline_harness import (
    REQUIRED_HARNESS_HOOKS,
    IdentitySim2RealHarness,
    ReferenceSim2RealHarness,
    adapt_action_history,
    adapt_observation,
    adapt_output_action,
)
from tracks.track3_sim2real_intact.perturbations import (
    INTERFACE_TAX_PERTURBATIONS,
    PERTURBATION_NAMES,
    ActuatorHistoryMismatchConfig,
    ExtrinsicCropJitterConfig,
    PhotometricShiftConfig,
    PhysicalDynamicsShiftConfig,
    Sim2RealPerturbationSuite,
    TabletopPushTEnv,
    TabletopTransitionSample,
)
from tracks.track3_sim2real_intact.verifier import (
    ScenarioRunStats,
    Sim2RealBenchmarkSummary,
    Sim2RealIntactVerifier,
    Sim2RealStepPrediction,
    compute_drop_recovery_rate,
    evaluate_sim2real_suite,
    run_production_gates,
)

TRACK_ID = "track3_sim2real_intact"
LANE = "Lane B"
KERNEL_CONTRACTS = (
    "phys_harness.IntentPolicyAdapter",
    "phys_harness.BlindDualRSIRouter",
    "phys_harness.EvolvableSlowLoopExecutor",
    "phys_harness.LatencyGate",
    "phys_harness.FuzzSafetyGate",
)

__all__ = [
    "ActuatorHistoryMismatchConfig",
    "CheckpointNotFoundError",
    "CheckpointSpec",
    "CheckpointValidationError",
    "DeterministicMockIntactAdapter",
    "ExternalSunJEPAAdapter",
    "ExtrinsicCropJitterConfig",
    "INTERFACE_TAX_PERTURBATIONS",
    "IdentitySim2RealHarness",
    "KERNEL_CONTRACTS",
    "LANE",
    "MissingOptionalDependencyError",
    "OfficialIntactHFAdapter",
    "PERTURBATION_NAMES",
    "PhotometricShiftConfig",
    "PhysicalDynamicsShiftConfig",
    "REQUIRED_HARNESS_HOOKS",
    "ReferenceSim2RealHarness",
    "ScenarioRunStats",
    "Sim2RealBenchmarkSummary",
    "Sim2RealIntactVerifier",
    "Sim2RealPerturbationSuite",
    "Sim2RealStepPrediction",
    "TRACK_ID",
    "TabletopPushTEnv",
    "TabletopTransitionSample",
    "adapt_action_history",
    "adapt_observation",
    "adapt_output_action",
    "compute_drop_recovery_rate",
    "compute_latent_innovation",
    "compute_spectral_effective_rank",
    "evaluate_sim2real_suite",
    "run_production_gates",
]
