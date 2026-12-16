# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5: AI drug discovery & self-driving wet-lab Dual-RSI benchmark package."""

from __future__ import annotations

from tracks.track5_wetlab_self_driving.adapter import (
    OOD_CHEM_BRANCH_NAME,
    ChemicalDynamicsResidualBranch,
    WetLabIntentPolicyAdapter,
)
from tracks.track5_wetlab_self_driving.baseline_harness import (
    preprocess_observation,
    preprocess_observation_baseline,
    preprocess_observation_exoskeleton,
)
from tracks.track5_wetlab_self_driving.data_pipeline import (
    DATASET_SCHEMAS,
    Track5SplitBundle,
    WetLabCompoundRecord,
    build_wetlab_schema_fixture,
    extract_murcko_scaffold,
    featurize_smiles,
    load_fixture_wetlab_bundle,
    load_wetlab_csv_dataset,
)
from tracks.track5_wetlab_self_driving.plate_simulator import (
    SUITE_A_CRO_UNIT_CORRUPT,
    SUITE_A_PIPETTE_EVAP,
    SUITE_A_PLATE_ROT180,
    SUITE_A_PLATE_TRANSPOSE,
    SUITE_B_ACTIVITY_CLIFF,
    SUITE_B_NONLINEAR_TOX,
    SUITE_B_NOVEL_SCAFFOLD,
    SUITE_C_DUAL_FACTOR,
    SUITE_C_SAFETY_INTERLOCK,
    apply_suite_a_cro_unit_and_corruption,
    apply_suite_a_pipette_evap,
    apply_suite_a_plate_rot180,
    apply_suite_a_plate_transpose,
    apply_suite_b_activity_cliff,
    apply_suite_b_nonlinear_toxicity,
    apply_suite_b_novel_scaffold_shift,
    apply_suite_c_dual_factor_novel_scaffold_rot180,
    apply_suite_c_safety_interlocks,
    compute_plate_z_prime,
    simulate_clean_plate,
)
from tracks.track5_wetlab_self_driving.slow_loop import (
    STRATEGY_CONTROLLED_RESIDUAL,
    STRATEGY_NAIVE_NO_REPLAY,
    Track5WetLabSlowLoopExecutor,
    build_default_track5_recipes,
)
from tracks.track5_wetlab_self_driving.verifier import (
    Track5WetLabVerifier,
    build_track5_fuzz_cases,
    compute_wetlab_roi,
)

TRACK_ID: str = "track5_wetlab_self_driving"

KERNEL_CONTRACTS: tuple[str, ...] = (
    "phys_harness.IntentPolicyAdapter",
    "phys_harness.BlindDualRSIRouter",
    "phys_harness.EvolvableSlowLoopExecutor",
    "phys_harness.TwoStageHardGateVerifier",
    "phys_harness.LatencyGate",
    "phys_harness.FuzzSafetyGate",
    "phys_harness.HarnessAuditor",
    "phys_harness.WorkspaceGitGate",
)

__all__ = [
    "ChemicalDynamicsResidualBranch",
    "DATASET_SCHEMAS",
    "KERNEL_CONTRACTS",
    "OOD_CHEM_BRANCH_NAME",
    "STRATEGY_CONTROLLED_RESIDUAL",
    "STRATEGY_NAIVE_NO_REPLAY",
    "SUITE_A_CRO_UNIT_CORRUPT",
    "SUITE_A_PIPETTE_EVAP",
    "SUITE_A_PLATE_ROT180",
    "SUITE_A_PLATE_TRANSPOSE",
    "SUITE_B_ACTIVITY_CLIFF",
    "SUITE_B_NONLINEAR_TOX",
    "SUITE_B_NOVEL_SCAFFOLD",
    "SUITE_C_DUAL_FACTOR",
    "SUITE_C_SAFETY_INTERLOCK",
    "TRACK_ID",
    "Track5SplitBundle",
    "Track5WetLabSlowLoopExecutor",
    "Track5WetLabVerifier",
    "WetLabCompoundRecord",
    "WetLabIntentPolicyAdapter",
    "apply_suite_a_cro_unit_and_corruption",
    "apply_suite_a_pipette_evap",
    "apply_suite_a_plate_rot180",
    "apply_suite_a_plate_transpose",
    "apply_suite_b_activity_cliff",
    "apply_suite_b_nonlinear_toxicity",
    "apply_suite_b_novel_scaffold_shift",
    "apply_suite_c_dual_factor_novel_scaffold_rot180",
    "apply_suite_c_safety_interlocks",
    "build_default_track5_recipes",
    "build_track5_fuzz_cases",
    "build_wetlab_schema_fixture",
    "compute_plate_z_prime",
    "compute_wetlab_roi",
    "extract_murcko_scaffold",
    "featurize_smiles",
    "load_fixture_wetlab_bundle",
    "load_wetlab_csv_dataset",
    "preprocess_observation",
    "preprocess_observation_baseline",
    "preprocess_observation_exoskeleton",
    "simulate_clean_plate",
]
