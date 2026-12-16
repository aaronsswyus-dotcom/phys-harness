# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Clean-room deterministic physical-constraint harness RSI SDK."""

from phys_harness.audit import (
    DEFAULT_FORBIDDEN_CALLS,
    DEFAULT_FORBIDDEN_MODULES,
    AuditResult,
    HarnessAuditor,
    HookCall,
)
from phys_harness.dual_rsi import (
    BlindDualRSIRouter,
    EvolvableSlowLoopExecutor,
    HarnessRepairTicket,
    RouterCalibrationProfile,
    RoutingDecision,
    SlowLoopRecipe,
)
from phys_harness.evolver import (
    EvolutionRunResult,
    OpenAICompatEvolver,
    TokenUsage,
    WorkspaceToolBox,
)
from phys_harness.flywheel import CycleObservation, FlywheelController
from phys_harness.gate_git import (
    GateDecision,
    GitGateError,
    WorkspaceGitGate,
    should_accept_candidate,
)
from phys_harness.intent_adapter import (
    VALID_EXECUTION_MODES,
    IntentPolicyAdapter,
    IntentStepContext,
    LatentTelemetry,
    PolicyStepOutput,
    validate_causal_history,
)
from phys_harness.production_gates import (
    FuzzCase,
    FuzzSafetyGate,
    LatencyGate,
    build_default_numeric_fuzz_cases,
)
from phys_harness.protocol import (
    EscalationTicket,
    EvalReport,
    EvalSampleResult,
    FrozenModelAdapter,
    GateCheckResult,
)
from phys_harness.slow_loop import (
    SlowLoopExecutor,
    WeightGateDecision,
    WeightTransitionRecord,
)
from phys_harness.slow_loop_evolver import (
    DEFAULT_ENTRY_FUNCTION,
    SLOW_LOOP_FORBIDDEN_CALLS,
    SLOW_LOOP_FORBIDDEN_DUNDER_ATTRS,
    SLOW_LOOP_FORBIDDEN_MODULES,
    VALID_FAILURE_STAGES,
    DualRSIRoundRecord,
    LiveSlowLoopEvolutionResult,
    LiveSlowLoopEvolutionRunner,
    SlowLoopCodeAuditor,
    SlowLoopDiagnosticReport,
    sha256_text,
)
from phys_harness.verifier import TwoStageHardGateVerifier, clamp

__all__ = [
    "AuditResult",
    "BlindDualRSIRouter",
    "CycleObservation",
    "DEFAULT_ENTRY_FUNCTION",
    "DEFAULT_FORBIDDEN_CALLS",
    "DEFAULT_FORBIDDEN_MODULES",
    "DualRSIRoundRecord",
    "EscalationTicket",
    "EvalReport",
    "EvalSampleResult",
    "EvolvableSlowLoopExecutor",
    "EvolutionRunResult",
    "FlywheelController",
    "FrozenModelAdapter",
    "FuzzCase",
    "FuzzSafetyGate",
    "GateCheckResult",
    "GateDecision",
    "GitGateError",
    "HarnessAuditor",
    "HarnessRepairTicket",
    "HookCall",
    "IntentPolicyAdapter",
    "IntentStepContext",
    "LatencyGate",
    "LatentTelemetry",
    "LiveSlowLoopEvolutionResult",
    "LiveSlowLoopEvolutionRunner",
    "OpenAICompatEvolver",
    "PolicyStepOutput",
    "RouterCalibrationProfile",
    "RoutingDecision",
    "SLOW_LOOP_FORBIDDEN_CALLS",
    "SLOW_LOOP_FORBIDDEN_DUNDER_ATTRS",
    "SLOW_LOOP_FORBIDDEN_MODULES",
    "SlowLoopCodeAuditor",
    "SlowLoopDiagnosticReport",
    "SlowLoopExecutor",
    "SlowLoopRecipe",
    "TokenUsage",
    "TwoStageHardGateVerifier",
    "VALID_EXECUTION_MODES",
    "VALID_FAILURE_STAGES",
    "WeightGateDecision",
    "WeightTransitionRecord",
    "WorkspaceGitGate",
    "WorkspaceToolBox",
    "build_default_numeric_fuzz_cases",
    "clamp",
    "sha256_text",
    "should_accept_candidate",
    "validate_causal_history",
]

__version__ = "0.4.0"
