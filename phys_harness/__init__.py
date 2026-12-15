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
from phys_harness.verifier import TwoStageHardGateVerifier, clamp

__all__ = [
    "AuditResult",
    "CycleObservation",
    "DEFAULT_FORBIDDEN_CALLS",
    "DEFAULT_FORBIDDEN_MODULES",
    "EscalationTicket",
    "EvalReport",
    "EvalSampleResult",
    "EvolutionRunResult",
    "FlywheelController",
    "FrozenModelAdapter",
    "GateCheckResult",
    "GateDecision",
    "GitGateError",
    "HarnessAuditor",
    "HookCall",
    "OpenAICompatEvolver",
    "SlowLoopExecutor",
    "TokenUsage",
    "TwoStageHardGateVerifier",
    "WeightGateDecision",
    "WeightTransitionRecord",
    "WorkspaceGitGate",
    "WorkspaceToolBox",
    "clamp",
    "should_accept_candidate",
]

__version__ = "0.2.0"
