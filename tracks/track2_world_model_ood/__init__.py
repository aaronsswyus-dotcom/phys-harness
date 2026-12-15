# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 2: Frozen world-model OOD guardrails and fast-slow escalation protocol."""

from tracks.track2_world_model_ood.backbones import (
    CloudBackboneAdapter,
    DualSubspaceJEPASADLAdapter,
    MockCloudViTBackboneAdapter,
    compute_erank_np,
)
from tracks.track2_world_model_ood.env import (
    PROTOTYPES,
    PhysicsWorldGenerator,
    Track2DatasetBundle,
    WorldSplitBatch,
)
from tracks.track2_world_model_ood.verifier import (
    TRACK2_ALLOWED_MODULES,
    BaselineIDMetrics,
    WorldModelOODVerifier,
    compute_classification_acc,
    compute_pos_r2,
)

__all__ = [
    "BaselineIDMetrics",
    "CloudBackboneAdapter",
    "DualSubspaceJEPASADLAdapter",
    "MockCloudViTBackboneAdapter",
    "PROTOTYPES",
    "PhysicsWorldGenerator",
    "TRACK2_ALLOWED_MODULES",
    "Track2DatasetBundle",
    "WorldModelOODVerifier",
    "WorldSplitBatch",
    "compute_classification_acc",
    "compute_erank_np",
    "compute_pos_r2",
]
