# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Frozen Dual-Subspace JEPA+SADL CPU backbone and Cloud GPU pretrained adapter interface."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phys_harness.protocol import FrozenModelAdapter
from tracks.track2_world_model_ood.env import WorldSplitBatch


def compute_erank_np(representations: np.ndarray, eps: float = 1e-12) -> float:
    """Compute RankMe / Roy-Vetterli effective rank erank(H) on a (N, D) latent matrix."""
    mat = np.asarray(representations, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return 0.0
    if not bool(np.all(np.isfinite(mat))):
        return 0.0
    svals = np.linalg.svd(mat, compute_uv=False)
    total = float(np.sum(svals))
    if not math.isfinite(total) or total <= eps:
        return 0.0
    probs = svals / total
    probs = probs[probs > eps]
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(math.exp(entropy))


def _soft_erank_torch(representations: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Differentiable effective rank used by the SADL supply-demand log-ratio regularizer."""
    svals = torch.linalg.svdvals(representations.float())
    probs = svals / (svals.sum() + eps)
    entropy = -(probs * torch.log(probs + eps)).sum()
    return torch.exp(entropy)


class _DualSubspaceJEPASADLNet(nn.Module):
    """Lightweight CPU ConvNet splitting latent H into [H_sem(16D), H_dyn(16D)].

    Uses a shared translation-equivariant convolutional stem (no input LayerNorm so
    exposure/polarity shifts faithfully induce representation collapse), followed by:
      - translation-invariant global max pooling -> semantic subspace H_sem (16D),
      - spatial expectation / centroid pooling -> dynamics subspace H_dyn (16D).
    """

    def __init__(self, num_classes: int = 10, sem_dim: int = 16, dyn_dim: int = 16) -> None:
        super().__init__()
        self.sem_dim = sem_dim
        self.dyn_dim = dyn_dim

        self.conv = nn.Sequential(
            nn.Conv2d(2, 24, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        # Fixed normalized 16x16 coordinate grids for spatial centroid extraction.
        coords = torch.linspace(0.0, 1.0, steps=16)
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", grid_x.view(1, 1, 16, 16))
        self.register_buffer("grid_y", grid_y.view(1, 1, 16, 16))

        self.sem_proj = nn.Sequential(
            nn.Linear(32, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, sem_dim),
        )
        self.dyn_proj = nn.Sequential(
            nn.Linear(32 * 3, 48),
            nn.ReLU(inplace=True),
            nn.Linear(48, dyn_dim),
        )

        # JEPA predictor operates strictly within the 16D dynamics subspace.
        self.dyn_predictor = nn.Sequential(
            nn.Linear(dyn_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, dyn_dim),
        )

        # Linear readouts for class semantics and normalized next-step 2D position.
        self.sem_head = nn.Linear(sem_dim, num_classes)
        self.dyn_head = nn.Linear(dyn_dim, 2)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.conv(x)  # (B, 32, 16, 16)
        # Semantic subspace: translation-invariant global max pooling.
        pooled_max = feat.amax(dim=(2, 3))
        h_sem = self.sem_proj(pooled_max)

        # Dynamics subspace: spatial activation centroids + mean activation energy.
        mass = feat.sum(dim=(2, 3), keepdim=True) + 1e-4
        weights = feat / mass
        cx = (weights * self.grid_x).sum(dim=(2, 3))
        cy = (weights * self.grid_y).sum(dim=(2, 3))
        energy = feat.mean(dim=(2, 3))
        dyn_feat = torch.cat([cx, cy, energy], dim=1)
        h_dyn = self.dyn_proj(dyn_feat)

        h = torch.cat([h_sem, h_dyn], dim=1)
        return h, h_sem, h_dyn

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, h_sem, h_dyn = self.encode(x)
        h_dyn_next_pred = self.dyn_predictor(h_dyn)
        sem_logits = self.sem_head(h_sem)
        dyn_pred = self.dyn_head(h_dyn_next_pred)
        return {
            "H": h,
            "H_sem": h_sem,
            "H_dyn": h_dyn,
            "H_dyn_next_pred": h_dyn_next_pred,
            "sem_logits": sem_logits,
            "dyn_pred": dyn_pred,
        }


class DualSubspaceJEPASADLAdapter(FrozenModelAdapter):
    """Local CPU frozen JEPA+SADL world model strictly implementing FrozenModelAdapter."""

    def __init__(
        self,
        *,
        model_id: str = "jepa-sadl-dual16-cpu-v1",
        num_classes: int = 10,
        sem_dim: int = 16,
        dyn_dim: int = 16,
        sadl_target_rank: float = 8.0,
    ) -> None:
        self._model_id = model_id
        self.sadl_target_rank = sadl_target_rank
        self._model = _DualSubspaceJEPASADLNet(
            num_classes=num_classes,
            sem_dim=sem_dim,
            dyn_dim=dyn_dim,
        )
        self._is_frozen: bool = False
        self._frozen_fingerprint: str | None = None
        self.training_diagnostics: dict[str, float] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_frozen(self) -> bool:
        return self._is_frozen

    @property
    def frozen_fingerprint(self) -> str | None:
        return self._frozen_fingerprint

    def fit_and_freeze(
        self,
        train_pool: WorldSplitBatch,
        *,
        steps: int = 180,
        batch_size: int = 64,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> str:
        """Train dual-subspace JEPA+SADL on Pool 0, then permanently freeze weights."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        # Deterministically initialize weights under ``seed`` for bit-exact reproducibility.
        for module in self._model.modules():
            reset_fn = getattr(module, "reset_parameters", None)
            if callable(reset_fn):
                reset_fn()

        self._model.train()
        for param in self._model.parameters():
            param.requires_grad_(True)

        optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)
        x_all = torch.from_numpy(train_pool.frames).float()
        x_next_all = torch.from_numpy(train_pool.next_frames).float()
        y_all = torch.from_numpy(train_pool.labels).long()
        pos_next_all = torch.from_numpy(train_pool.next_pos).float()
        n_samples = x_all.shape[0]
        eff_batch = min(batch_size, n_samples)

        last_loss = 0.0
        last_sadl = 0.0
        last_ktr = 0.0
        target_rank_t = torch.tensor(self.sadl_target_rank, dtype=torch.float32)

        for _ in range(steps):
            idx = rng.integers(0, n_samples, size=eff_batch)
            xb = x_all[idx]
            xnb = x_next_all[idx]
            yb = y_all[idx]
            pb = pos_next_all[idx]

            out = self._model(xb)
            with torch.no_grad():
                _, _, h_dyn_target = self._model.encode(xnb)

            loss_sem = F.cross_entropy(out["sem_logits"], yb)
            loss_dyn_pos = F.mse_loss(out["dyn_pred"], pb)
            loss_jepa = F.mse_loss(out["H_dyn_next_pred"], h_dyn_target)

            # Squared log-ratio SADL supply-demand balance regularization + k_tr monitoring.
            rank_sem = _soft_erank_torch(out["H_sem"])
            rank_dyn = _soft_erank_torch(out["H_dyn"])
            k_tr = _soft_erank_torch(out["H_dyn_next_pred"])
            loss_sadl = (
                torch.log((rank_sem + 1e-6) / target_rank_t) ** 2
                + torch.log((rank_dyn + 1e-6) / target_rank_t) ** 2
            )

            loss = loss_sem + 30.0 * loss_dyn_pos + 0.5 * loss_jepa + 0.05 * loss_sadl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            last_loss = float(loss.detach().item())
            last_sadl = float(loss_sadl.detach().item())
            last_ktr = float(k_tr.detach().item())

        # Explicitly freeze model and record bit-exact SHA-256 weight fingerprint.
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad_(False)
        self._is_frozen = True
        self._frozen_fingerprint = self.weight_fingerprint()
        self.training_diagnostics = {
            "final_loss": last_loss,
            "final_sadl_loss": last_sadl,
            "final_k_tr": last_ktr,
            "train_steps": float(steps),
        }
        return self._frozen_fingerprint

    def weight_fingerprint(self) -> str:
        """Compute bit-exact SHA-256 fingerprint across all model parameters and buffers."""
        chunks: list[bytes] = []
        state = self._model.state_dict()
        for key in sorted(state.keys()):
            tensor = state[key].detach().cpu().contiguous()
            chunks.append(key.encode("utf-8"))
            chunks.append(str(tuple(tensor.shape)).encode("utf-8"))
            chunks.append(str(tensor.dtype).encode("utf-8"))
            chunks.append(tensor.numpy().tobytes())
        return self.sha256_from_chunks(chunks)

    def predict(self, inputs: np.ndarray | torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Run read-only inference returning logits, dynamics prediction, H, erank, and k_tr."""
        del kwargs
        if isinstance(inputs, torch.Tensor):
            x = inputs.detach().to(dtype=torch.float32)
        else:
            x = torch.from_numpy(np.asarray(inputs, dtype=np.float32))

        self._model.eval()
        with torch.no_grad():
            out = self._model(x)

        h_np = out["H"].cpu().numpy()
        h_sem_np = out["H_sem"].cpu().numpy()
        h_dyn_np = out["H_dyn"].cpu().numpy()
        h_dyn_next_np = out["H_dyn_next_pred"].cpu().numpy()
        sem_logits_np = out["sem_logits"].cpu().numpy()
        dyn_pred_np = out["dyn_pred"].cpu().numpy()

        return {
            "sem_logits": sem_logits_np,
            "dyn_pred": dyn_pred_np,
            "H": h_np,
            "H_sem": h_sem_np,
            "H_dyn": h_dyn_np,
            "erank": compute_erank_np(h_np),
            "k_tr": compute_erank_np(h_dyn_next_np),
        }


class CloudBackboneAdapter(FrozenModelAdapter):
    """Pre-reserved base adapter for mounting external cloud GPU ViT / V-JEPA 2 backbones.

    Handles device placement, spatial resolution adaptation (e.g. 32x32 -> 224x224),
    automatic parameter freezing, and SHA-256 checkpoint/weight fingerprint verification.
    """

    def __init__(
        self,
        *,
        model_id: str,
        backbone: nn.Module | None = None,
        target_resolution: tuple[int, int] = (224, 224),
        device: str = "cpu",
        checkpoint_sha256: str | None = None,
    ) -> None:
        self._model_id = model_id
        self.target_resolution = target_resolution
        self.device = torch.device(device)
        self._checkpoint_sha256 = checkpoint_sha256
        self._backbone = backbone

        if self._backbone is not None:
            self._backbone.to(self.device)
            self._backbone.eval()
            for param in self._backbone.parameters():
                param.requires_grad_(False)

    @property
    def model_id(self) -> str:
        return self._model_id

    def adapt_input_resolution(self, frames: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Resize (N, C, H, W) frames to ``target_resolution`` and adapt to 3-channel RGB."""
        if isinstance(frames, torch.Tensor):
            x = frames.detach().to(device=self.device, dtype=torch.float32)
        else:
            x = torch.from_numpy(np.asarray(frames, dtype=np.float32)).to(self.device)

        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (N, C, H, W), got shape {tuple(x.shape)}")

        if x.shape[1] == 2:
            # Map 2-frame history to 3 channels [f_{t-1}, f_t, f_t - f_{t-1}] for ViT/V-JEPA.
            diff = x[:, 1:2] - x[:, 0:1]
            x = torch.cat([x, diff], dim=1)
        elif x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        if tuple(x.shape[-2:]) != self.target_resolution:
            x = F.interpolate(
                x,
                size=self.target_resolution,
                mode="bilinear",
                align_corners=False,
            )
        return x

    def weight_fingerprint(self) -> str:
        """Return SHA-256 digest of attached nn.Module weights or remote checkpoint manifest."""
        if self._backbone is not None:
            chunks: list[bytes] = []
            state = self._backbone.state_dict()
            for key in sorted(state.keys()):
                tensor = state[key].detach().cpu().contiguous()
                chunks.append(key.encode("utf-8"))
                chunks.append(tensor.numpy().tobytes())
            return self.sha256_from_chunks(chunks)
        if self._checkpoint_sha256 is not None:
            return self._checkpoint_sha256.strip().lower()
        raise RuntimeError(
            "CloudBackboneAdapter requires either an attached nn.Module or checkpoint_sha256."
        )


class MockCloudViTBackboneAdapter(CloudBackboneAdapter):
    """Lightweight CPU mock demonstrating zero-intrusion CloudBackboneAdapter compliance."""

    def __init__(
        self,
        *,
        model_id: str = "mock-cloud-vjepa2-vit",
        target_resolution: tuple[int, int] = (64, 64),
        seed: int = 1234,
    ) -> None:
        torch.manual_seed(seed)
        backbone = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=8, stride=8),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(16 * 4, 32),
        )
        super().__init__(
            model_id=model_id,
            backbone=backbone,
            target_resolution=target_resolution,
            device="cpu",
        )
        self._sem_head = nn.Linear(16, 10)
        self._dyn_head = nn.Linear(16, 2)
        for mod in (self._sem_head, self._dyn_head):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

    def predict(self, inputs: np.ndarray | torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        assert self._backbone is not None
        x_adapted = self.adapt_input_resolution(inputs)
        with torch.no_grad():
            h = self._backbone(x_adapted)
            sem_logits = self._sem_head(h[:, :16])
            dyn_pred = torch.sigmoid(self._dyn_head(h[:, 16:]))
        h_np = h.cpu().numpy()
        return {
            "sem_logits": sem_logits.cpu().numpy(),
            "dyn_pred": dyn_pred.cpu().numpy(),
            "H": h_np,
            "erank": compute_erank_np(h_np),
            "k_tr": compute_erank_np(h_np[:, 16:]),
            "adapted_shape": tuple(x_adapted.shape),
        }
