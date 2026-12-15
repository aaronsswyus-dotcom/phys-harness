# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Frozen Dual-Subspace JEPA+SADL CPU backbone and Cloud GPU pretrained adapter interface."""

from __future__ import annotations

import copy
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
        self.register_buffer("grid_x", grid_x.view(1, 1, 16, 16).contiguous().clone())
        self.register_buffer("grid_y", grid_y.view(1, 1, 16, 16).contiguous().clone())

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


def _extract_frame_kinematics(x: torch.Tensor) -> torch.Tensor:
    """Deterministically extract 6D kinematic state [p_{t-1}, p_t, v_t] from (B, 2, H, W)."""
    bsz, _, h, w = x.shape
    coords_y = torch.linspace(0.0, 1.0, steps=h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
    coords_x = torch.linspace(0.0, 1.0, steps=w, device=x.device, dtype=x.dtype).view(1, 1, 1, w)
    # Focus mass on foreground object pixels (> 0.5) to ignore low-intensity background distractors.
    fg = F.relu(x[:, :2] - 0.5)
    mass = fg.sum(dim=(2, 3), keepdim=True) + 1e-6
    weights = fg / mass
    cx = (weights * coords_x).sum(dim=(2, 3))  # (B, 2)
    cy = (weights * coords_y).sum(dim=(2, 3))  # (B, 2)
    p0 = torch.stack([cx[:, 0], cy[:, 0]], dim=1)
    p1 = torch.stack([cx[:, 1], cy[:, 1]], dim=1)
    vel = p1 - p0
    return torch.cat([p0, p1, vel], dim=1).view(bsz, 6)


class DynResidualAdapter(nn.Module):
    """Modular slow-loop dynamics residual branch preserving frozen v1 base weights.

    Operates strictly on dynamics subspace features ``[H_dyn, H_dyn_next_pred, dyn_pred_base,
    kin_state]`` and leaves the convolutional stem and semantic subspace ``H_sem`` untouched.
    Output heads are zero-initialized so the un-trained adapter is an exact identity residual.
    """

    def __init__(self, dyn_dim: int = 16, hidden_dim: int = 32, kin_dim: int = 6) -> None:
        super().__init__()
        self.dyn_dim = dyn_dim
        self.hidden_dim = hidden_dim
        self.kin_dim = kin_dim
        self.trunk = nn.Sequential(
            nn.Linear(dyn_dim * 2 + 2 + kin_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.05),
        )
        self.delta_h_head = nn.Linear(hidden_dim, dyn_dim)
        self.delta_pos_head = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.delta_h_head.weight)
        nn.init.zeros_(self.delta_h_head.bias)
        nn.init.zeros_(self.delta_pos_head.weight)
        nn.init.zeros_(self.delta_pos_head.bias)

    def forward(
        self,
        h_dyn: torch.Tensor,
        h_dyn_next_pred: torch.Tensor,
        base_dyn_pred: torch.Tensor,
        kin_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat([h_dyn, h_dyn_next_pred, base_dyn_pred, kin_state], dim=1)
        hidden = self.trunk(feat)
        return self.delta_h_head(hidden), self.delta_pos_head(hidden)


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
        self._dyn_adapters: dict[str, nn.Module] = {}
        self._active_regime: str = "base"
        self._is_frozen: bool = False
        self._frozen_fingerprint: str | None = None
        self.training_diagnostics: dict[str, float] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def active_regime(self) -> str:
        return self._active_regime

    @property
    def registered_regimes(self) -> tuple[str, ...]:
        return ("base", *sorted(self._dyn_adapters.keys()))

    def register_dyn_adapter(self, regime_name: str, adapter_module: nn.Module) -> None:
        """Attach a modular slow-loop dynamics adapter under ``regime_name``."""
        if not regime_name or regime_name == "base":
            raise ValueError("regime_name must be a non-empty name distinct from 'base'.")
        self._dyn_adapters[regime_name] = adapter_module

    def has_dyn_adapter(self, regime_name: str) -> bool:
        return regime_name in self._dyn_adapters

    def set_active_regime(self, regime_name: str) -> None:
        if regime_name != "base" and regime_name not in self._dyn_adapters:
            raise ValueError(
                f"Unknown regime '{regime_name}'. Registered: {self.registered_regimes}"
            )
        self._active_regime = regime_name

    def freeze(self) -> str:
        """Set eval() and requires_grad_(False) on base model + all adapters, return SHA-256."""
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad_(False)
        for mod in self._dyn_adapters.values():
            mod.eval()
            for param in mod.parameters():
                param.requires_grad_(False)
        self._is_frozen = True
        self._frozen_fingerprint = self.weight_fingerprint()
        return self._frozen_fingerprint

    def all_parameters_frozen(self) -> bool:
        """Return True iff base model and all attached adapters are eval() & requires_grad=False."""
        if self._model.training:
            return False
        if any(p.requires_grad for p in self._model.parameters()):
            return False
        for mod in self._dyn_adapters.values():
            if mod.training:
                return False
            if any(p.requires_grad for p in mod.parameters()):
                return False
        return True

    def snapshot_weights(self) -> dict[str, Any]:
        """Deep-copy all base weights, attached adapters, and metadata for atomic rollback."""
        return {
            "model_id": self._model_id,
            "base_state_dict": {
                k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()
            },
            "dyn_adapters": {
                name: copy.deepcopy(mod).cpu() for name, mod in self._dyn_adapters.items()
            },
            "active_regime": self._active_regime,
            "is_frozen": self._is_frozen,
            "frozen_fingerprint": self._frozen_fingerprint,
        }

    def restore_weights(self, snapshot: dict[str, Any]) -> None:
        """Atomically restore base weights and modular adapters from ``snapshot``."""
        self._model_id = str(snapshot["model_id"])
        self._model.load_state_dict(
            {
                k: v.detach().cpu().contiguous().clone()
                for k, v in snapshot["base_state_dict"].items()
            }
        )
        self._dyn_adapters = {
            name: copy.deepcopy(mod).cpu() for name, mod in snapshot["dyn_adapters"].items()
        }
        self._active_regime = str(snapshot["active_regime"])
        self._is_frozen = bool(snapshot["is_frozen"])
        self._frozen_fingerprint = snapshot["frozen_fingerprint"]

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
        """Compute bit-exact SHA-256 fingerprint across base model and attached adapters."""
        chunks: list[bytes] = []
        state = self._model.state_dict()
        for key in sorted(state.keys()):
            tensor = state[key].detach().cpu().contiguous()
            chunks.append(key.encode("utf-8"))
            chunks.append(str(tuple(tensor.shape)).encode("utf-8"))
            chunks.append(str(tensor.dtype).encode("utf-8"))
            chunks.append(tensor.numpy().tobytes())
        for regime_name in sorted(self._dyn_adapters.keys()):
            chunks.append(f"::dyn_adapter::{regime_name}".encode())
            mod_state = self._dyn_adapters[regime_name].state_dict()
            for key in sorted(mod_state.keys()):
                tensor = mod_state[key].detach().cpu().contiguous()
                chunks.append(key.encode("utf-8"))
                chunks.append(str(tuple(tensor.shape)).encode("utf-8"))
                chunks.append(str(tensor.dtype).encode("utf-8"))
                chunks.append(tensor.numpy().tobytes())
        return self.sha256_from_chunks(chunks)

    def predict(
        self,
        inputs: np.ndarray | torch.Tensor,
        *,
        regime: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run read-only inference returning logits, dynamics prediction, H, erank, and k_tr."""
        del kwargs
        selected_regime = self._active_regime if regime is None else regime
        if selected_regime != "base" and selected_regime not in self._dyn_adapters:
            raise ValueError(
                f"Unknown inference regime '{selected_regime}'. "
                f"Registered: {self.registered_regimes}"
            )

        if isinstance(inputs, torch.Tensor):
            x = inputs.detach().to(dtype=torch.float32)
        else:
            x = torch.from_numpy(np.asarray(inputs, dtype=np.float32))

        self._model.eval()
        with torch.no_grad():
            out = self._model(x)
            h_dyn_next = out["H_dyn_next_pred"]
            dyn_pred = out["dyn_pred"]
            if selected_regime != "base":
                mod = self._dyn_adapters[selected_regime]
                mod.eval()
                kin_state = _extract_frame_kinematics(x)
                delta_h, delta_pos = mod(out["H_dyn"], h_dyn_next, dyn_pred, kin_state)
                h_dyn_next = h_dyn_next + delta_h
                dyn_pred = dyn_pred + delta_pos

        h_np = out["H"].cpu().numpy()
        h_sem_np = out["H_sem"].cpu().numpy()
        h_dyn_np = out["H_dyn"].cpu().numpy()
        h_dyn_next_np = h_dyn_next.cpu().numpy()
        sem_logits_np = out["sem_logits"].cpu().numpy()
        dyn_pred_np = dyn_pred.cpu().numpy()

        return {
            "sem_logits": sem_logits_np,
            "dyn_pred": dyn_pred_np,
            "H": h_np,
            "H_sem": h_sem_np,
            "H_dyn": h_dyn_np,
            "erank": compute_erank_np(h_np),
            "k_tr": compute_erank_np(h_dyn_next_np),
            "active_regime": selected_regime,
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
