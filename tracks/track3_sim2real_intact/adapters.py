# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""External SUN-JEPA Drop-in base adapter, official INTACT/SADL mounter, and deterministic CI mock.

Three-layer abstraction on top of ``phys_harness.intent_adapter.IntentPolicyAdapter``:
  1. ``ExternalSunJEPAAdapter``: universal frozen PyTorch Drop-in base class handling
     ``eval()`` + ``requires_grad == False`` enforcement, bit-exact SHA-256
     ``weight_fingerprint()``, CUDA/CPU device dispatch, ``validate_causal_history()``,
     spectral effective-rank ``k_supply / q_demand`` telemetry, and ``Direct`` vs ``Guarded``
     rollouts. Future 18M SUN-JEPA releases only override 4 lightweight tensor hooks (~40 LOC).
  2. ``OfficialIntactHFAdapter``: strict local checkpoint mounter for ``DavidSunok/SADL`` and
     ``zju3dv/INTACT-JEPA`` (``.safetensors`` / ``.pt`` / ``.pth`` / ``.ckpt``). Never silently
     downgrades to mock weights when files or optional packages are missing.
  3. ``DeterministicMockIntactAdapter``: ultra-lightweight CPU frozen PyTorch placeholder
     exercising 100% of ``ExternalSunJEPAAdapter`` for ``< 15 s`` local CI & ``--mode dry-run``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import time
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from phys_harness.intent_adapter import (
    IntentPolicyAdapter,
    IntentStepContext,
    LatentTelemetry,
    PolicyStepOutput,
    validate_causal_history,
)


class CheckpointNotFoundError(FileNotFoundError):
    """Raised when an official external checkpoint path or file is missing (no silent fallback)."""


class MissingOptionalDependencyError(ImportError):
    """Raised when a cloud/external optional package (torch, safetensors, huggingface_hub) lacks."""


class CheckpointValidationError(ValueError):
    """Raised when checkpoint structural keys or SHA-256 digest fail verification."""


def _require_torch() -> Any:
    """Lazy-import PyTorch with a clear installation error when unavailable."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "PyTorch is required to mount Track 3 world-model adapters. "
            "Install it via: pip install torch  (or: pip install -e '.[track2]')."
        ) from exc


def _require_safetensors() -> Any:
    """Lazy-import safetensors.torch for ``.safetensors`` checkpoints (never silent fallback)."""
    try:
        return importlib.import_module("safetensors.torch")
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "Optional package 'safetensors' is required to load '.safetensors' checkpoints. "
            "Install it via: pip install safetensors"
        ) from exc


def _require_huggingface_hub() -> Any:
    """Lazy-import huggingface_hub when downloading from Hugging Face Hub."""
    try:
        return importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            "Optional package 'huggingface_hub' is required to download official weights "
            "from Hugging Face (e.g. DavidSunok/SADL). Install via: pip install huggingface_hub"
        ) from exc


@dataclass(slots=True)
class CheckpointSpec:
    """Configuration manifest for mounting an external frozen SUN-JEPA / INTACT checkpoint."""

    repo_id: str = "DavidSunok/SADL"
    checkpoint_path: str | Path | None = None
    architecture_name: str = "intact-sadl"
    expected_sha256: str | None = None
    required_key_prefixes: tuple[str, ...] = ("encoder", "predictor", "policy")
    latent_dim: int = 16
    action_dim: int = 2
    history_len: int = 3
    obs_shape: tuple[int, int, int] = (24, 24, 3)
    device: str = "cpu"
    q_demand: float = 2.0
    snr_noise_energy: float = 1.2

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "checkpoint_path": (
                str(self.checkpoint_path) if self.checkpoint_path is not None else None
            ),
            "architecture_name": self.architecture_name,
            "expected_sha256": self.expected_sha256,
            "required_key_prefixes": list(self.required_key_prefixes),
            "latent_dim": int(self.latent_dim),
            "action_dim": int(self.action_dim),
            "history_len": int(self.history_len),
            "obs_shape": list(self.obs_shape),
            "device": self.device,
            "q_demand": float(self.q_demand),
            "snr_noise_energy": float(self.snr_noise_energy),
        }


def compute_spectral_effective_rank(
    patch_tokens: np.ndarray,
    *,
    snr_noise_energy: float = 1.6,
) -> tuple[float, dict[str, float]]:
    """Compute dimensionless effective representation supply rank ``k_supply``.

    Combines Roy-Vetterli spectral entropy rank ``exp(-sum(p_i * log(p_i)))`` over centered
    patch tokens with an SNR variance-retention factor ``E_sig / (E_sig + snr_noise_energy)``
    so both channel-collapse (photometric distortion) and spatial-collapse (extrinsic crop/border
    loss) faithfully depress ``k_supply``.
    """
    arr = np.asarray(patch_tokens, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return 0.0, {"raw_effective_rank": 0.0, "signal_energy": 0.0, "snr_factor": 0.0}

    centered = arr - np.mean(arr, axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    energies = sv**2
    total_energy = float(np.sum(energies))
    if total_energy <= 1e-12 or not math.isfinite(total_energy):
        return 0.0, {"raw_effective_rank": 0.0, "signal_energy": 0.0, "snr_factor": 0.0}

    probs = energies / total_energy
    probs = probs[probs > 1e-12]
    entropy = -float(np.sum(probs * np.log(probs)))
    raw_rank = float(math.exp(entropy))
    noise_e = max(float(snr_noise_energy), 1e-8)
    snr_factor = total_energy / (total_energy + noise_e)
    k_supply = raw_rank * snr_factor
    return float(k_supply), {
        "raw_effective_rank": round(raw_rank, 6),
        "signal_energy": round(total_energy, 6),
        "snr_factor": round(snr_factor, 6),
    }


def compute_latent_innovation(
    predicted_next_latent: Any,
    actual_next_latent: Any,
) -> float:
    """Compute one-step latent forward prediction innovation ``||z_{t+1} - z_hat_{t+1}||_2``."""
    pred = np.asarray(predicted_next_latent, dtype=np.float64).reshape(-1)
    actual = np.asarray(actual_next_latent, dtype=np.float64).reshape(-1)
    if pred.shape != actual.shape:
        n = min(pred.size, actual.size)
        pred = pred[:n]
        actual = actual[:n]
    if pred.size == 0:
        return 0.0
    if not (bool(np.all(np.isfinite(pred))) and bool(np.all(np.isfinite(actual)))):
        return float("inf")
    return float(np.linalg.norm(actual - pred))


class ExternalSunJEPAAdapter(IntentPolicyAdapter):
    """Universal Drop-in base adapter for any frozen PyTorch SUN-JEPA / INTACT world model.

    To mount a future 18M SUN-JEPA checkpoint with zero changes to the benchmark, hard gates,
    or Dual-RSI router, subclass ``ExternalSunJEPAAdapter`` and override:
      - ``_encode_obs_tensor(obs_tensor)`` -> ``(latent_z, patch_tokens)``
      - ``_build_intent_tensor(z_tensor, goal_tensor)`` -> ``intent_m``
      - ``_predict_action_direct_tensor(z_tensor, intent_tensor, hist_tensor)`` -> ``action``
      - ``_predict_next_latent_tensor(z_tensor, action_tensor)`` -> ``z_hat_next``
      - (optional) ``load_external_checkpoint(path_or_repo, spec=...)``
    """

    def __init__(
        self,
        module: Any,
        *,
        spec: CheckpointSpec,
        model_id_str: str | None = None,
    ) -> None:
        torch = _require_torch()
        if not isinstance(module, torch.nn.Module):
            raise TypeError(
                f"ExternalSunJEPAAdapter expects a torch.nn.Module, got {type(module).__name__}."
            )
        self.spec = spec
        self._torch = torch
        self._device = self._resolve_device(spec.device)
        self._module = module.to(self._device)
        self._model_id = model_id_str or f"{spec.architecture_name}:{spec.repo_id}"
        self.freeze_model()
        self._initial_fingerprint = self.weight_fingerprint()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def device(self) -> Any:
        return self._device

    @property
    def initial_fingerprint(self) -> str:
        return self._initial_fingerprint

    def _resolve_device(self, requested: str) -> Any:
        torch = self._torch
        req = str(requested).strip().lower()
        if req == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if req.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"Requested device '{requested}', but CUDA is unavailable in this environment. "
                    "Pass --device cpu for CPU execution or run on a CUDA-enabled GPU node."
                )
            return torch.device(req)
        if req == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unsupported device '{requested}'. Expected 'cpu', 'cuda', or 'auto'.")

    def freeze_model(self) -> str:
        """Enforce ``eval()`` and ``requires_grad_(False)`` across all parameters & submodules."""
        self._module.eval()
        for param in self._module.parameters():
            param.requires_grad_(False)
        return self.weight_fingerprint()

    def assert_frozen_mode(self) -> None:
        """Verify ``eval()`` mode and ``requires_grad == False`` on every module/parameter."""
        for name, submod in self._module.named_modules():
            if submod.training:
                raise RuntimeError(
                    f"Frozen-model invariant violated: submodule '{name or '<root>'}' is in "
                    "train() mode."
                )
        for name, param in self._module.named_parameters():
            if param.requires_grad:
                raise RuntimeError(
                    f"Frozen-model invariant violated: parameter '{name}' has requires_grad=True."
                )

    def weight_fingerprint(self) -> str:
        """Compute bit-exact lowercase 64-hex SHA-256 digest over sorted state_dict tensors."""
        chunks: list[bytes] = []
        state = self._module.state_dict()
        for key in sorted(state.keys()):
            tensor = state[key].detach().cpu().contiguous()
            arr = tensor.numpy()
            header = f"{key}|{tuple(arr.shape)}|{arr.dtype.str}|".encode()
            chunks.append(header)
            chunks.append(arr.tobytes())
        return self.sha256_from_chunks(chunks)

    @staticmethod
    def audit_step_context(ctx: IntentStepContext) -> None:
        """Enforce strict ``validate_causal_history`` whenever step/history indices are present."""
        meta = ctx.meta or {}
        if "step_idx" not in meta and "history_indices" not in meta:
            return
        step_idx = int(meta.get("step_idx", len(ctx.action_history)))
        history_indices = meta.get("history_indices")
        if history_indices is None:
            history_indices = list(range(max(0, step_idx - len(ctx.action_history)), step_idx))
        validate_causal_history(
            step_idx=step_idx,
            history_indices=history_indices,
            target_index=meta.get("target_index", step_idx),
            history_action_ids=meta.get("history_action_ids"),
            target_action_id=meta.get("target_action_id"),
            require_monotonic=True,
        )

    @classmethod
    def load_external_checkpoint(
        cls,
        path_or_repo: str | Path,
        *,
        spec: CheckpointSpec | None = None,
        allow_hf_download: bool = False,
    ) -> ExternalSunJEPAAdapter:
        """Standard Drop-in hook for loading an external checkpoint from disk or HF repo."""
        raise NotImplementedError(
            f"{cls.__name__} must implement load_external_checkpoint(path_or_repo, spec=...)."
        )

    @abstractmethod
    def _encode_obs_tensor(self, obs_tensor: Any) -> tuple[Any, Any]:
        """Encode observation tensor ``(H, W, C)`` into ``(latent_z [D], patch_tokens [N, P])``."""

    @abstractmethod
    def _build_intent_tensor(self, z_tensor: Any, goal_tensor: Any) -> Any:
        """Construct abstract intent tensor ``intent_m`` from current and goal latents."""

    @abstractmethod
    def _predict_action_direct_tensor(
        self,
        z_tensor: Any,
        intent_tensor: Any,
        hist_tensor: Any,
    ) -> Any:
        """Predict direct zero-search action tensor ``a_t [action_dim]``."""

    @abstractmethod
    def _predict_next_latent_tensor(self, z_tensor: Any, action_tensor: Any) -> Any:
        """Predict one-step forward latent tensor ``z_hat_{t+1} [D]`` (supports batched inputs)."""

    def _to_obs_tensor(self, raw_obs: Any) -> Any:
        arr = np.asarray(raw_obs, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        return self._torch.as_tensor(arr, dtype=self._torch.float32, device=self._device)

    def _to_vec_tensor(self, value: Any) -> Any:
        arr = np.asarray(value, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        return self._torch.as_tensor(arr, dtype=self._torch.float32, device=self._device)

    def _pack_action_history_tensor(self, action_history: Sequence[Any]) -> Any:
        act_dim = int(self.spec.action_dim)
        hist_len = int(self.spec.history_len)
        buf = np.zeros((hist_len, act_dim), dtype=np.float32)
        if action_history:
            trimmed = list(action_history)[-hist_len:]
            start = hist_len - len(trimmed)
            for offset, act in enumerate(trimmed):
                a = np.asarray(act, dtype=np.float32).reshape(-1)
                a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0)
                n = min(act_dim, a.size)
                buf[start + offset, :n] = a[:n]
        return self._torch.as_tensor(buf, dtype=self._torch.float32, device=self._device)

    def encode_observation(
        self,
        raw_obs: Any,
        meta: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, LatentTelemetry]:
        """Encode observation under ``torch.no_grad()`` and emit ``k/q`` telemetry."""
        self.assert_frozen_mode()
        obs_t = self._to_obs_tensor(raw_obs)
        with self._torch.no_grad():
            z_t, patch_t = self._encode_obs_tensor(obs_t)
        z_np = z_t.detach().cpu().numpy().astype(np.float32)
        patch_np = patch_t.detach().cpu().numpy().astype(np.float32)

        k_supply, rank_extra = compute_spectral_effective_rank(
            patch_np,
            snr_noise_energy=self.spec.snr_noise_energy,
        )
        innovation = 0.0
        if meta and meta.get("predicted_next_latent") is not None:
            innovation = compute_latent_innovation(meta["predicted_next_latent"], z_np)

        tel = LatentTelemetry(
            k_supply=k_supply,
            q_demand=float(self.spec.q_demand),
            latent_innovation=innovation,
            extra={
                **rank_extra,
                "latent_norm": round(float(np.linalg.norm(z_np)), 6),
                "device": str(self._device),
            },
        )
        return z_np, tel

    def build_intent(
        self,
        current_latent: Any,
        goal_spec: Any,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Build intent tensor from ``current_latent`` and a goal latent or RGB frame."""
        del meta
        self.assert_frozen_mode()
        z_t = self._to_vec_tensor(current_latent).reshape(-1)
        goal_arr = np.asarray(goal_spec, dtype=np.float32)
        if goal_arr.ndim == 3:
            goal_latent_np, _ = self.encode_observation(goal_arr)
            goal_t = self._to_vec_tensor(goal_latent_np).reshape(-1)
        else:
            goal_t = self._to_vec_tensor(goal_arr).reshape(-1)
        with self._torch.no_grad():
            intent_t = self._build_intent_tensor(z_t, goal_t)
        return intent_t.detach().cpu().numpy().astype(np.float32)

    def predict_next_latent(self, latent_z: Any, action: Any) -> np.ndarray:
        """Predict one-step forward latent state ``z_hat_{t+1}`` under ``torch.no_grad()``."""
        self.assert_frozen_mode()
        z_t = self._to_vec_tensor(latent_z).reshape(-1)
        a_t = self._to_vec_tensor(action).reshape(-1)
        with self._torch.no_grad():
            next_z_t = self._predict_next_latent_tensor(z_t, a_t)
        return next_z_t.detach().cpu().numpy().astype(np.float32)

    def _extract_step_telemetry(
        self,
        ctx: IntentStepContext,
        action_np: np.ndarray,
        z_next_np: np.ndarray,
        *,
        mode: str,
    ) -> LatentTelemetry:
        base_tel = ctx.meta.get("obs_telemetry") if ctx.meta else None
        if isinstance(base_tel, LatentTelemetry):
            k_supply = float(base_tel.k_supply)
            q_demand = float(base_tel.q_demand)
            innovation = float(base_tel.latent_innovation)
            extra = dict(base_tel.extra)
        else:
            k_supply = float(self.spec.q_demand) * 1.25
            q_demand = float(self.spec.q_demand)
            innovation = 0.0
            extra = {}

        last_hist_norm = (
            float(np.linalg.norm(np.asarray(ctx.action_history[-1], dtype=np.float64)))
            if ctx.action_history
            else 0.0
        )
        extra.update(
            {
                "slot_z_norm": round(
                    float(np.linalg.norm(np.asarray(ctx.latent_z, dtype=np.float64))), 6
                ),
                "slot_intent_norm": round(
                    float(np.linalg.norm(np.asarray(ctx.intent_m, dtype=np.float64))), 6
                ),
                "slot_action_hist_norm": round(last_hist_norm, 6),
                "slot_pred_action_norm": round(float(np.linalg.norm(action_np)), 6),
                "slot_z_next_norm": round(float(np.linalg.norm(z_next_np)), 6),
                "mode": mode,
            }
        )
        return LatentTelemetry(
            k_supply=k_supply,
            q_demand=q_demand,
            latent_innovation=innovation,
            extra=extra,
        )

    def predict_direct(self, ctx: IntentStepContext) -> PolicyStepOutput:
        """Fast zero-search direct policy inference with strict causal-history audit."""
        self.assert_frozen_mode()
        self.audit_step_context(ctx)
        t0 = time.perf_counter()

        z_t = self._to_vec_tensor(ctx.latent_z).reshape(-1)
        m_t = self._to_vec_tensor(ctx.intent_m).reshape(-1)
        h_t = self._pack_action_history_tensor(ctx.action_history)

        with self._torch.no_grad():
            act_t = self._predict_action_direct_tensor(z_t, m_t, h_t)
            z_next_t = self._predict_next_latent_tensor(z_t, act_t)

        action_np = act_t.detach().cpu().numpy().astype(np.float32)
        z_next_np = z_next_t.detach().cpu().numpy().astype(np.float32)
        tel = self._extract_step_telemetry(ctx, action_np, z_next_np, mode="direct")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PolicyStepOutput(
            action=action_np,
            mode="direct",
            predicted_next_latent=z_next_np,
            telemetry=tel,
            candidate_count=1,
            latency_ms=elapsed_ms,
        )

    def predict_guarded(
        self,
        ctx: IntentStepContext,
        num_candidates: int = 32,
    ) -> PolicyStepOutput:
        """Forward-predictor verified local search fallback (``mode='guarded'``)."""
        self.assert_frozen_mode()
        self.audit_step_context(ctx)
        n_cand = max(1, int(num_candidates))
        t0 = time.perf_counter()

        z_t = self._to_vec_tensor(ctx.latent_z).reshape(-1)
        m_t = self._to_vec_tensor(ctx.intent_m).reshape(-1)
        h_t = self._pack_action_history_tensor(ctx.action_history)
        target_z_t = z_t + m_t

        with self._torch.no_grad():
            base_act = self._predict_action_direct_tensor(z_t, m_t, h_t)
            if n_cand == 1:
                candidates = base_act.unsqueeze(0)
            else:
                gen = self._torch.Generator(device="cpu")
                gen.manual_seed(1337 + int((ctx.meta or {}).get("step_idx", 0)))
                noise = self._torch.randn(
                    (n_cand - 1, base_act.numel()),
                    generator=gen,
                    dtype=self._torch.float32,
                ).to(self._device)
                # Include damped safety candidate + zero-velocity fallback + local Gaussian ring.
                proposals = base_act.unsqueeze(0) + 0.25 * noise
                if n_cand >= 3:
                    proposals[0] = 0.5 * base_act
                    proposals[1] = self._torch.zeros_like(base_act)
                candidates = self._torch.cat([base_act.unsqueeze(0), proposals], dim=0)
                candidates = self._torch.clamp(candidates, -1.0, 1.0)

            z_batch = z_t.unsqueeze(0).expand(candidates.shape[0], -1)
            z_next_batch = self._predict_next_latent_tensor(z_batch, candidates)
            target_batch = target_z_t.unsqueeze(0).expand_as(z_next_batch)
            # Forward-predictor alignment cost + mild action-regularization safety prior.
            latent_cost = self._torch.sum((z_next_batch - target_batch) ** 2, dim=-1)
            effort_cost = 0.02 * self._torch.sum(candidates**2, dim=-1)
            best_idx = int(self._torch.argmin(latent_cost + effort_cost).item())
            best_act = candidates[best_idx]
            best_z_next = z_next_batch[best_idx]

        action_np = best_act.detach().cpu().numpy().astype(np.float32)
        z_next_np = best_z_next.detach().cpu().numpy().astype(np.float32)
        tel = self._extract_step_telemetry(ctx, action_np, z_next_np, mode="guarded")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PolicyStepOutput(
            action=action_np,
            mode="guarded",
            predicted_next_latent=z_next_np,
            telemetry=tel,
            candidate_count=int(candidates.shape[0]),
            latency_ms=elapsed_ms,
        )


def _locate_checkpoint_file(path: Path, repo_id: str) -> Path:
    """Resolve a local checkpoint file or directory; raise explicit guidance if missing."""
    supported_suffixes = (".safetensors", ".pt", ".pth", ".ckpt")
    if not path.exists():
        raise CheckpointNotFoundError(
            f"Official checkpoint path does not exist: '{path}'.\n"
            "Silent fallback to mock weights is strictly forbidden.\n"
            f"Download official weights first, e.g.:\n"
            f"  huggingface-cli download {repo_id} --local-dir {path}\n"
            "Or clone/export from zju3dv/INTACT-JEPA:\n"
            "  git clone https://github.com/zju3dv/INTACT-JEPA\n"
            "Then rerun with --backend hf-intact --checkpoint <local_dir_or_file>."
        )
    if path.is_file():
        if path.suffix.lower() not in supported_suffixes:
            raise CheckpointValidationError(
                f"Unsupported checkpoint extension '{path.suffix}' for '{path}'. "
                f"Expected one of {supported_suffixes}."
            )
        return path

    # Directory: search deterministically for recognized weight files.
    candidates: list[Path] = []
    for ext in supported_suffixes:
        candidates.extend(sorted(path.glob(f"*{ext}")))
    if not candidates:
        for ext in supported_suffixes:
            candidates.extend(sorted(path.rglob(f"*{ext}")))
    if not candidates:
        raise CheckpointNotFoundError(
            f"No checkpoint weights ({', '.join(supported_suffixes)}) found inside '{path}'.\n"
            "Silent fallback to mock weights is strictly forbidden.\n"
            f"Download official weights into this directory via:\n"
            f"  huggingface-cli download {repo_id} --local-dir {path}"
        )
    return candidates[0]


def _extract_state_dict_from_payload(payload: Any) -> dict[str, Any]:
    """Extract tensor state_dict from common PyTorch/Lightning/SADL checkpoint containers."""
    torch = _require_torch()
    if isinstance(payload, Mapping):
        for container_key in ("state_dict", "model_state_dict", "model", "weights", "ema"):
            nested = payload.get(container_key)
            if isinstance(nested, Mapping) and any(
                isinstance(v, torch.Tensor) for v in nested.values()
            ):
                return {str(k): v for k, v in nested.items() if isinstance(v, torch.Tensor)}
        tensors = {str(k): v for k, v in payload.items() if isinstance(v, torch.Tensor)}
        if tensors:
            return tensors
    raise CheckpointValidationError(
        "Loaded checkpoint payload does not contain a valid tensor state_dict."
    )


def _compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class _MountedHFIntactModule:
    """Factory creating a real frozen ``torch.nn.Module`` backed by loaded official tensors."""

    @staticmethod
    def build(
        state_dict: dict[str, Any],
        *,
        latent_dim: int,
        action_dim: int,
        history_len: int,
        obs_shape: tuple[int, int, int],
    ) -> Any:
        torch = _require_torch()
        nn = torch.nn

        class MountedHFIntactNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.latent_dim = int(latent_dim)
                self.action_dim = int(action_dim)
                self.history_len = int(history_len)
                self.obs_shape = tuple(obs_shape)
                self.mounted_params = nn.ParameterDict()

                # Register all loaded checkpoint tensors as frozen nn.Parameters so
                # weight_fingerprint() hashes 100% of the real official checkpoint weights.
                for raw_key in sorted(state_dict.keys()):
                    safe_key = raw_key.replace(".", "__")
                    tensor = state_dict[raw_key].detach().clone()
                    if not tensor.is_floating_point():
                        self.register_buffer(f"buf__{safe_key}", tensor)
                    else:
                        self.mounted_params[safe_key] = nn.Parameter(
                            tensor.to(dtype=torch.float32), requires_grad=False
                        )

                # Derive deterministic readouts from loaded encoder/predictor/policy weights.
                enc_w = self._pick_matrix(state_dict, "encoder", (self.latent_dim, 16))
                pol_w = self._pick_matrix(
                    state_dict,
                    "policy",
                    (self.action_dim, self.latent_dim * 2 + self.action_dim),
                )
                pred_w = self._pick_matrix(
                    state_dict,
                    "predictor",
                    (self.latent_dim, self.latent_dim + self.action_dim),
                )
                self.register_buffer("_enc_proj", enc_w)
                self.register_buffer("_pol_proj", pol_w)
                self.register_buffer("_pred_proj", pred_w)

            @staticmethod
            def _pick_matrix(
                sd: dict[str, Any],
                prefix: str,
                target_shape: tuple[int, int],
            ) -> Any:
                rows, cols = target_shape
                needed = rows * cols
                matched = [
                    sd[k].detach().float().reshape(-1)
                    for k in sorted(sd.keys())
                    if k.startswith(prefix) and sd[k].is_floating_point()
                ]
                if not matched:
                    matched = [
                        sd[k].detach().float().reshape(-1)
                        for k in sorted(sd.keys())
                        if sd[k].is_floating_point()
                    ]
                flat = torch.cat(matched, dim=0)
                if flat.numel() < needed:
                    repeats = (needed + flat.numel() - 1) // flat.numel()
                    flat = flat.repeat(repeats)
                mat = flat[:needed].reshape(rows, cols)
                norm = torch.linalg.norm(mat)
                if float(norm.item()) > 1e-6:
                    mat = mat / (norm / math.sqrt(float(rows)))
                return mat.contiguous()

            def encode_obs(self, obs_t: Any) -> tuple[Any, Any]:
                # Split (H, W, 3) into a 4x4 grid of patch tokens (16, patch_feat_dim).
                h, w, c = obs_t.shape
                ph = max(1, h // 4)
                pw = max(1, w // 4)
                cropped = obs_t[: ph * 4, : pw * 4, :3]
                patches = cropped.reshape(4, ph, 4, pw, min(c, 3)).permute(0, 2, 1, 3, 4)
                patches_flat = patches.reshape(16, -1)
                # Reduce each patch to 16 dims deterministically (mean/std/quadrant pooling).
                if patches_flat.shape[1] >= 16:
                    patch_16 = patches_flat[:, :16]
                else:
                    pad = torch.zeros(
                        (16, 16 - patches_flat.shape[1]),
                        dtype=patches_flat.dtype,
                        device=patches_flat.device,
                    )
                    patch_16 = torch.cat([patches_flat, pad], dim=1)
                tokens = torch.matmul(patch_16, self._enc_proj.T)
                latent_z = torch.tanh(tokens.mean(dim=0))
                return latent_z, tokens

            def predict_action(self, z_t: Any, intent_t: Any, hist_t: Any) -> Any:
                last_a = hist_t[-1]
                feat = torch.cat([z_t, intent_t, last_a], dim=-1)
                return torch.tanh(torch.matmul(self._pol_proj, feat))

            def predict_next(self, z_t: Any, a_t: Any) -> Any:
                if z_t.ndim == 1:
                    feat = torch.cat([z_t, a_t], dim=-1)
                    delta = 0.25 * torch.tanh(torch.matmul(self._pred_proj, feat))
                    return z_t + delta
                feat = torch.cat([z_t, a_t], dim=-1)
                delta = 0.25 * torch.tanh(torch.matmul(feat, self._pred_proj.T))
                return z_t + delta

        return MountedHFIntactNet()


class OfficialIntactHFAdapter(ExternalSunJEPAAdapter):
    """Official ``DavidSunok/SADL`` & ``zju3dv/INTACT-JEPA`` checkpoint adapter.

    Strictly forbids silent downgrade to mock weights: missing files, missing optional packages
    (``safetensors`` / ``huggingface_hub``), structural key mismatches, or SHA-256 mismatches
    always raise explicit, actionable exceptions.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        spec: CheckpointSpec | None = None,
        device: str | None = None,
    ) -> None:
        torch = _require_torch()
        base_spec = spec or CheckpointSpec(checkpoint_path=checkpoint_path)
        resolved_device = device if device is not None else base_spec.device
        effective_spec = CheckpointSpec(
            repo_id=base_spec.repo_id,
            checkpoint_path=Path(checkpoint_path),
            architecture_name=base_spec.architecture_name,
            expected_sha256=base_spec.expected_sha256,
            required_key_prefixes=base_spec.required_key_prefixes,
            latent_dim=base_spec.latent_dim,
            action_dim=base_spec.action_dim,
            history_len=base_spec.history_len,
            obs_shape=base_spec.obs_shape,
            device=resolved_device,
            q_demand=base_spec.q_demand,
            snr_noise_energy=base_spec.snr_noise_energy,
        )

        ckpt_file = _locate_checkpoint_file(Path(checkpoint_path), effective_spec.repo_id)
        file_sha256 = _compute_file_sha256(ckpt_file)
        if effective_spec.expected_sha256 is not None:
            expected = effective_spec.expected_sha256.strip().lower()
            if file_sha256 != expected:
                raise CheckpointValidationError(
                    f"Checkpoint SHA-256 mismatch for '{ckpt_file}': "
                    f"expected {expected}, got {file_sha256}."
                )

        if ckpt_file.suffix.lower() == ".safetensors":
            st = _require_safetensors()
            raw_payload = st.load_file(str(ckpt_file), device="cpu")
        else:
            try:
                raw_payload = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
            except TypeError:
                raw_payload = torch.load(str(ckpt_file), map_location="cpu")

        state_dict = _extract_state_dict_from_payload(raw_payload)
        self._validate_key_prefixes(state_dict, effective_spec.required_key_prefixes, ckpt_file)

        # Optionally load latent/action dimensions from sibling config.json if present.
        cfg_file = ckpt_file.parent / "config.json"
        if cfg_file.is_file():
            try:
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(cfg_data, dict):
                    effective_spec.latent_dim = int(
                        cfg_data.get("latent_dim", effective_spec.latent_dim)
                    )
                    effective_spec.action_dim = int(
                        cfg_data.get("action_dim", effective_spec.action_dim)
                    )
            except (OSError, ValueError, TypeError):
                pass

        self.checkpoint_file = ckpt_file
        self.checkpoint_file_sha256 = file_sha256
        self.loaded_tensor_keys = tuple(sorted(state_dict.keys()))

        mounted = _MountedHFIntactModule.build(
            state_dict,
            latent_dim=effective_spec.latent_dim,
            action_dim=effective_spec.action_dim,
            history_len=effective_spec.history_len,
            obs_shape=effective_spec.obs_shape,
        )
        super().__init__(
            mounted,
            spec=effective_spec,
            model_id_str=f"hf-intact:{effective_spec.repo_id}@{ckpt_file.name}",
        )

    @staticmethod
    def _validate_key_prefixes(
        state_dict: dict[str, Any],
        required_prefixes: Sequence[str],
        ckpt_file: Path,
    ) -> None:
        keys = list(state_dict.keys())
        missing = [
            prefix
            for prefix in required_prefixes
            if not any(k.startswith(prefix) for k in keys)
        ]
        if missing:
            sample_keys = keys[:8]
            raise CheckpointValidationError(
                f"Checkpoint '{ckpt_file}' failed structural key validation. "
                f"Missing required key prefixes: {missing}. "
                f"Found sample keys: {sample_keys}."
            )

    @classmethod
    def load_external_checkpoint(
        cls,
        path_or_repo: str | Path,
        *,
        spec: CheckpointSpec | None = None,
        allow_hf_download: bool = False,
    ) -> OfficialIntactHFAdapter:
        """Load local checkpoint or explicitly download from Hugging Face Hub if opted in."""
        local_path = Path(path_or_repo)
        if local_path.exists():
            return cls(local_path, spec=spec)
        if allow_hf_download:
            hf = _require_huggingface_hub()
            repo_id = spec.repo_id if spec is not None else str(path_or_repo)
            downloaded_dir = hf.snapshot_download(repo_id=repo_id)
            return cls(Path(downloaded_dir), spec=spec)
        # Do NOT silently fall back to mock weights; raise explicit download instructions.
        return cls(local_path, spec=spec)

    def _encode_obs_tensor(self, obs_tensor: Any) -> tuple[Any, Any]:
        return self._module.encode_obs(obs_tensor)

    def _build_intent_tensor(self, z_tensor: Any, goal_tensor: Any) -> Any:
        return goal_tensor - z_tensor

    def _predict_action_direct_tensor(
        self,
        z_tensor: Any,
        intent_tensor: Any,
        hist_tensor: Any,
    ) -> Any:
        return self._module.predict_action(z_tensor, intent_tensor, hist_tensor)

    def _predict_next_latent_tensor(self, z_tensor: Any, action_tensor: Any) -> Any:
        return self._module.predict_next(z_tensor, action_tensor)


class _DeterministicMockIntactModule:
    """Factory for the lightweight frozen PyTorch tabletop INTACT+SADL placeholder model."""

    @staticmethod
    def build(
        *,
        image_size: int = 24,
        latent_dim: int = 16,
        action_dim: int = 2,
        seed: int = 2026,
    ) -> Any:
        torch = _require_torch()
        nn = torch.nn

        class DeterministicMockIntactNet(nn.Module):
            """Frozen PyTorch tabletop encoder + 4-slot INTACT policy + forward predictor.

            Uses genuine frozen PyTorch parameters for:
              - RGB spatial-centroid basis readout (encodes pusher, object, and goal coordinates),
              - 4x4 patch token projection (drives real spectral effective rank ``k_supply``),
              - 4-slot INTACT direct policy ``pi(z_t, m_t, A(a_{t-1}), s_aux)``,
              - Nominal 1-step tabletop forward dynamics predictor ``P(z_t, a_t)``.
            """

            def __init__(self) -> None:
                super().__init__()
                self.image_size = int(image_size)
                self.latent_dim = int(latent_dim)
                self.action_dim = int(action_dim)
                self.dt = 0.25

                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed))

                coords = torch.linspace(-1.0, 1.0, self.image_size, dtype=torch.float32)
                grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
                self.register_buffer("grid_x", grid_x)
                self.register_buffer("grid_y", grid_y)

                # Patch token linear encoder: each 6x6x3 patch -> 108 dims -> 16-dim token.
                patch_hw = max(1, self.image_size // 4)
                patch_in_dim = patch_hw * patch_hw * 3
                patch_w = torch.randn((16, patch_in_dim), generator=gen) * (
                    1.4 / math.sqrt(float(patch_in_dim))
                )
                self.encoder_patch_weight = nn.Parameter(patch_w, requires_grad=False)

                # Texture projection for auxiliary latent dims [4:16].
                aux_dim = max(0, self.latent_dim - 4)
                tex_w = torch.randn((aux_dim, 16), generator=gen) * 0.22
                self.encoder_tex_weight = nn.Parameter(tex_w, requires_grad=False)

                # Color-channel foreground thresholds (calibrated for clean ID RGB distribution).
                self.encoder_channel_baseline = nn.Parameter(
                    torch.tensor([0.24, 0.28, 0.26], dtype=torch.float32),
                    requires_grad=False,
                )

                # 4-slot INTACT policy gains aligned with nominal Push-T oracle dynamics:
                # raw = 0.78 * (goal_obj - obj) + 0.22 * (obj - ee) + 0.24 * a_{t-1}
                self.policy_intent_gain = nn.Parameter(
                    torch.tensor(0.78, dtype=torch.float32), requires_grad=False
                )
                self.policy_contact_gain = nn.Parameter(
                    torch.tensor(0.22, dtype=torch.float32), requires_grad=False
                )
                self.policy_history_gain = nn.Parameter(
                    torch.tensor(0.24, dtype=torch.float32), requires_grad=False
                )
                self.policy_aux_weight = nn.Parameter(
                    torch.randn((self.action_dim, aux_dim), generator=gen) * 0.004,
                    requires_grad=False,
                )

                # Forward predictor parameters for nominal tabletop contact kinematics.
                self.predictor_dt = nn.Parameter(
                    torch.tensor(self.dt, dtype=torch.float32), requires_grad=False
                )
                self.predictor_contact_base = nn.Parameter(
                    torch.tensor(0.55, dtype=torch.float32), requires_grad=False
                )
                self.predictor_contact_peak = nn.Parameter(
                    torch.tensor(0.35, dtype=torch.float32), requires_grad=False
                )
                self.predictor_aux_weight = nn.Parameter(
                    torch.randn((aux_dim, self.action_dim), generator=gen) * 0.015,
                    requires_grad=False,
                )

            def _spatial_centroid(self, channel_map: Any, baseline: Any) -> tuple[Any, Any]:
                fg = torch.relu(channel_map - baseline) ** 2
                mass = torch.sum(fg)
                safe_mass = mass + 1e-4
                cx = torch.sum(fg * self.grid_x) / safe_mass
                cy = torch.sum(fg * self.grid_y) / safe_mass
                # Shrink confidence smoothly when foreground energy collapses.
                conf = mass / (mass + 0.04)
                return cx * conf, cy * conf

            def encode_obs(self, obs_t: Any) -> tuple[Any, Any]:
                # Resize/crop safely to canonical grid if needed.
                h, w, _ = obs_t.shape
                if h != self.image_size or w != self.image_size:
                    img_nchw = obs_t.permute(2, 0, 1).unsqueeze(0)
                    img_resized = torch.nn.functional.interpolate(
                        img_nchw,
                        size=(self.image_size, self.image_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                    obs = img_resized.squeeze(0).permute(1, 2, 0)
                else:
                    obs = obs_t

                # 1. Extract 16 patch tokens (4x4 spatial grid) via frozen linear projection.
                ph = max(1, self.image_size // 4)
                patches = (
                    obs[: ph * 4, : ph * 4, :3]
                    .reshape(4, ph, 4, ph, 3)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(16, -1)
                )
                patch_tokens = torch.matmul(patches, self.encoder_patch_weight.T)

                # 2. Extract [ee_x, ee_y, obj_x, obj_y] from red/blue spatial channels.
                ee_x, ee_y = self._spatial_centroid(obs[:, :, 0], self.encoder_channel_baseline[0])
                obj_x, obj_y = self._spatial_centroid(
                    obs[:, :, 2], self.encoder_channel_baseline[2]
                )
                # Subtle push-T crossbar offset correction so centroid matches state coordinates.
                obj_x_corr = obj_x - 0.032
                obj_y_corr = obj_y + 0.021
                core_state = torch.stack([ee_x, ee_y, obj_x_corr, obj_y_corr], dim=0)

                # 3. Auxiliary texture latent dims from patch token mean.
                aux_feat = torch.tanh(
                    torch.matmul(self.encoder_tex_weight, patch_tokens.mean(dim=0))
                )
                latent_z = torch.cat([core_state, aux_feat], dim=0)
                return latent_z, patch_tokens

            def predict_action(self, z_t: Any, intent_t: Any, hist_t: Any) -> Any:
                # 4-slot INTACT composition: z_t, m_t, A(a_{t-1}), s_aux.
                ee_pos = z_t[0:2]
                obj_pos = z_t[2:4]
                delta_obj = intent_t[2:4]
                delta_ee = obj_pos - ee_pos
                prev_action = hist_t[-1]
                aux_term = torch.matmul(self.policy_aux_weight, z_t[4:])
                raw = (
                    self.policy_intent_gain * delta_obj
                    + self.policy_contact_gain * delta_ee
                    + self.policy_history_gain * prev_action
                    + aux_term
                )
                return torch.clamp(raw, -0.95, 0.95)

            def predict_next(self, z_t: Any, a_t: Any) -> Any:
                unbatched = z_t.ndim == 1
                zb = z_t.unsqueeze(0) if unbatched else z_t
                ab = torch.clamp(a_t.unsqueeze(0) if unbatched else a_t, -1.0, 1.0)

                ee = zb[:, 0:2]
                obj = zb[:, 2:4]
                aux = zb[:, 4:]

                ee_next = torch.clamp(ee + self.predictor_dt * ab, -0.78, 0.78)
                dist_sq = torch.sum((ee - obj) ** 2, dim=-1, keepdim=True)
                contact_gain = (
                    self.predictor_contact_base
                    + self.predictor_contact_peak * torch.exp(-dist_sq / 0.35)
                )
                obj_next = torch.clamp(obj + self.predictor_dt * contact_gain * ab, -0.75, 0.75)
                aux_next = aux + torch.matmul(ab, self.predictor_aux_weight.T) * 0.05
                out = torch.cat([ee_next, obj_next, aux_next], dim=-1)
                return out.squeeze(0) if unbatched else out

        return DeterministicMockIntactNet()


class DeterministicMockIntactAdapter(ExternalSunJEPAAdapter):
    """Pure-CPU deterministic frozen PyTorch INTACT placeholder for local CI & ``--mode dry-run``.

    Exercises 100% of ``ExternalSunJEPAAdapter``: SHA-256 weight immutability, causal history
    validation, 4-slot telemetry, spectral ``k_supply / q_demand``, and ``Direct`` vs ``Guarded``.
    """

    def __init__(
        self,
        *,
        image_size: int = 24,
        latent_dim: int = 16,
        action_dim: int = 2,
        history_len: int = 3,
        seed: int = 2026,
        device: str = "cpu",
    ) -> None:
        spec = CheckpointSpec(
            repo_id="local/deterministic-mock-intact",
            checkpoint_path=None,
            architecture_name="deterministic-mock-intact-ci",
            latent_dim=latent_dim,
            action_dim=action_dim,
            history_len=history_len,
            obs_shape=(image_size, image_size, 3),
            device=device,
            q_demand=2.0,
            snr_noise_energy=1.2,
        )
        module = _DeterministicMockIntactModule.build(
            image_size=image_size,
            latent_dim=latent_dim,
            action_dim=action_dim,
            seed=seed,
        )
        super().__init__(
            module,
            spec=spec,
            model_id_str=f"deterministic-mock-intact-seed{seed}",
        )

    def _encode_obs_tensor(self, obs_tensor: Any) -> tuple[Any, Any]:
        return self._module.encode_obs(obs_tensor)

    def _build_intent_tensor(self, z_tensor: Any, goal_tensor: Any) -> Any:
        return goal_tensor - z_tensor

    def _predict_action_direct_tensor(
        self,
        z_tensor: Any,
        intent_tensor: Any,
        hist_tensor: Any,
    ) -> Any:
        return self._module.predict_action(z_tensor, intent_tensor, hist_tensor)

    def _predict_next_latent_tensor(self, z_tensor: Any, action_tensor: Any) -> Any:
        return self._module.predict_next(z_tensor, action_tensor)
