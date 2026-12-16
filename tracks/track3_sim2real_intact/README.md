# Track 3 (Lane B): Official `DavidSunok/SADL` & Future SUN-JEPA Sim-to-Real Stress Test

Isolated Sim-to-Real stress-test harness for mounting external frozen `INTACT + SADL` checkpoints (`DavidSunok/SADL`, `zju3dv/INTACT-JEPA`) and future 18M `SUN-JEPA` releases on top of the `v0.3.0-kernel` (`IntentPolicyAdapter`, `BlindDualRSIRouter`, `LatencyGate`, `FuzzSafetyGate`, `TwoStageHardGateVerifier`).

## 1. Local CPU Quickstart (`< 15 s`, Zero Network / Zero API)

```powershell
# Run full deterministic Sim-to-Real dry-run benchmark on CPU
.\.venv\Scripts\python.exe -m tracks.track3_sim2real_intact.run_benchmark --backend mock --mode dry-run

# Run fast zero-API unit tests (< 15 s)
.\.venv\Scripts\pytest.exe tests/test_track3_sim2real_intact.py -v --durations=0
```

Reports and emitted `EscalationTicket` artifacts are saved to `.run_workspace_track3/sim2real_benchmark_report.json` and `.run_workspace_track3/escalation_tickets.json`.

---

## 2. 5-Minute Cloud GPU Guide: Mounting Official `DavidSunok/SADL` Weights

> **Zero Silent Downgrade Policy**: `--backend hf-intact` strictly refuses to fall back to mock weights. Missing checkpoint files, missing optional packages (`safetensors`, `huggingface_hub`), missing structural keys, or SHA-256 mismatches always fail fast with explicit guidance.

```bash
# 1. Install PyTorch (CUDA) + optional checkpoint loaders in your GPU environment
pip install torch safetensors huggingface_hub

# 2. Download official DavidSunok/SADL weights (or export from zju3dv/INTACT-JEPA)
huggingface-cli download DavidSunok/SADL --local-dir ./checkpoints/sadl

# 3. Run the Sim-to-Real stress test on GPU and export the standardized JSON report
python -m tracks.track3_sim2real_intact.run_benchmark \
  --backend hf-intact \
  --checkpoint ./checkpoints/sadl \
  --repo-id DavidSunok/SADL \
  --device cuda \
  --mode full \
  --output-dir .run_workspace_track3_gpu
```

Optional integrity lock: pass `--expected-sha256 <64-hex-digest>` to enforce bit-exact checkpoint provenance before inference starts.

---

## 3. Drop-in Template for Future 18M `SUN-JEPA` Releases (~40 Lines)

Subclass `ExternalSunJEPAAdapter` to inherit automatic `eval()` + `requires_grad == False` freezing, bit-exact SHA-256 `weight_fingerprint()`, CUDA/CPU device dispatch, `validate_causal_history()`, spectral `k_supply / q_demand` telemetry, `Direct` vs. `Guarded` rollouts, and full `BlindDualRSIRouter` + production hard-gate compatibility:

```python
from pathlib import Path
from typing import Any
import torch

from tracks.track3_sim2real_intact.adapters import CheckpointSpec, ExternalSunJEPAAdapter


class SunJEPA18MAdapter(ExternalSunJEPAAdapter):
    @classmethod
    def load_external_checkpoint(
        cls,
        path_or_repo: str | Path,
        *,
        spec: CheckpointSpec | None = None,
        allow_hf_download: bool = False,
    ) -> "SunJEPA18MAdapter":
        del allow_hf_download
        # 1. Instantiate your 18M SUN-JEPA torch.nn.Module and load official state_dict.
        model = build_sun_jepa_18m_model()  # replace with official model constructor
        ckpt = torch.load(Path(path_or_repo), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        eff_spec = spec or CheckpointSpec(
            repo_id="sun-jepa/sun-jepa-18m",
            checkpoint_path=Path(path_or_repo),
            architecture_name="sun-jepa-18m",
            device="cuda",
        )
        return cls(model, spec=eff_spec)

    def _encode_obs_tensor(self, obs_tensor: Any) -> tuple[Any, Any]:
        # Return (latent_z [D], patch_tokens [N_patches, D_patch])
        patch_tokens = self._module.encoder.forward_patches(obs_tensor)
        latent_z = patch_tokens.mean(dim=0)
        return latent_z, patch_tokens

    def _build_intent_tensor(self, z_tensor: Any, goal_tensor: Any) -> Any:
        return self._module.intent_head(z_tensor, goal_tensor)

    def _predict_action_direct_tensor(self, z_tensor: Any, intent_tensor: Any, hist_tensor: Any) -> Any:
        return self._module.policy_head(z_tensor, intent_tensor, hist_tensor)

    def _predict_next_latent_tensor(self, z_tensor: Any, action_tensor: Any) -> Any:
        return self._module.predictor(z_tensor, action_tensor)
```

---

## 4. Perturbation Suite & Dual-RSI Routing Contract

| Perturbation | Hardware / Physical Mismatch | Expected Outer Harness Outcome | Expected `BlindDualRSIRouter` Routing |
| :--- | :--- | :--- | :--- |
| `cam_photometric_shift` | Color-temperature shift, exposure drop, gamma compression | Zero-retraining recovery via `adapt_observation` | Healthy after harness; **0** `EscalationTicket` |
| `cam_extrinsic_crop_jitter` | Camera mount translation / zoom / rotation drift | Zero-retraining inverse warp via `adapt_observation` | Healthy after harness; **0** `EscalationTicket` |
| `actuator_history_mismatch` | `A(a_{t-1})` bias, gain, polarity flip & 1-step delay | Zero-retraining recovery via `adapt_action_history` + `adapt_output_action` | Healthy after harness; **0** `EscalationTicket` |
| `physical_friction_mass_shift` | Clean camera & actuator; mutated friction/mass/slip | Outer harness stays pass-through | Healthy `k/q >= 1.0`, switches to `Guarded`, issues `EscalationTicket` |
