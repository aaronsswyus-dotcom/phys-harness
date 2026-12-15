# Contributing to `phys-harness`

Thank you for your interest in contributing to `phys-harness`!

## 1. Clean-Room & Licensing Policy (Apache 2.0)

`phys-harness` is strictly a **100% clean-room Apache License 2.0** codebase.

- **No non-commercial / incompatible code**: Never copy, adapt, or translate source code from CC BY-NC, GPL, AGPL, or proprietary repositories. Every contribution must be independently authored or derived solely from Apache 2.0 / MIT / BSD compatible code.
- **No secrets or datasets in Git**: Never commit `.env`, API keys, raw dataset binaries (`data/`), model weights (`*.pt`, `*.pth`), or local `.run_workspace_*` directories.

## 2. Local Development & Verification Workflow

All contributions must pass linting and zero-API unit tests on Python 3.11+ (Windows CPU / Linux / macOS):

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -e ".[dev,track1]"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\ruff.exe check phys_harness tracks tests scripts
.\.venv\Scripts\pytest.exe -v
```

## 3. Adding a New Track or Frozen Model Adapter

- **New Frozen Model Adapter**: Subclass `phys_harness.protocol.FrozenModelAdapter` (or `tracks.track2_world_model_ood.backbones.CloudBackboneAdapter` for pretrained vision/video backbones). Implement `model_id`, `predict()`, and bit-exact SHA-256 `weight_fingerprint()`, and add zero-API unit tests verifying `verify_frozen()`.
- **New Benchmark Track**: Place the track under `tracks/<track_name>/`, subclass `phys_harness.verifier.TwoStageHardGateVerifier`, enforce strict zero-leakage splits with `FlywheelController`, and provide a `--mode dry-run` zero-API smoke path.

## 4. Submitting New LLM Benchmark Results (Including Track 1 `OOD-Type 2` Challenge)

We welcome community leaderboard submissions testing frontier reasoning models (e.g., DeepSeek-R1, Claude, o3, Gemini) on Track 1 (`nuScenes v1.0-mini`, including the `OOD-Type 2` `FRD` $180^\circ$ $SO(3)$ gauge ambiguity challenge) and Track 2 (`live-all`).

To submit a verified run:
1. Run the unmodified benchmark script with the exact CLI command logged in your PR.
2. Archive the machine-readable JSON output under `reports/community/<track>_<model>_<date>.json` (must include `model`, `tokens_total`, `total_elapsed_seconds`, `history`, `git_tags`, `final_harness_source`, and `data_audit` or `backbone.weight_sha256_*`).
3. Verify zero API keys (`sk-...`), zero local absolute paths, and strict Hold-out zero-leakage before opening a PR.
