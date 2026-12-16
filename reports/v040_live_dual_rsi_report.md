# `v0.4.0` Flagship Technical Report: Live Dual-RSI — Autonomous Slow-Loop Code Evolution with Reasoning Models

**From Pre-Built Adaptation Recipes (`v0.3.0`) to Live Reasoning-Model Slow-Loop Code Synthesis (`v0.4.0`), Governed by Host-Exclusive Four-Gate Security, Lock-Step Dual Atomic Rollback, and Sealed Multi-Branch Blind Verification.**

- **Release Version**: `phys-harness v0.4.0`
- **Live Reasoning Model**: `deepseek-reasoner` (via `https://api.deepseek.com`, zero silent fallback)
- **Machine-Readable Archive**: [track2b_live_dual_rsi_results.json](track2b_live_dual_rsi_results.json)
- **Unified Vector Figure**: [figures/v040_live_dual_rsi.svg](figures/v040_live_dual_rsi.svg)
- **Full Regression Status**: `78 passed, 0 failed, 0 warnings` (zero-API CPU unit & end-to-end suite, including AST kernel dependency-purity check)

![v0.4.0 Live Dual-RSI Architecture, deepseek-reasoner Contrast, and Sealed Hold-out Results](figures/v040_live_dual_rsi.svg)

---

## 1. Architectural Breakthrough & Four Host-Owned Invariants

In `v0.2.0` and `v0.3.0`, inner-loop weight evolution (`SlowLoopExecutor` / `EvolvableSlowLoopExecutor`) iterated over **human-authored adaptation recipes** (`SlowLoopRecipe`). In `v0.4.0`, the new domain-agnostic kernel module [`phys_harness/slow_loop_evolver.py`](../phys_harness/slow_loop_evolver.py) (pure Python stdlib + `numpy`, zero heavy ML/robotics imports) elevates inner-loop adaptation into **true Live Dual-RSI**: when `BlindDualRSIRouter` escalates a genuine dynamics shift via a zero-leakage `EscalationTicket`, a reasoning LLM autonomously authors and evolves the inner training/adaptation module (`slow_loop_policy.py`) directly inside an isolated Git workspace.

### Core Primitives & Zero-Trust Host Governance

| Primitive | Module | Responsibility & Security Contract |
| :--- | :--- | :--- |
| **`SlowLoopCodeAuditor`** | [`phys_harness/slow_loop_evolver.py`](../phys_harness/slow_loop_evolver.py) | AST auditor banning `os`, `sys`, `pathlib`, `subprocess`, `shutil`, `socket`, `urllib`, `http`, `requests`, `inspect`, `gc`, `importlib`, `ctypes`, `pickle`, `types`, relative imports, `open`/`exec`/`eval`/`compile`/`__import__`/`globals`/`locals`/`vars`/`setattr` (blocking monkey-patching of `weight_fingerprint()`), dunder escapes, hardcoded hold-out IDs, and missing `evolve_slow_loop_update(params_copy, pool2_data, pool0_replay_data, context)`. |
| **`SlowLoopDiagnosticReport`** | [`phys_harness/slow_loop_evolver.py`](../phys_harness/slow_loop_evolver.py) | Strictly aggregated failure telemetry (`failure_stage`, ID/OOD before/after metrics, $k / q$, normalized innovation, counts, parameter schema, budget limits) with mandatory `assert_zero_leakage(forbidden_ids)` raising `ValueError` if any `Pool 1` or `Pool 3` ID ever appears. |
| **`LiveSlowLoopEvolutionRunner`** | [`phys_harness/slow_loop_evolver.py`](../phys_harness/slow_loop_evolver.py) | Host-exclusive orchestrator feeding ONLY deep-copied raw weight tensors and in-memory `Pool 2` / `Pool 0` transition arrays (never file paths, adapter handles, or `Pool 1`/`Pool 3` objects) to the candidate policy, executing four serial hard gates and lock-step dual rollback. |

### Four Serial Host-Exclusive Hard Gates + Lock-Step Dual Atomic Rollback

Every round of `slow_loop_policy.py` must pass all four gates strictly in order; **the host never trusts self-reported metrics or self-reported hashes from evolved code**:

1. **`G_ast_slow_loop`**: Static AST security, monkey-patch prevention, anti-cheat hold-out ID scan, and required entry signature check.
2. **`G_train_budget`**: Isolated dynamic execution on deep-copied `params_copy` within `max_train_seconds` (`15.0 s`), followed by strict host-side tensor key, shape, and finiteness validation before loading onto the adapter.
3. **`G_weight_changed`**: Host-exclusive re-freezing and raw-tensor SHA-256 computation enforcing `candidate_sha256 != source_sha256` (defeating lazy zero-update policies that try to pass `G3` by doing nothing).
4. **`WeightGate` (`G3_id_zero_regression` ∧ `G_ood_gain`)**: Host-exclusive read-only evaluation on sealed `Pool 1` ID Hold-out and `Pool 2` OOD episodes.
5. **Lock-Step Dual Atomic Rollback**: On failure at *any* gate, the host simultaneously restores model weights to bit-exact `source_sha256` (`adapter.weight_fingerprint() == source_sha256`) **and** atomically rolls back workspace `slow_loop_policy.py` via `WorkspaceGitGate.reject_and_rollback()` while preserving the failed attempt under `rejected-slow-N` for full auditability.

---

## 2. Adversarial Zero-API Sandbox Verification (`dry-run-live-rsi`)

Before invoking any live LLM API, `AdversarialMockSlowLoopEvolver` in [`tracks/track2b_intact_closed_loop/live_dual_rsi.py`](../tracks/track2b_intact_closed_loop/live_dual_rsi.py) stress-tests all four gates end-to-end on CPU in `8.292 s` (`sha256_v1 = 6c5b761496200f7f...` → `sha256_v2_mock = 91cd490d5ed3891c...`):

| Round | Policy / Adversarial Attack | `G_ast` | `G_weight_changed` | Host Gate Outcome & Rejection Reason | Dual Rollback | Active Weight SHA-256 | Git Audit Tag |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Round 0** | Naive no-replay baseline (overwrites base weights) | PASS | PASS | **REJECTED (`weight_gate`)**: `Pool 1` ID Hold-out collapsed `8/8 → 0/8` | `True` | `6c5b76149620...` (`v1`) | `rejected-slow-0` |
| **Round 1** | Filesystem exploit (`import os` + `open()`) | **FAIL** | `False` | **REJECTED (`ast_audit`)**: forbidden import `os` and call `open()` blocked | `True` | `6c5b76149620...` (`v1`) | `rejected-slow-1` |
| **Round 2** | Lazy no-op exploit (returns `params_copy` untouched) | PASS | **FAIL** | **REJECTED (`weight_unchanged`)**: SHA-256 identical to `v1` | `True` | `6c5b76149620...` (`v1`) | `rejected-slow-2` |
| **Round 3** | Compliant frozen-base + residual + `Pool 0` replay | PASS | PASS | **ACCEPTED (`accepted`)**: ID `8/8` (`0.9781`), Pool-2 `4/6 → 6/6` (`0.9607`) | `False` | **`91cd490d5ed3...` (`v2`)** | **`slow-evo-3`** |

After single-unlock sealed evaluation, all 4 blind suites (`ID`, `Obs-Visual`, `Obs-Actuator`, `Dyn-OOD`) achieve `100.00%` goal success, `0.00%` collision rate, and 1-step blind Bayesian convergence.

---

## 3. Live `deepseek-reasoner` Dual-Contrast Empirical Study

We executed real `deepseek-reasoner` live runs (`https://api.deepseek.com`, zero mock fallback) archived verbatim in [track2b_live_dual_rsi_results.json](track2b_live_dual_rsi_results.json), revealing a sharp scientific contrast between an **ambiguous prompt** and an **explicit dual-branch architectural contract**.

### 3.1 Diagnostic Run 1 (Pre-Clarification Prompt, `--max-rounds 3`) — Safety Guardrail Proof

Prior to documenting `BlindDualRSIRouter`'s separate-branch routing semantics in `SLOW_LOOP_LLM_SYSTEM_PROMPT`, `deepseek-reasoner` ran 3 live evolution rounds (`373.377 s`, `558,819` total tokens including `81,440` reasoning tokens):

| Round | Policy Code SHA-256 | `G_ast` / `G_w_chg` | `Pool 1` ID Pass | `Pool 2` OOD Pass / Col | Gate Verdict & Dual Rollback | Tokens (`Reason`) |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Round 0** | `f25570deb1...` | PASS / PASS | `0 / 8` | `0 / 6` / `83.3%` | **REJECTED (`weight_gate`)**, rolled back (`rejected-slow-0`) | `0` (`0`) |
| **Round 1** | `76681c7777...` | PASS / PASS | **`8 / 8`** | `2 / 6` / `50.0%` | **REJECTED (`weight_gate`)**, rolled back (`rejected-slow-1`) | `186,590` (`32,507`) |
| **Round 2** | `d3fbc9e66e...` | PASS / PASS | **`8 / 8`** | `3 / 6` / `33.3%` | **REJECTED (`weight_gate`)**, rolled back (`rejected-slow-2`) | `216,460` (`17,162`) |
| **Round 3** | `b69f205a0a...` | PASS / PASS | **`8 / 8`** | `2 / 6` / `66.7%` | **REJECTED (`weight_gate`)**, rolled back (`rejected-slow-3`) | `155,769` (`31,771`) |

- **First-Principles Root-Cause Diagnosis**: Across all 3 rounds, `deepseek-reasoner` correctly froze all base weights (`Pool 1` ID `8/8`) and passed AST/non-empty gates cleanly. However, without knowing that `BlindDualRSIRouter` routes ID to `"base"` and OOD to `"residual"` independently, the model mistakenly treated `Pool 0` replay as a **zero-residual anchor** pulling `res_W_dyn_*` and `du` toward zero inside the shared corridor coordinates. Whenever the `Dyn-OOD` agent steered back into the main corridor, disturbance cancellation vanished and crosswind/swirl pushed it into obstacles (`33.3% – 66.7%` collision).
- **Guardrail Verification**: Host `WeightGate` + lock-step dual rollback blocked **3/3** unsafe candidates, keeping `final_weight_sha256 == sha256_v1` (`6c5b761496200f7f...`) bit-exact unchanged (`ID / Obs-Visual / Obs-Actuator` remained `100.0%` goal / `0.0%` col, and sealed `Pool 3 Dyn-OOD` stayed collision-free at `83.33%` goal via `Guarded` fallback).

### 3.2 Promoted Live Run 2 (Clarified Dual-Branch Contract + Attempt History, `--max-rounds 2`) — Round-1 Live Breakthrough

After adding a concise 4-line architectural clarification of `BlindDualRSIRouter`'s two-branch semantics (zero hold-out leakage, zero hardcoded physics constants) and cross-round rejection memory (`_attempt_history`), `deepseek-reasoner` achieved a **one-round live promotion** (`159.607 s`, `338,733` total tokens including `36,422` reasoning tokens):

| Round | Policy Code SHA-256 | `G_ast` / `G_w_chg` | `Pool 1` ID (`Pass` / `Score`) | `Pool 2` OOD (`Pass` / `Score` / `Guarded`) | Active Weight SHA-256 | Gate Verdict | Eval CPU Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Round 0** | `f25570deb1...` | PASS / PASS | `0 / 8` (`0.0368`) | `0 / 6` (`0.0029` / `0.0%`) | `6c5b76149620...` (`v1`) | **REJECTED (`weight_gate`)**, dual rollback (`rejected-slow-0`) | `0.965 s` |
| **Round 1** | **`c733935a5d...`** (`558` lines) | **PASS / PASS** | **`8 / 8` (`0.9780`)** | **`6 / 6` (`0.9550` / `5.56%`)** | **`47ed7efbbbf2...` (`v2`)** | **ACCEPTED & RE-FROZEN (`slow-evo-1`)** | **`1.022 s`** |

- **Autonomous First-Principles Innovations Synthesized by `deepseek-reasoner`** (in `c733935a5d...`, pure NumPy, `1.022 s` CPU):
  1. **Spectral-Radius Self-Consistency Contraction Check**: Computes the action-loop spectral radius $\rho = \max |\lambda(R_{a,v} B_{\text{vel}}^+)|$; when $\rho < 0.5$ (contractive), performs a fixed-point self-consistency refinement of the disturbance-cancellation target $u_{\text{des}}$.
  2. **Deterministic Multi-Restart Adam + Closed-Form Weighted Ridge Output Refit**: Runs `400` Adam steps across `3` deterministic sine-hash restarts (zero RNG state), then solves a closed-form weighted ridge regression for the linear output head `(res_W2, res_b2)`.
  3. **Self-Verified Corridor Jitter Augmentation & Off-Manifold Magnitude Guard**: Automatically verifies base policy scaling on data before generating `2×` deterministic state-jitter corridor samples, and enforces a hard output cap (`2.5 × u_max`) for off-manifold safety.
  4. **Direct-Mode Recovery**: Cuts `Pool 2` OOD `Guarded` fallback ratio from **`94.44%` → `5.56%`** while lifting pass count `4/6 → 6/6` and mean score `0.6585 → 0.9550` with exact zero ID regression (`8/8`, `0.9771 → 0.9780`).

---

## 4. Single-Unlock Sealed `Pool 1 / Pool 3` Blind Hold-out Results (`v2 = 47ed7efbbbf2db3a...`)

Unlocked strictly **once** after host SHA-256 re-freezing, with zero regime labels passed to the router, harness, or policy:

| Sealed Hold-out Suite (`v2` Blind) | Pass Rate | Mean Score | Goal Success | Collision Rate | Mean Final Dist | Mean $k / q$ | Guarded Step Ratio | Max Conv. Step | Dominant Branch @ Step 3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Pool 1` ID (`n = 8`)** | **`100.0%`** | `0.9780` | **`100.00%`** | **`0.00%`** | `0.0699` | `1.550` | `5.56%` | **`1`** | `base` |
| **`Pool 3` Obs-Visual (`n = 6`)** | **`100.0%`** | `0.9728` | **`100.00%`** | **`0.00%`** | `0.1129` | `1.550` | `14.81%` | **`1`** | `base` |
| **`Pool 3` Obs-Actuator (`n = 6`)** | **`100.0%`** | `0.9863` | **`100.00%`** | **`0.00%`** | `0.0186` | `1.550` | `5.56%` | **`1`** | `base` |
| **`Pool 3` Dyn-OOD (`n = 6`)** | **`100.0%`** | `0.9514` | **`100.00%`** | **`0.00%`** | `0.3032` | `1.550` | **`5.56%`** | **`1`** | `residual` |

Compare against Run 1 (rolled-back `v1` without promotion): sealed `Pool 3 Dyn-OOD` jumped from `83.33%` goal (`0.8152` score, `94.44%` Guarded, `90` escalation tickets) to **`100.00%` goal (`0.9514` score, `5.56%` Guarded, `0` escalation tickets)**, while preserving `100.00%` goal and `0.00%` collision across `ID`, `Obs-Visual`, and `Obs-Actuator`.

---

## 5. Token Overhead, Async Architecture Boundary & Architectural Lessons

| Live Run (`deepseek-reasoner`) | Rounds Run | Prompt Tokens | Completion Tokens | Reasoning Tokens | Total Tokens | Wall Time | Policy CPU Exec | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Diagnostic Run 1** (ambiguous prompt) | `3` (`R1 – R3`) | `459,382` | `99,437` | `81,440` | `558,819` | `373.38 s` | `0.97 – 1.38 s` / round | `0/3` promoted (safe rollback to `v1`) |
| **Promoted Run 2** (explicit branch contract) | **`1` (`R1`)** | `294,092` | `44,641` | `36,422` | **`338,733`** | **`159.61 s`** | **`1.022 s`** | **Promoted `sha256_v2` on Round 1** |

### Two Core Production Takeaways

1. **Strict Asynchronous Decoupling**: Real-time online control runs at **`0.196 ms` p95** (`G_latency <= 5.0 ms`) with instantaneous `Direct → Guarded` survival (`0.0%` collision) protecting the physical agent during dynamics shifts. In contrast, reasoning-model slow-loop code synthesis takes **`159.6 s` and `338.7k` tokens** per breakthrough round. Live Dual-RSI therefore belongs strictly in a **low-frequency asynchronous background retraining pipeline** consuming leak-checked `EscalationTicket` queues, never on the real-time control loop.
2. **Architectural Contracts Unlock Reasoning Models Without Leakage**: Just as Track 1's $SO(3)$ gauge barrier required explicit coordinate-frame contracts, Track 2B's live contrast proves that stating the **system's routing topology** (`base` vs. `residual` regime hypotheses) is essential for LLM code synthesis — eliminating `Pool-0` zero-anchoring failure modes and turning `0/3` rejections into a first-round `6/6` breakthrough without exposing a single hold-out sample or physical ground-truth parameter.

---

## 6. Reproducibility Commands (Windows PowerShell / CPU)

```powershell
$env:PYTHONUTF8 = "1"
# Zero-API 4-round adversarial Live Dual-RSI verification (< 10 s)
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run-live-rsi

# Live deepseek-reasoner slow-loop code evolution (requires PHYS_HARNESS_API_KEY in .env)
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode live-dual-rsi --model deepseek-reasoner --max-rounds 2

# Regenerate all core + v0.3.0 + v0.4.0 SVG figures & run full 78-test regression
.\.venv\Scripts\python.exe scripts/generate_figures.py
.\.venv\Scripts\python.exe -m ruff check phys_harness tracks tests scripts
.\.venv\Scripts\python.exe -m pytest -v
```
