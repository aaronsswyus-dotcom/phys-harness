# phys-harness

**[English](README.md) | [中文](README_CN.md)**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v0.4.0-7C3AED.svg)](reports/v040_live_dual_rsi_report.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Zero-API Tests](https://img.shields.io/badge/Zero--API_Tests-78_passed-16A34A.svg)](tests/)
[![Clean-Room](https://img.shields.io/badge/Implementation-100%25_Clean--Room-0D9488.svg)](CONTRIBUTING.md)
[![CPU & Zero-Docker](https://img.shields.io/badge/Runtime-Windows_CPU_%7C_Zero_Docker-64748B.svg)](pyproject.toml)

**A clean-room deterministic runtime exoskeleton and self-evolving physical-constraint guardrail benchmark for Physical AI and frozen world models.**

`phys-harness` separates **fast, deterministic outer-loop harness evolution** (sensor sanitization, unit/frame normalization, and industrial geometric solver orchestration) from **slow, weight-frozen inner-loop world models**—enforcing strict AST security, anti-cheat auditing, two-stage physical hard gates, zero-regression atomic Git rollbacks, and an orthogonal **Fast–Slow Escalation Protocol**.

---

## Fast–Slow Dual-Loop Architecture

```mermaid
flowchart TD
    subgraph OuterLoop["Fast Outer Loop: Deterministic Harness RSI (No Weight Updates)"]
        Evolver["OpenAICompatEvolver + WorkspaceToolBox\n(Pure Python, No bash, Strict Path Containment)"]
        Audit["HarnessAuditor\nAST Allowlist + Anti-Cheat ID Scan + Synthetic Contract"]
        Verifier["TwoStageHardGateVerifier\nAll Hard Gates Pass: [0.90, 1.00] | Any Failure: <= 0.20"]
        GitGate["WorkspaceGitGate\nID Zero-Regression Gate + History-Preserving Atomic Rollback\n(evo-N / rejected-evo-N)"]

        Evolver -->|"Candidate harness.py patch"| Audit
        Audit -->|"Static & contract pass"| Verifier
        Verifier -->|"EvalReport (ID / Train / OOD)"| GitGate
        GitGate -->|"Accept (evo-N) or Reject + Rollback"| Evolver
    end

    subgraph InnerModel["Slow Inner Loop: Bit-Exact Frozen World Model"]
        Adapter["FrozenModelAdapter\nmodel_id / predict() / SHA-256 weight_fingerprint()"]
        LocalCPU["Local CPU Backbone\nDualSubspaceJEPASADLAdapter"]
        CloudGPU["Cloud GPU Backbone Interface\nCloudBackboneAdapter (ViT / V-JEPA 2)"]
        Adapter --- LocalCPU
        Adapter --- CloudGPU
    end

    Verifier <-->|"Read-only inference + SHA-256 check"| Adapter

    subgraph Escalation["Flywheel & Orthogonal Escalation Protocol"]
        Flywheel["FlywheelController\nZero Hold-out Leakage Guard + Saturation Detector"]
        Gate{"Outer Saturated AND\nSafety = 1.0 AND\neRank Healthy (No Collapse) AND\nCore Dynamics Error > Tol?"}
        Ticket["Issue EscalationTicket (JSON)\nLeak-Checked Pool-2 OOD Queue\n-> Slow Inner-Loop Retraining"]
        KeepOuter["Keep in Outer Loop\n(Return None; No Blind Retrain)"]

        GitGate -->|"Cycle telemetry"| Flywheel
        Flywheel --> Gate
        Gate -->|"Yes (Physics Shift)"| Ticket
        Gate -->|"No (Sensor / Collapse OOD)"| KeepOuter
        KeepOuter --> Evolver
    end
```

---

## Release Evolution (`v0.1.0 → v0.4.0`)

| Release | Core Milestone | Key Verified Result | Primary Report |
| :--- | :--- | :--- | :--- |
| **`v0.1.0`** | Clean-room Outer Harness RSI + Fast–Slow Escalation Protocol | Track 1 `4/6` (`0.214 px` / `4.56 mm`); Track 2 `Obs-B` $e\mathrm{Rank}$ `0.18 → 0.98`, `Dyn-OOD` `EscalationTicket` | [Track 1](reports/track1_report.md) · [Track 2](reports/track2_report.md) |
| **`v0.1.1`** | Cross-Model Reasoning Leaderboard (`deepseek-reasoner`) | Track 1 `FRD` 180° $SO(3)$ barrier penetrated (`6/6`, `0.03°` / `3.84 mm`); Track 2 `Obs-A` `1.0000` | [Leaderboard](reports/leaderboard.md) |
| **`v0.2.0`** | Gated Slow-Loop Executor & SHA-256 Re-Freeze | `naive_no_replay` rejected/rolled back (`v1`); `controlled_slow_loop` promoted (`v2`, `-78.7%` MSE, `0.0000` ID reg) | [Closed Loop](reports/track2_closed_loop_report.md) |
| **`v0.3.0`** | Domain-Agnostic SUN-JEPA Kernel & 3-Lane Blind Dual-RSI | Pure stdlib + `numpy` kernel; Track 2B `100%` blind goal, Track 3 `97.6%` interface recovery, Track 4 real `nuScenes` `98.5%` wet safety | [v0.3.0 Report](reports/v030_sun_jepa_report.md) |
| **`v0.4.0`** | **Live Dual-RSI: Reasoning-Model Slow-Loop Code Evolution** | `deepseek-reasoner` autonomously synthesizes `slow_loop_policy.py` → Round-1 `sha256_v2` promotion (`4/4` sealed blind `100%` goal / `0%` col) | [v0.4.0 Report](reports/v040_live_dual_rsi_report.md) |

---

## v0.4.0: Live Dual-RSI — Autonomous Slow-Loop Code Evolution with Reasoning Models

`v0.4.0` upgrades inner-loop weight evolution from human-authored recipes to **autonomous reasoning-model code synthesis** via [`phys_harness/slow_loop_evolver.py`](phys_harness/slow_loop_evolver.py) (`SlowLoopCodeAuditor`, `SlowLoopDiagnosticReport`, `LiveSlowLoopEvolutionRunner`, pure Python stdlib + `numpy`). Every candidate `slow_loop_policy.py` faces four host-exclusive serial hard gates (`G_ast_slow_loop` → `G_train_budget` → `G_weight_changed` → `WeightGate`) with **lock-step dual atomic rollback** of both model weights and workspace Git code. Full technical report: [reports/v040_live_dual_rsi_report.md](reports/v040_live_dual_rsi_report.md) (verbatim archive: [reports/track2b_live_dual_rsi_results.json](reports/track2b_live_dual_rsi_results.json)).

| Live `deepseek-reasoner` Run (`Track 2B`) | Rounds | Active SHA-256 | `Pool 1` ID (`n = 8`) | `Pool 2` OOD (`n = 6`) | Sealed `Pool 3 Dyn-OOD` (`Goal` / `Col` / `Guarded`) | Tokens (`Reason`) & Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round-0 Baseline** (naive no-replay) | `R0` | `6c5b7614...` (`v1` RB) | `0/8` *(forgetting)* | `0/6` (`83.3%` col) | *(blocked & dual rolled back)* | `0` (`0`) · `0.96 s` CPU |
| **Diagnostic Run 1** (ambiguous branch prompt) | `R1 – R3` | `6c5b7614...` (`v1` RB) | **`8/8`** (`100%`) | `2/6 – 3/6` (`33 – 67%` col) | `83.33%` / `0.00%` / `94.44%` (`90` tickets) | `558,819` (`81,440`) · `373.4 s` |
| **Promoted Run 2** (explicit branch contract) | **`R1`** | **`47ed7efb...` (`v2`)** | **`8/8`** (`0.9780`) | **`6/6`** (`0.9550`, `5.56%` Guarded) | **`100.00%` / `0.00%` / `5.56%` (`0` tickets)** | **`338,733`** (`36,422`) · `159.6 s` |

- **Autonomous First-Principles Policy Synthesis**: On Round 1, `deepseek-reasoner` wrote a 558-line pure-NumPy adaptation algorithm (`c733935a5d...`, `1.022 s` CPU execution) combining action-loop spectral-radius ($\rho < 0.5$) self-consistency refinement, 3-restart deterministic Adam + closed-form weighted ridge output refit, and corridor jitter augmentation—achieving **`100.00%` goal / `0.00%` collision / 1-step blind Bayesian convergence** across all 4 single-unlock sealed suites (`ID`, `Obs-Visual`, `Obs-Actuator`, `Dyn-OOD`).
- **Asynchronous Control-vs-Evolution Boundary**: Fast online control runs at **`0.196 ms` p95** (`G_latency <= 5.0 ms`) with instant `Direct → Guarded` survival (`0.0%` collision), whereas live reasoning-model slow-loop synthesis requires `159.6 s` and `338.7k` tokens—strictly confirming that Live Dual-RSI must run as a **low-frequency asynchronous background pipeline** fed by leak-checked `EscalationTicket` queues.

![v0.4.0 Live Dual-RSI Architecture, deepseek-reasoner Contrast, and Sealed Hold-out Results](reports/figures/v040_live_dual_rsi.svg)

---

## Dual-Track Live Benchmark Results

All metrics below are programmatically audited from real `deepseek-chat` live runs archived in [reports/track1_live_results.json](reports/track1_live_results.json) and [reports/track2_live_results.json](reports/track2_live_results.json) on strictly sealed Hold-out splits (never exposed to the LLM).

### Track 1: Official `nuScenes v1.0-mini` Multi-Sensor Calibration (`LIDAR_TOP → 6 Cameras`)

- **Real Data**: Official `nuScenes v1.0-mini` (`10` scenes, `404` real `.pcd.bin` Velodyne point clouds, `120/120` real frustum extractions, `17% – 25%` injected `40 – 150 px` outliers + Gaussian noise; strict 3-way `scene_token` zero-leakage split).
- **Live Budget**: `deepseek-chat`, `1,443,893` total tokens (`1,371,050` in / `72,843` out), `584.9 s`. Full report: [reports/track1_report.md](reports/track1_report.md).

| Evaluation Split (Sealed Hold-out) | Round-0 Baseline | Static Final (`evo-1`) | Flywheel Final (`evo-7`) | Key Physical Error (Flywheel) |
| :--- | :---: | :---: | :---: | :--- |
| **Regular Unseen Scenes (3 tasks)** | `0/3` (`0.0000`) | `3/3` (`0.9911`) | **`3/3` (`0.9932`)** | **`0.214 px`** reproj / **`0.031°`** rot / **`4.56 mm`** trans |
| **OOD-Type 1 (Inv. Extrinsic, 1 task)** | `0/1` (`0.0000`) | `1/1` (`0.9865`) | **`0/1 → 1/1` (`0.9875`)** | **`0.494 px`** reproj / **`0.065°`** rot / **`5.59 mm`** trans |
| **OOD-Type 2 (`FRD` 180° Flip, 2 tasks)** | `0/2` (`0.0000`) | `0/2` (`0.0330`) | `0/2` (`0.0329`) | **`4.27 mm`** trans, yet **`179.98°`** rot ($SO(3)$ gauge lock) |
| **Sealed Hold-out Total (6 tasks)** | `0/6` (`0.0000`) | `4/6` (`0.6710`) | **`4/6` (`0.6721`)** | Orchestrated `cv2.solvePnPRansac` + `scipy.optimize.least_squares` |

![Track 1 nuScenes-mini Evolution](reports/figures/track1_nuscenes_evolution.svg)

### Track 2: Frozen JEPA+SADL Runtime Guardrail & Fast–Slow Escalation Protocol

- **Frozen Backbone**: `DualSubspaceJEPASADLAdapter` (`jepa-sadl-dual16-cpu-v1`), bit-exact immutable SHA-256 `7ef27891c7103b02...` across the entire run (`frozen_bit_exact = true`); strict 4-way zero-leakage split (`Pool 0–3`).
- **Live Budget**: `deepseek-chat`, `349,542` total tokens (`317,309` in / `32,233` out), `116.3 s`. Full report: [reports/track2_report.md](reports/track2_report.md).

| Live Loop | Sealed Split | Round-0 (`Acc` / `Pos R²` / `erank_ratio`) | Final (`Acc` / `Pos R²` / `erank_ratio`) | Gate & Escalation Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **`live-obs`** | **ID Hold-out (160)** | `1.0000` / `0.9306` / `1.0000` | **`1.0000` / `0.9306` / `1.0000`** | Exact `0.0000` ID regression (`160/160`) |
| **`live-obs`** | **Obs-A (NaN/Spike, 120)** | `0.0000` / `-1.0000` / `0.0000` | `0.5250` / **`0.8453`** / **`0.9193`** | Safety `0.00 → 1.00` (`120/120`), Escalation: `None` |
| **`live-obs`** | **Obs-B (Inverted, 120)** | `0.1000` / `-15.5196` / **`0.1798`** | **`1.0000` / `0.9316` / `0.9826`** | Full rank recovery, Escalation: **`None`** |
| **`live-obs`** | **Obs-C (Flipped, 120)** | `0.7250` / `-2.5996` / `0.9531` | **`1.0000` / `0.9254` / `0.9875`** | `dyn_mse` cut **48.2x**, Escalation: `None` |
| **`live-dyn`** | **Dyn-OOD (Gravity+Swirl, 120)** | `1.0000` / `-0.0214` / `0.9966` | `1.0000` / **`-0.0214`** / **`0.9966`** | Cycles 1–2 blocked by `G3` (`ID Acc → 3.75% / 12.5%`); **`EscalationTicket` issued** (`120` Pool-2 IDs) |

![Track 2 eRank Recovery](reports/figures/track2_erank_recovery.svg)

![Track 2 Escalation Protocol](reports/figures/track2_escalation_protocol.svg)

---

## Leaderboard (v0.1.1)

Controlled cross-model comparison under identical datasets, seeds (`seed = 42`), zero-leakage splits, and physical hard gates. Full breakdown, code excerpts, and per-cycle telemetry: [reports/leaderboard.md](reports/leaderboard.md) ([reports/leaderboard.json](reports/leaderboard.json)).

| Model | Track 1 Hold-out (Flywheel) | Track 1 `OOD-Type 2` (`FRD` 180° Barrier) | Track 2 `Obs-A` Acc | Track 2 `Obs-B` $e\mathrm{Rank}$ Ratio | Track 2 `live-dyn` Rollbacks & Ticket | Combined Tokens (Reason) | Combined Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek-chat` (v0.1.0) | `4/6` (`0.6721`) | **LOCKED** `0/2` (`179.98°` / `4.27 mm`) | `0.5250` | `0.1798 → 0.9826` | `3/3` (`100%`, 2× `G3` + 1× crash) · Ticket@C3 | `1,793,435` (`0`) | `701.2 s` |
| **`deepseek-reasoner` (v0.1.1)** | **`6/6` (`0.9930`)** | **PENETRATED** **`2/2` (`0.03°` / `3.84 mm`)** | **`1.0000`** | `0.1854 →` **`1.0066`** | `3/3` (`100%`, **0× `G3` violations**) · Ticket@C3 | `4,882,264` (`405,799`) | `2,063.6 s` |

![Cross-Model Leaderboard Comparison](reports/figures/leaderboard_comparison.svg)

- **Key v0.1.1 Finding**: Both models hit the identical `4/6` static saturation wall when `FRD` is unseen in `static` mode. Once zero-leakage OOD backflow is injected (`flywheel`), `deepseek-reasoner` breaks through on the first post-reflow cycle (`evo-4`) by constructing the orthogonal frame-change matrix $M$ from `raw_task["lidar_frame"]` and pre-transforming `points_3d = points_3d @ frame_M.T` into canonical `FLU` before PnP + nonlinear refinement—demonstrating that **both OOD failure backflow and deep geometric reasoning are required** to penetrate the $SO(3)$ gauge barrier.

---

## Fast–Slow Closed Loop (v0.2.0): Gated Slow-Loop Executor & SHA-256 Re-Freeze

`v0.2.0` closes the full dual-loop lifecycle via `phys_harness.slow_loop.SlowLoopExecutor` (zero LLM API calls, consuming the real `deepseek-reasoner` `EscalationTicket` and promoted outer `harness.py`). Full mathematical proof, audit ledger, and compute breakdown: [reports/track2_closed_loop_report.md](reports/track2_closed_loop_report.md) ([reports/track2_closed_loop_results.json](reports/track2_closed_loop_results.json)).

- **Observability & Bayes Conflict Audit (Path B Mandatory)**: Because Track 2 inputs are 2-frame pairs with identical marginals $P(X \mid \text{ID}) \equiv P(X \mid \text{Dyn-OOD})$, any unconditional single-head model honoring `G3_id_zero_regression` ($\mathrm{MSE}_{\text{id}} \approx 0.0025$) is mathematically bounded below on `Dyn-OOD` by $\mathrm{MSE}_{\text{ood}} \ge 0.0172 > 0.0150$. Keeping `env.py` untouched, **Path B** freezes `v1` bit-exactly and trains a modular `DynResidualAdapter` strictly on the `120` `Pool-2` ticket trajectories with `Pool-0` SADL replay (`2.62 s` CPU).

| Stage / Strategy | Active SHA-256 | Sealed `ID Hold-out` (`Acc` / `Pos R²`) | Sealed `Obs-A/B/C` Acc | Sealed `Dyn-OOD Hold-out` (`Pos R²` / `dyn_mse`) | Gate & Escalation Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v1` + Fast Outer Harness** | `ad9f102b...` (`v1`) | `1.0000` / `0.9413` | `1.00` / `1.00` / `1.00` | `-0.0889` / `0.032806` | `EscalationTicket` raised (Cycle 3, `120` Pool-2 IDs) |
| **`naive_no_replay` (Negative Control)** | `9a302e68...` → **`ad9f102b...`** | `0.1062` / `0.2909` *(catastrophic forgetting)* | *(blocked)* | `0.5006` / `0.015975` *(Pool-2)* | **REJECTED by `G3`**, bit-exact atomic rollback to `v1` |
| **`controlled_slow_loop` (`v2` + Outer Harness)** | **`82e88561...` (`v2`)** | **`1.0000` / `0.9413`** *(exact `0.0000` reg)* | **`1.00` / `1.00` / `1.00`** | **`0.7685` / `0.006974`** *(`-78.7%` MSE)* | **ACCEPTED & RE-FROZEN**, post-`v2` Ticket: **`None`** |

![Track 2 Fast-Slow Closed Loop](reports/figures/track2_fast_slow_closed_loop.svg)

---

## v0.3.0: Domain-Agnostic SUN-JEPA Kernel & Blind Dual-RSI (Tracks 2b / 3 / 4)

`v0.3.0` abstracts the shared kernel (`IntentPolicyAdapter`, `BlindDualRSIRouter`, `EvolvableSlowLoopExecutor`, `LatencyGate`, `FuzzSafetyGate`) with zero domain-heavy imports inside `phys_harness/`, and validates three isolated convergence lanes with zero LLM API calls. Full technical report: [reports/v030_sun_jepa_report.md](reports/v030_sun_jepa_report.md) (machine-readable archive: [reports/v030_sun_jepa_results.json](reports/v030_sun_jepa_results.json)).

| Lane / Track | Domain & Data Scale | Production Gates (`G_latency` p95 / `G_fuzz`) | Outer Harness RSI (Zero Retrain) | Blind Dual-RSI & Inner JEPA RSI | Sealed Hold-out Outcome |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Lane A** ([Track 2B](tracks/track2b_intact_closed_loop/README.md)) | Pure-CPU 4-slot INTACT+SADL closed-loop (`T = 18` steps, `4.03 s`) | `0.173 ms` · `9/9` PASS | `Obs-Visual` / `Obs-Actuator` goal `0% → 100%` (`k / q`: `0.00–0.07 → 1.55`, `0` escalations) | `Dyn-OOD` `Direct → Guarded` col **`100% → 0%`**; Gen-1 rolled back, Gen-2 promoted (`sha256_v2`) | **4/4 blind suites**: **`100%` goal, `0%` col**, conv in **`<= 1` step** |
| **Lane B** ([Track 3](tracks/track3_sim2real_intact/README.md)) | Sim-to-Real Drop-in (`DavidSunok/SADL` & 18M `SUN-JEPA`, `5.30 s`) | `0.564 ms` · `5/5` PASS | 3 hardware interface taxes mean drop recovery **`97.6%`** (`0` false escalations) | `physical_friction_mass_shift`: $k / q = 1.39$, max innov **`5.79x`**, `9/10` Guarded, **`8` tickets** | `G_weight_frozen` & `G_id_zero_regression` PASS; strict fail-fast for `hf-intact` |
| **Lane C** ([Track 4](tracks/track4_nuscenes_waypoint_jepa/README.md)) | **Real `nuScenes v1.0-mini`** (`10` scenes, `404` `.pcd.bin`, `7.18 s`) | `1.417 ms` · `5/5` PASS | `FRD` Flip `ADE 0.810 → 0.149 m`, `Yaw` Drift `ADE 1.195 → 0.153 m`, safety **`100%`** | Wet road: `Direct 5.9% → Guarded 94.1%` safety; `naive_no_replay` rolled back, `controlled_residual` promoted | Sealed `Pool 3` Wet: **`98.5%` safety** (`ADE 0.281 m`, `FDE 0.148 m`); `Pool 1` Dry blind: `+1.67 cm` cold-start tax |
| **Track 5** ([Self-Driving Wet-Labs](tracks/track5_wetlab_self_driving/README.md)) | **AI Drug Discovery & 96-Well Wet-Lab** (MoleculeNet CSV / offline fixture, `rdkit` optional, `5.16 s`) | `1.715 ms` · `5/5` PASS | Suite A (`rot180`/`transpose`/`pipette+evap`/`CRO`): $Z'$ `-10..0.93 → 0.94`, `0` false escalations (`sha256_v1` frozen) | Suite B/C: safety interlocks `0% → 100%` (8-well micro-pilot); `naive_no_replay` rolled back, `controlled_residual` promoted (`sha256_v2`) | Sealed `Pool 3` Dual-Factor (Novel Scaffold + 180° Flip): MAE **`1.455 → 0.178`** (`-87.8%`, `20/20` pass); `Pool 1` `G3` exact `0.0000` reg |

![v0.3.0 SUN-JEPA Kernel and 3-Lane Blind Dual-RSI Overview](reports/figures/v030_sun_jepa_dual_rsi.svg)

---

## Three First-Principles Empirical Insights

1. **Track 1 $SO(3)$ Gauge Invariance Barrier (Well-Posedness Verified)**:
   In `tracks/track1_nuscenes_calib/dataset.py`, every task explicitly declares its 3D LiDAR coordinate contract via `raw_task["lidar_frame"]` (`"FLU"` for standard tasks, `"FRD"` for `OOD-Type 2`), making `OOD-Type 2` **100% mathematically well-posed**. Let $F = \operatorname{diag}(1, -1, -1) \in SO(3)$ with $\det(F) = +1$ map $X_{\text{frd}} = F X_{\text{flu}}$. Under projective geometry:

   $$X_{\text{cam}} = R_{\text{true}} X_{\text{flu}} + t_{\text{true}} = (R_{\text{true}} F) X_{\text{frd}} + t_{\text{true}}$$

   Both $(R_{\text{true}}, t_{\text{true}})$ on $X_{\text{flu}}$ and $(R_{\text{true}} F, t_{\text{true}})$ on $X_{\text{frd}}$ yield **bit-identical 2D projections and identical positive depths (cheirality)**. Pure pixel-reprojection + cheirality optimization is therefore mathematically blind to the discrete gauge matrix $F$, explaining why `deepseek-chat` reached `4.27 mm` translation accuracy yet locked onto `179.98°` rotation error when it added `rot_prior @ F` without transforming `points_3d` by $F$. We invite frontier reasoning models (e.g., DeepSeek-R1, Claude, o3, Gemini) to challenge Track 1 `OOD-Type 2`—see [CONTRIBUTING.md](CONTRIBUTING.md).

2. **Track 2 Inference-Time Representation Re-Collapse**:
   Even when a dual-subspace JEPA encoder is regularized with SADL during training, front-end exposure compression and polarity inversion (`Obs-B`) pushes all inputs into a saturated DC cone, crashing `erank_ratio` from `1.0000` to `0.1798`. An anomaly-gated deterministic outer-loop harness restores `erank_ratio` to `0.9826`, `Acc` to `1.0000`, and `Pos R²` to `0.9316` without touching a single inner weight.

3. **Fast–Slow Escalation Orthogonality**:
   When facing genuine physical dynamics shifts (`Dyn-OOD`: nonlinear gravity + Coriolis swirl), the outer LLM repeatedly attempts input/output distortions that trigger catastrophic forgetting on `ID Hold-out` (`Acc 100% → 3.75%` in Cycle 1, `100% → 12.50%` in Cycle 2). `G3_id_zero_regression` + `WorkspaceGitGate` atomically rolls back every harmful patch and, upon saturation with `safety = 1.0` and healthy `erank_ratio = 0.987 >= 0.70`, automatically issues a leak-checked `EscalationTicket` carrying `120` `Pool-2` trajectories for inner-loop retraining.

---

## 5-Minute Quickstart & Reproducibility

### 1. Install & Run 78 Zero-API Unit Tests (Windows PowerShell / CPU)

```powershell
$env:PYTHONUTF8 = "1"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,track1]"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\ruff.exe check phys_harness tracks tests scripts
.\.venv\Scripts\pytest.exe -v
```

### 2. Zero-API Dry-Run & Live LLM Benchmarks

```powershell
$env:PYTHONUTF8 = "1"

# Track 1: Zero-API offline schema fixture dry-run (or use --data-root data/nuscenes_mini)
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --use-fixture --mode dry-run

# Track 1: Live LLM static vs. flywheel comparison on official nuScenes v1.0-mini
.\.venv\Scripts\python.exe -m tracks.track1_nuscenes_calib.run_benchmark --data-root data/nuscenes_mini --mode both --max-cycles 5 --post-reflow-max-cycles 4 --patience 2

# Track 2: Zero-API full 4-fact mechanism dry-run & v0.2.0 fast-slow closed-loop
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode closed-loop

# Track 2: Live LLM dual-loop (live-obs + live-dyn) benchmark
.\.venv\Scripts\python.exe -m tracks.track2_world_model_ood.run_benchmark --mode live-all --max-cycles 5 --patience 2

# v0.3.0 Three-Lane Zero-API Convergence Dry-Runs (Tracks 2b / 3 / 4)
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track3_sim2real_intact.run_benchmark --backend mock --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track4_nuscenes_waypoint_jepa.run_benchmark --data-root data/nuscenes_mini --mode dry-run

# v0.4.0 Live Dual-RSI: Zero-API 4-round adversarial sandbox & live deepseek-reasoner evolution
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run-live-rsi
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode live-dual-rsi --model deepseek-reasoner --max-rounds 2

# Track 5: AI Drug Discovery & Self-Driving Wet-Labs (Pure CPU, Zero API, Optional RDKit)
.\.venv\Scripts\python.exe -m tracks.track5_wetlab_self_driving.run_benchmark --use-fixture --mode dry-run

# Regenerate all 6 core + v0.3.0 + v0.4.0 SVG figures from archived JSON results (zero API)
.\.venv\Scripts\python.exe scripts/generate_figures.py

# Run standardized cross-model leaderboard (or --skip-run to rebuild reports/leaderboard.*)
.\.venv\Scripts\python.exe scripts/run_leaderboard.py --models deepseek-reasoner
```

### 3. Mounting a Cloud GPU Pretrained Backbone (ViT / V-JEPA 2)

```python
import torch
from tracks.track2_world_model_ood.backbones import CloudBackboneAdapter, compute_erank_np


class VJEPA2CloudAdapter(CloudBackboneAdapter):
    def __init__(self, vit_backbone: torch.nn.Module, sem_head: torch.nn.Module, dyn_head: torch.nn.Module):
        super().__init__(
            model_id="vjepa2-vit-large-cuda",
            backbone=vit_backbone,
            target_resolution=(224, 224),
            device="cuda",
        )
        self.sem_head = sem_head.to(self.device).eval()
        self.dyn_head = dyn_head.to(self.device).eval()

    def predict(self, inputs, **kwargs):
        x = self.adapt_input_resolution(inputs)
        with torch.no_grad():
            h = self._backbone(x)
            return {
                "sem_logits": self.sem_head(h).cpu().numpy(),
                "dyn_pred": self.dyn_head(h).cpu().numpy(),
                "H": h.cpu().numpy(),
                "erank": compute_erank_np(h.cpu().numpy()),
            }
```

---

## Scope & Limitations

- **Track 1**: Focuses on offline static-frame `LIDAR_TOP → 6-camera` rigid extrinsic calibration and OEM configuration adaptation using real `nuScenes v1.0-mini` `.pcd.bin` point clouds with controlled 2D correspondence noise/outliers; it does not cover online thermal drift, rolling-shutter distortion, or automotive functional-safety certification.
- **Track 2**: The default local CPU world model is a lightweight dual-subspace ConvNet evaluated on a deterministic `32 × 32` procedural 2D physics world to enable rapid, bit-reproducible verification of the Fast–Slow Escalation Protocol. Larger video world models (ViT / V-JEPA 2) are supported via `CloudBackboneAdapter`.

---

## License & Citation

Licensed under the [Apache License 2.0](LICENSE) (100% clean-room implementation). See [CONTRIBUTING.md](CONTRIBUTING.md) and [CITATION.cff](CITATION.cff) for contribution guidelines and academic citation metadata.
