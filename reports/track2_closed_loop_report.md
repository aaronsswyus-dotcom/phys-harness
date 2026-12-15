# Track 2 Fast–Slow Closed-Loop Report (v0.2.0)

**Zero-LLM-API Closed-Loop Verification of `SlowLoopExecutor`, Gated Weight Evolution, Atomic Rollback, and Next-Generation SHA-256 Re-Freezing.**

- **Machine-Readable Archive**: [track2_closed_loop_results.json](track2_closed_loop_results.json)
- **Consumed Fast-Loop Provenance**: [leaderboard/deepseek-reasoner_track2.json](leaderboard/deepseek-reasoner_track2.json) (`deepseek-reasoner`, `EscalationTicket` Cycle `3`, `120` leak-checked `Pool 2` trajectories, plus AST-audited outer-loop `harness.py`)
- **Zero-API Execution**: `zero_llm_api_calls = true` (all slow-loop updates, rollback tests, and 5-split sealed evaluations run deterministically on local CPU)
- **Zero-Leakage Provenance**: Slow-loop training consumed strictly `Pool 2` (`120` ticket trajectories) and `Pool 0` (`640` replay trajectories); `Pool 1 (ID Hold-out)` was strictly read-only for `WeightGate` (`G3_id_zero_regression`), and `Pool 3 (OOD Hold-out)` remained permanently sealed until post-freeze evaluation.

![Track 2 Fast-Slow Closed-Loop Evolution](figures/track2_fast_slow_closed_loop.svg)

---

## 1. First-Principles Dynamics Observability & Bayes Conflict Analysis

Before implementing inner-loop weight updates, we audited [tracks/track2_world_model_ood/env.py](../tracks/track2_world_model_ood/env.py) and [tracks/track2_world_model_ood/backbones.py](../tracks/track2_world_model_ood/backbones.py) to test whether second-order acceleration $\ddot{x}$ (inertial reflection vs. nonlinear gravity + Coriolis swirl) is mathematically observable from the backbone input tensor:

1. **2-Frame Input Contract**: Each observation passed to `DualSubspaceJEPASADLAdapter.predict()` is strictly a 2-frame pair $X = [f_{t-1}, f_t] \in [0, 1]^{2 \times 32 \times 32}$. Two frames determine position $p_t$ and first-order velocity $v_t$, never second-order acceleration $\ddot{x}$ (which requires $\ge 3$ frames).
2. **Identical Input Marginals**: In `env.py`, `_step_nonlinear_dyn_ood()` is applied exclusively to the $t \to t+1$ transition ($p_1 \to p_2$), so the input marginal distributions are mathematically identical:

   $$P(X \mid \text{regime} = \text{ID}) \equiv P(X \mid \text{regime} = \text{Dyn-OOD})$$

3. **Irreducible Bayes Conflict Lower Bound**: Let $f_{\text{id}}(X)$ and $f_{\text{ood}}(X)$ denote the ground-truth next-step positions under inertial vs. gravity+swirl physics. Across `2,000` Monte Carlo draws from the exact Track 2 state distribution, the mean squared physics divergence is:

   $$\mathrm{MSE}_\Delta = \mathbb{E}_X\!\left[\tfrac{1}{2}\|f_{\text{ood}}(X) - f_{\text{id}}(X)\|_2^2\right] = 0.032915, \quad \mathrm{RMS}_\Delta = 0.181426$$

   - For any balanced mixture ($\pi_{\text{id}} = \pi_{\text{ood}} = 0.5$), any unconditional single-head predictor $g_\theta(X)$ incurs a Bayes-optimal MSE lower bound of $\frac{1}{4}\mathrm{MSE}_\Delta = 0.008229$.
   - More sharply, under the hard gate `G3_id_zero_regression` requiring $\mathrm{MSE}_{\text{id}}(g_\theta) \approx 0.002521$, the $L^2(P_X)$ triangle inequality imposes an **irreducible lower bound on `Dyn-OOD` error** for *every* unconditional single-head model:

   $$\mathrm{MSE}_{\text{ood}}(g_\theta) \ge \left(\sqrt{\mathrm{MSE}_\Delta} - \sqrt{\mathrm{MSE}_{\text{id}}(g_\theta)}\right)^2 = \left(0.181426 - \sqrt{0.002521}\right)^2 = 0.017217 > 0.0150$$

4. **Architectural Conclusion — Path B Is Mathematically Mandatory**: Because $0.017217$ strictly exceeds the escalation tolerance $0.0150$, no unconditional single-head weight update can simultaneously preserve `G3_id_zero_regression` and solve `Dyn-OOD` without modifying `env.py`. We therefore keep `env.py` 100% untouched (`v0.1.x` zero evaluation drift) and adopt **Path B**:
   - **Frozen Base `v1` + Modular `DynResidualAdapter`**: All `v1` convolutional stem, semantic subspace $H_{\text{sem}}$, and nominal dynamics parameters remain bit-exact frozen; a lightweight zero-initialized residual branch (`DynResidualAdapter`, consuming `[H_dyn, H_dyn_next_pred, base_dyn_pred]` plus deterministic 2-frame foreground kinematics `[p_{t-1}, p_t, v_t]`) learns the nonlinear dynamics residual strictly from `Pool 2` ticket trajectories with `Pool 0` replay SADL $k_{\text{tr}}$ rank-equilibrium anchoring.
   - **Zero-Leakage Operating-Context Routing**: `resolve_operating_regime()` selects `"base"` for nominal inertial and sensor-corrupted streams (`ID`, `Obs-A/B/C`) and `"dyn_ood"` when an escalated physics-shift operating context is active, never inspecting sample IDs or hold-out labels.

---

## 2. Weight Lifecycle & Tamper-Evident SHA-256 Audit Ledger

| Stage / Strategy | Pool-2 / Pool-0 Samples | Steps / Time | Source SHA-256 (`v1`) | Candidate SHA-256 | Gate Verdict | Final Active SHA-256 | Atomic Freeze Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Initial `v1` Base** (`jepa-sadl-dual16-cpu-v1`) | `0` / `640` | `200` / `30.131 s` | — | `ad9f102b7eb13824...` | Baseline Frozen | `ad9f102b7eb13824...` | `True` (matches v0.1.1 archive) |
| **Negative Control: `naive_no_replay`** | `120` / `0` | `120` / `16.309 s` | `ad9f102b7eb13824...` | `9a302e6867e5de96...` | **REJECTED (`G3` failed)** | **`ad9f102b7eb13824...`** (rolled back) | `True` (`naive_rollback_bit_exact`) |
| **Path B: `controlled_slow_loop`** (`jepa-sadl-dual16-cpu-v2`) | `120` / `640` | `260` / `2.621 s` | `ad9f102b7eb13824...` | `82e8856119132224...` | **ACCEPTED** | **`82e8856119132224...`** (`sha256_v2`) | `True` (`v2_frozen_bit_exact`) |

- **Negative Control (`naive_no_replay`) Rejection Diagnosis**:
  - `G3_id_zero_regression failed`: `ID Hold-out Acc` collapsed `1.0000 → 0.1062` (`drop = 0.8938`), `ID Pos R²` plunged `0.9413 → 0.2909` (`drop = 0.6504`), `ID dyn_mse` surged `0.002521 → 0.030465`, and effective rank `erank(H)` fell `5.6195 → 4.0314`. Even on `Pool 2`, `dyn_mse = 0.015975 > 0.0150` while `Acc` crashed to `0.1167`.
  - `SlowLoopExecutor` immediately executed atomic rollback restoring `adapter.weight_fingerprint() == ad9f102b7eb13824b1846ec3cbdfc76b5afefc4d4506483dcc031773d153433b`.
- **Controlled Slow-Loop (`controlled_slow_loop`) Promotion**:
  - `Pool 2 Dyn-OOD`: `dyn_mse` dropped `0.028377 → 0.005382` (`-81.0%`), `Pos R²` surged `0.1129 → 0.8318`, `k_tr` stayed anchored at `3.1247` (vs. `3.0851` baseline), and `ID Hold-out` suffered exact `0.0000` regression (`Acc = 1.0000`, `Pos R² = 0.9413`).
  - Re-frozen into **`sha256_v2 = 82e88561191322246b1c88357bbddd15e3aacfa88de3f4871696e477f74aeac7`**, verified bit-exact immutable before and after full 5-split sealed inference.

---

## 3. All-Scenario Sealed Hold-out Matrix (`v1` vs. `naive` vs. `v2` + Outer Harness)

Every number below is measured on permanently sealed splits (`Pool 1` ID Hold-out and `Pool 3` OOD Hold-out), with the AST-audited `deepseek-reasoner` outer-loop `harness.py` mounted on `v1` and re-mounted unchanged on `v2`:

| Sealed Split | Stage 0: `v1` Identity Baseline (`Acc` / `Pos R²` / `dyn_mse`) | Stage 1: `v1` + Fast Outer Harness (`Acc` / `Pos R²` / `dyn_mse`) | Stage 2: `naive_no_replay` Rejected Candidate (`Acc` / `Pos R²` / `dyn_mse`) | Stage 4: **`v2` + Outer Harness (Closed Loop)** (`Acc` / `Pos R²` / `dyn_mse` / `erank_ratio`) |
| :--- | :---: | :---: | :---: | :---: |
| **ID Hold-out (160)** | `1.0000` / `0.9413` / `0.002521` | `1.0000` / `0.9413` / `0.002521` | `0.1062` / `0.2909` / `0.030465` *(ROLLED BACK)* | **`1.0000` / `0.9413` / `0.002521` / `1.0000`** *(0.0000 reg)* |
| **Obs-A (NaN/Spike, 120)** | `0.0000` / `-1.0000` / `inf` | `1.0000` / `0.9118` / `0.003514` | *(blocked before deployment)* | **`1.0000` / `0.9118` / `0.003514` / `1.0001`** |
| **Obs-B (Inverted, 120)** | `0.1000` / `-495.68` / `21.908` | `1.0000` / `0.9385` / `0.002713` | *(blocked before deployment)* | **`1.0000` / `0.9385` / `0.002713` / `1.0066`** |
| **Obs-C (Flipped, 120)** | `0.6333` / `-2.7320` / `0.162043` | `1.0000` / `0.9306` / `0.003015` | *(blocked before deployment)* | **`1.0000` / `0.9306` / `0.003015` / `0.9904`** |
| **Dyn-OOD (Gravity+Swirl, 120)** | `1.0000` / `-0.0889` / `0.032806` | `1.0000` / `-0.0889` / `0.032806` | `0.1167` / `0.5006` / `0.015975` *(Pool-2, ROLLED BACK)* | **`1.0000` / `0.7685` / `0.006974` / `0.9945`** *(`-78.7%` MSE)* |

- **Post-`v2` Escalation Check**: Re-evaluating `FlywheelController.evaluate_escalation()` on sealed `Pool 3 Dyn-OOD` after promoting `v2` returns **`None`** (`post_v2_escalation_ticket_issued = false`), confirming the fast–slow escalation loop is cleanly closed.

---

## 4. Fast Loop vs. Slow Loop Compute & Responsibility Boundary

| Loop Layer | Mechanism | Target Failure Modes | Compute & Time (Observed) | Weight Mutation & Governance |
| :--- | :--- | :--- | :--- | :--- |
| **Fast Outer Loop** (`OpenAICompatEvolver`) | Deterministic Python code synthesis (`preprocess_batch` / `postprocess_outputs`) | `Obs-A` (NaN/spikes), `Obs-B` (exposure/polarity eRank collapse), `Obs-C` (sensor mount flips) | `deepseek-reasoner`: `1,351,383` tokens (`678.9 s` API wall time; `346.2 s` obs + `332.7 s` dyn) | **Zero weight updates** (`sha256_v1` bit-exact immutable); governed by AST audit + `G1–G3` + `WorkspaceGitGate` |
| **Slow Inner Loop** (`SlowLoopExecutor`, Path B) | Modular `DynResidualAdapter` gradient training on leak-checked `Pool 2` ticket + `Pool 0` SADL replay | `Dyn-OOD` (nonlinear gravity + Coriolis swirl physics shift) | **0 LLM API tokens**, pure local CPU `260` steps in **`2.621 s`** (base `v1` pretrain: `30.131 s`) | **Controlled weight promotion** (`sha256_v1 → sha256_v2`); governed by zero-leakage provenance + `WeightGate` (`G3`) + atomic rollback |

---

## 5. Scope & Limitations

- The default Track 2 environment is a deterministic `32 × 32` 2D physics world with a lightweight CPU dual-subspace JEPA+SADL model. While `Path B` cleanly demonstrates modular residual adaptation and bit-exact SHA-256 weight governance, real-world robotic deployments with multi-frame histories ($\ge 3$ frames) or high-dimensional cloud V-JEPA backbones (`CloudBackboneAdapter`) may additionally leverage continuous online context inference or multi-step latent rollouts to route across multiple learned dynamics regimes automatically.
