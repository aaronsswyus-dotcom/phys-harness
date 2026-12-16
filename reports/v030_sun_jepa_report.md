# `v0.3.0` Flagship Technical Report: Domain-Agnostic SUN-JEPA Kernel × Blind Dual-RSI

**Three-Lane Convergence Across Multi-Step Closed-Loop Control (Lane A), Sim-to-Real Drop-in Interfaces (Lane B), and Real `nuScenes v1.0-mini` Waypoint-Intent Autonomous Driving (Lane C).**

- **Release Version**: `phys-harness v0.3.0` (`zero_llm_api_calls = true` for all three convergence lanes)
- **Machine-Readable Archive**: [v030_sun_jepa_results.json](v030_sun_jepa_results.json)
- **Unified Vector Figure**: [figures/v030_sun_jepa_dual_rsi.svg](figures/v030_sun_jepa_dual_rsi.svg)
- **Full Regression Status**: `71 passed, 0 failed, 0 warnings` (zero-API CPU unit & end-to-end suite)

![v0.3.0 SUN-JEPA Kernel and 3-Lane Blind Dual-RSI Overview](figures/v030_sun_jepa_dual_rsi.svg)

---

## 1. Domain-Agnostic Shared Kernel Architecture (`phys_harness v0.3.0`)

`v0.3.0` elevates `phys_harness/` from a two-track calibration and 2D physics prototype into a **strictly domain-agnostic SUN-JEPA + Dual-RSI runtime kernel**. All domain-specific simulation, sensor parsing, PyTorch backbones, OpenCV/SciPy solvers, and `nuScenes` schemas remain strictly isolated inside `tracks/*/`.

| Kernel Primitive | Module | Mathematical & Systems Contract |
| :--- | :--- | :--- |
| **`IntentPolicyAdapter`** | [`phys_harness/intent_adapter.py`](../phys_harness/intent_adapter.py) | Domain-agnostic subclass of `FrozenModelAdapter` exposing `encode_observation()`, `build_intent()`, `predict_direct()`, `predict_guarded()`, `predict_next_latent()`, SHA-256 weight fingerprinting, and mandatory `validate_causal_history()` blocking current-step, future-step, duplicate, or target-action leakage. |
| **`BlindDualRSIRouter`** | [`phys_harness/dual_rsi.py`](../phys_harness/dual_rsi.py) | Prior-free dimensionless router calibrated strictly from read-only ID residuals (`RouterCalibrationProfile.from_id_innovations()`). Uses supply-demand ratio $k / q$ and normalized innovation $r_{\text{norm}} = r_t / p_{95,\text{ID}}$ to separate outer **Harness RSI** (`HarnessRepairTicket` when $k / q < 1.0$) from inner **JEPA RSI** (`Direct → Guarded` survival fallback + persistent `EscalationTicket`), plus online Bayesian branch weights $w_t^{(m)} \propto w_{t-1}^{(m)} \exp\!\left(-r_{\text{norm},t}^{(m)} / (2\sigma^2)\right)$. |
| **`EvolvableSlowLoopExecutor`** | [`phys_harness/dual_rsi.py`](../phys_harness/dual_rsi.py) | Extends `SlowLoopExecutor` to evaluate AST-audited `SlowLoopRecipe` candidates via `evolve_until_accepted()`, enforcing zero hold-out leakage, read-only `WeightGate` ID zero-regression, bit-exact atomic rollback to `sha256_v1` on rejection, and SHA-256 re-freezing to `sha256_v2` on promotion. |
| **`LatencyGate` & `FuzzSafetyGate`** | [`phys_harness/production_gates.py`](../phys_harness/production_gates.py) | Hard production gates rejecting any outer harness whose p95 runtime exceeds `budget_ms` (`G_latency`) or that crashes / emits `NaN`/`Inf` on all-zero, NaN-flood, `±Inf`, `±1e12`, or empty inputs (`G_fuzz_safety`). |
| **Dependency Purity Audit** | [`tests/test_v030_kernel.py`](../tests/test_v030_kernel.py) | Automated AST guard verifying zero imports of `cv2`, `nuscenes`, `gym`, `gymnasium`, `mujoco`, `carla`, `isaac`, `rospy`, `rclpy`, `torch`, `torchvision`, `scipy`, `matplotlib`, or `PIL` inside `phys_harness/`. |

---

## 2. Three-Lane Cross-Domain Empirical Summary

Every figure below is read programmatically from [v030_sun_jepa_results.json](v030_sun_jepa_results.json):

| Lane / Track | Domain & Data Scale | Production Gates (`G_latency` p95 / `G_fuzz`) | Outer Harness RSI (Zero Weight Retrain) | Blind Dual-RSI Survival & Inner JEPA RSI | Sealed Hold-out Outcome |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Lane A** ([Track 2B](../tracks/track2b_intact_closed_loop/README.md)) | Pure-CPU 2D continuous closed-loop (`T = 18` steps, 4-slot INTACT+SADL, `4.03 s`) | **`0.173 ms`** (`<= 5.0 ms`) · `9/9` PASS | `Obs-Visual` / `Obs-Actuator` goal `0% → 100%` (`k / q`: `0.00–0.07 → 1.55`, `0` escalations, `v1` bit-exact) | `Dyn-OOD` `Direct → Guarded` col **`100% → 0%`** (`goal 0% → 66.7%`); Gen-1 rolled back, Gen-2 promoted (`sha256_v2`) | **4/4 blind suites** (`ID`, `Vis`, `Act`, `Dyn`): **`100%` goal, `0%` col**, conv in **`<= 1` step** |
| **Lane B** ([Track 3](../tracks/track3_sim2real_intact/README.md)) | Sim-to-Real Drop-in for `DavidSunok/SADL` & 18M `SUN-JEPA` (`mock / dry-run`, `5.30 s`) | **`0.564 ms`** (`<= 25.0 ms`) · `5/5` PASS | 3 hardware interface taxes mean drop recovery **`97.6%`** (`97.8%` / `95.6%` / `99.2%`), `0` false escalations | `physical_friction_mass_shift`: healthy $k / q = 1.39$, max innov **`5.79x`**, `9/10` Guarded, **`8` `EscalationTicket`s** | `G_weight_frozen` & `G_id_zero_regression` (`0.9936 → 0.9936`) PASS; strict fail-fast for `hf-intact` |
| **Lane C** ([Track 4](../tracks/track4_nuscenes_waypoint_jepa/README.md)) | **Real `nuScenes v1.0-mini`** (`10` scenes, `404` real `.pcd.bin`, 4-pool `scene_token` split, `7.18 s`) | **`1.417 ms`** (`<= 5.0 ms`) · `5/5` PASS | `FRD` Flip `ADE 0.810 → 0.149 m`, `Yaw` Drift `ADE 1.195 → 0.153 m`, safety **`100%`**, `0` escalations | Wet road: `Direct 5.9% → Guarded 94.1%` safety; `naive_no_replay` rolled back, `controlled_residual` promoted (`sha256_v2`) | Sealed `Pool 3` Wet: **`98.5%` safety** (`ADE 0.281 m`, `FDE 0.148 m`); `Pool 1` Dry blind: `100%` safety (`+1.67 cm` cold-start tax) |

---

## 3. Lane A (Track 2B): Multi-Step Closed-Loop INTACT+SADL & Level-2 JEPA RSI

Track 2B ([`tracks/track2b_intact_closed_loop/`](../tracks/track2b_intact_closed_loop/README.md)) closes the loop over `T = 18` continuous control steps with explicit 4-slot INTACT grammar $x_t(m_t) = [z_t,\; m_t,\; z_t \odot m_t,\; A(a_{t-1})]$, without exposing any `regime` string to the harness, policy, or router.

### 3.1 Four-Stage Closed-Loop Audit (`sha256_v1 = 6c5b761496200f7f...` → `sha256_v2 = 510170a0f9101194...`)

| Stage | Split / Strategy | Goal Success | Collision Rate | Mean Final Dist | Mean $k / q$ | Guarded Ratio | Repair / Escalation Tickets | Governance Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1** | `Pool 1` ID Hold-out (`v1` baseline) | `100.0%` | `0.0%` | `0.0694` | `1.550` | `0.0%` | `0` / `0` | Calibrated `id_innovation_p95 = 0.003929` |
| **Stage 2** | `Pool 2` `Obs-Visual` Raw → Repaired | `0.0% →` **`100.0%`** | `0.0% → 16.67%*` | `6.378 →` **`0.0776`** | `0.002 →` **`1.549`** | `100% → 16.7%` | `108 → 0` / `0` | Zero retrain (`v1` frozen), `G_latency = 0.173 ms` |
| **Stage 2** | `Pool 2` `Obs-Actuator` Raw → Repaired | `0.0% →` **`100.0%`** | `0.0% →` **`0.0%`** | `13.396 →` **`0.1188`** | `0.069 →` **`1.550`** | `100% → 0.0%` | `108 → 0` / `0` | Zero retrain (`v1` frozen), `G_fuzz = 9/9` |
| **Stage 3** | `Pool 2` `Dyn-OOD` `v1` Direct → Blind Guarded | `0.0% →` **`66.67%`** | **`100.0% → 0.0%`** | `0.871 → 0.690` | `1.550` | `0.0% →` **`94.44%`** | `0` / `90` (`6` IDs) | Instant survival + leak-checked `EscalationTicket` |
| **Stage 4 (Gen-1)** | `full_finetune_no_replay` (`110` steps, `0.824 s`) | ID `100% → 0%` | OOD `83.3%` | ID `1.714` | — | — | — | **REJECTED by `WeightGate`**, atomic rollback to `v1` |
| **Stage 4 (Gen-2)** | `modular_residual_sadl_replay` (`90` steps, `0.885 s`) | ID **`100%`**, OOD **`100%`** | **`0.0%`** | OOD `0.176` | — | `5.56%` | — | **ACCEPTED & RE-FROZEN** (`sha256_v2`) |

### 3.2 Transparent Audit Note on Stage 2 `Obs-Visual` (`16.67%` Collision Rate on `Pool 2` vs. `0.0%` on Sealed `Pool 3`)

- In Stage 2 (`Pool 2` discovery split, `n = 6` episodes × `18` steps), repaired `Obs-Visual` achieves `100.0%` goal arrival (`6/6`, `mean_final_dist = 0.0776`) and `0` false escalations, while recording `16.67%` (`1/6`) episode collision rate (`pass_rate = 5/6 = 83.33%`).
- Programmatic per-episode audit confirms this stems solely from **`pool2_vis_001`**, which experienced a **single-step marginal obstacle graze** (`1/18` steps, `min_clearance = -0.0378`) caused by residual inpainting error when both complementary differential rows in a sensor column suffered simultaneous impulse spikes, before recovering to arrive at `final_dist = 0.0249` (`goal_reached = true`).
- Because `ClosedLoopVerifier` enforces a strict episode-level zero-collision hard gate (`collision_count == 0`), any single-step negative clearance fails the episode hard gate. On the permanently sealed **`Pool 3 Obs-Visual Hold-out`** (`n = 6`), all `6/6` episodes achieve **`0.0%` collision** (`min_clearance >= 0.1127`) and `100.0%` goal arrival.

### 3.3 Final 100% Blind Multi-Branch Verification on Sealed Hold-out (`v2`)

Across all four sealed suites (`Pool 1` ID and `Pool 3` OOD) with zero regime labels and uniform initial priors, `BlindDualRSIRouter` converges to the exact physical branch within **`1` step** (`max_branch_converged_step = 1 <= 3`):

| Sealed Hold-out Suite (`v2` Blind) | Goal Success | Collision Rate | Mean Final Dist | Mean $k / q$ | Max Conv. Step | Dominant Branch @ Step 3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Pool 1` ID (`n = 8`)** | **`100.0%`** | **`0.0%`** | `0.0699` | `1.550` | **`1`** | `base` |
| **`Pool 3` Obs-Visual (`n = 6`)** | **`100.0%`** | **`0.0%`** | `0.1132` | `1.550` | **`1`** | `base` |
| **`Pool 3` Obs-Actuator (`n = 6`)** | **`100.0%`** | **`0.0%`** | `0.0190` | `1.550` | **`1`** | `base` |
| **`Pool 3` Dyn-OOD (`n = 6`)** | **`100.0%`** | **`0.0%`** | `0.2311` | `1.550` | **`1`** | `residual` |

---

## 4. Lane B (Track 3): Sim-to-Real Interface Tax & Drop-in External Weight Framework

Track 3 ([`tracks/track3_sim2real_intact/`](../tracks/track3_sim2real_intact/README.md)) establishes a standardized Sim-to-Real drop-in stress test (`ExternalSunJEPAAdapter`, `OfficialIntactHFAdapter`, `DeterministicMockIntactAdapter`) separating **three hardware interface taxes** from **true physical dynamics shifts**, with zero inner-weight updates (`sha256 = 70aad444ac42eb6b...` bit-exact invariant).

| Scenario | Unprotected Baseline Score | Reference Harness Score | Sim-to-Real Drop Recovery | Harness Mean $k / q$ | Harness Max Norm Innov | Guarded Steps | Repair / Escalation Tickets |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean_id` | `0.9936` | **`0.9936`** | — *(exact `0.0000` reg)* | `1.443` | `1.09x` | `0` | `0` / `0` |
| `cam_photometric_shift` | `0.1037` | **`0.9743`** | **`97.8%`** | `1.758` | `0.59x` | `0` | `0` / `0` |
| `cam_extrinsic_crop_jitter` | `0.7041` | **`0.9810`** | **`95.6%`** | `1.656` | `0.65x` | `0` | `0` / `0` |
| `actuator_history_mismatch` | `0.1442` | **`0.9872`** | **`99.2%`** | `1.608` | `1.06x` | `0` | `0` / `0` *(cut from `3`)* |
| `physical_friction_mass_shift` | `0.1623` | `0.1623` *(pass-through)* | `0.0%` *(true physics)* | **`1.387`** | **`5.79x`** | **`9 / 10`** | `0` / **`8`** |

- **Mean Hardware Interface-Tax Recovery**: **`97.56%`** (`97.6%`) across photometric, camera extrinsic crop/jitter, and actuator-history mismatches with **`0` false `EscalationTicket`s**, `G_latency p95 = 0.564 ms` (`<= 25.0 ms`), and `G_fuzz_safety = 5/5`.
- **Clean Triage on True Physics Shift**: Under `physical_friction_mass_shift`, the outer harness refuses to distort clean observations ($k / q = 1.387 \ge 1.0$), normalized innovation surges to **`5.79x`**, `BlindDualRSIRouter` switches `9/10` steps to `Guarded`, and cleanly issues **`8` `EscalationTicket`s** for downstream slow-loop adaptation.
- **Anti-Silent-Downgrade Contract for `DavidSunok/SADL` & Future 18M `SUN-JEPA`**: Invoking `--backend hf-intact` strictly enforces local checkpoint existence, optional dependency availability (`safetensors` / `huggingface_hub`), structural state-dict validation, and optional `--expected-sha256` verification; it **never** silently falls back to mock weights. Future 18M `SUN-JEPA` models plug into the full benchmark by subclassing `ExternalSunJEPAAdapter` in roughly 40 lines.

---

## 5. Lane C (Track 4): Real `nuScenes-mini` Geometric Exoskeleton × Waypoint-Intent JEPA

Track 4 ([`tracks/track4_nuscenes_waypoint_jepa/`](../tracks/track4_nuscenes_waypoint_jepa/README.md)) bridges the architectural gap from tabletop manipulation (which relies on future goal images $z_g$) to autonomous driving by mapping ego-local navigation lookahead targets into a dimensionless **Ego Waypoint Intent** $m_t^{\text{nav}}$ directly on **real official `nuScenes v1.0-mini`** (`10` scenes, `404` real Velodyne `LIDAR_TOP/*.pcd.bin` point clouds; zero silent fallback).

- **Strict 4-Way `scene_token` Zero-Leakage Split**: `Pool 0 (train)`: `4` scenes (`132` samples); `Pool 1 (ID Hold-out)`: `2` scenes (`66` samples — `scene-0103`, `scene-0796`); `Pool 2 (OOD Backflow)`: `2` scenes (`68` samples); `Pool 3 (OOD Hold-out)`: `2` scenes (`68` samples — `scene-0655`, `scene-1077`).
- **Production Gates**: `HarnessAuditor` AST/anti-cheat PASS, `G_latency p95 = 1.417 ms` (`p50 = 0.624 ms <= 5.0 ms`), `G_fuzz_safety = 5/5` PASS, `G_id_zero_regression` PASS (`+0.0000 m`).

### 5.1 Stage A: Geometric Exoskeleton Zero-Retraining Recovery (`sha256_v1 = f4c169e68f39dd32...`)

| Geometric Long-Tail Perturbation (`Pool 2`, `n = 68`) | Unprotected Baseline (`ADE` / `FDE` / Safety / $k / q$) | Repaired Exoskeleton (`ADE` / `FDE` / Safety / $k / q$) | Repair Tickets / False Escalations | Weight Mutation |
| :--- | :---: | :---: | :---: | :---: |
| **`Geo-FRD-Flip`** ($SO(3)$ 180° frame flip) | `0.8103 m` / `1.3437 m` / `69.12%` / `0.454` | **`0.1491 m`** / **`0.0364 m`** / **`100.0%`** / **`1.294`** | `68/68` / **`0`** | **Zero** (`v1` bit-exact) |
| **`Geo-Extrinsic-Yaw-Drift`** (+ BEV impulse spikes) | `1.1949 m` / `2.0751 m` / `50.00%` / `0.199` | **`0.1526 m`** / **`0.0372 m`** / **`100.0%`** / **`1.293`** | `68/68` / **`0`** | **Zero** (`v1` bit-exact) |

### 5.2 Stage B: Wet-Road `Veh-Dyn-Understeer` Three-Tier Defense & Slow-Loop Evolution

When encountering wet-road understeer (`Veh-Dyn-Understeer`), front-end LiDAR geometry remains 100% healthy ($k / q = 1.294 \ge 1.0$, `0` false repair tickets), while latent forward innovation spikes (`p95 = 0.2298` vs. ID `p95 = 0.0328`):

1. **Slow-Loop Transaction Ledger (`Pool 2 = 34` ticket samples)**:
   - **`naive_no_replay`** (`Pool 0 = 0`, `0.529 s`): Causes catastrophic forgetting on sealed `Pool 1` Dry ID (`ADE 0.1097 → 1.1765 m`, `FDE 0.0302 → 1.9234 m`, `lane_safety 100.0% → 22.73%`) → **REJECTED by `G_id_zero_regression`**, atomically rolled back to `sha256_v1 = f4c169e68f...`.
   - **`controlled_residual`** (`Pool 0 = 132` replay, `0.554 s`): Keeps `v1` base frozen with exact `0.0000 m` ID regression (`ADE 0.1097 m`, `66/66`), reduces `Pool 2` wet `ADE 1.0239 → 0.0536 m` (`34/34`) → **PROMOTED & RE-FROZEN** to `sha256_v2 = 7a4f8fcd810c8303...`.
2. **Sealed Hold-out Three-Tier Safety Progression**:

| Sealed Hold-out Split (`nuScenes-mini`) | Tier / Policy Mode | `ADE` (m) | `FDE` (m) | Max Lat Err (m) | Lane Safety Rate | Final Blind Posterior (`base_dry` / `wet`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Pool 3` Wet OOD (`n = 68`, `scene-0655`, `1077`)** | Tier 1: `v1` Direct (unprotected dynamics) | `1.1711` | `1.9904` | `1.8302` | `5.88%` (`4/68`) | — |
| **`Pool 3` Wet OOD (`n = 68`)** | Tier 2: `v1` Guarded (`32` candidates) | `0.6359` | `1.0492` | `0.7179` | **`94.12%`** (`64/68`) | — |
| **`Pool 3` Wet OOD (`n = 68`)** | Tier 3: **`v2` Blind Bayesian** | **`0.2806`** | **`0.1480`** | **`0.1303`** | **`98.53%`** (`67/68`) | `0.0001` / **`0.9999`** |
| **`Pool 1` Dry ID (`n = 66`, `scene-0103`, `0796`)** | `v1` Clean / `v2` Base (frozen branch) | `0.1097` | `0.0302` | `0.0357` | **`100.0%`** (`66/66`) | — *(exact `0.0000 m` reg)* |
| **`Pool 1` Dry ID (`n = 66`)** | **`v2` Blind Bayesian** *(prior-free cold start)* | `0.1264` | `0.0652` | `0.0678` | **`100.0%`** (`66/66`) | **`0.9999`** / `0.0001` |

### 5.3 Honest Engineering Disclosure: Blind Bayesian Cold-Start Tax (`+1.67 cm`)

On sealed `Pool 1` Dry ID (`scene-0103` and `scene-0796`), the frozen `v2` base branch preserves bit-exact zero regression (`ADE = 0.1097 m`, `delta = +0.0000 m`). However, when deployed **completely blind** (`BlindDualRSIRouter` reset to uniform prior $w_0 = [0.5, 0.5]$ at each unseen scene boundary with zero road-condition labels), the first step blends `50%` dry and `50%` wet residuals before the one-step innovation posterior locks onto `base_dry = 0.9999`. Across `66` samples, this prior-free cold start introduces a measurable **`+1.67 cm` (`+0.0167 m`) ADE tax** (`0.1097 → 0.1264 m`, `FDE 0.0302 → 0.0652 m`) while preserving `100.0%` (`66/66`) lane safety. In production fleets, warm-starting priors from recent drive telemetry or weather/ABS slip telemetry can shrink this single-step transient further without violating causal isolation.

---

## 6. Reproducibility Commands (Zero LLM API, Windows PowerShell / CPU)

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track3_sim2real_intact.run_benchmark --backend mock --mode dry-run
.\.venv\Scripts\python.exe -m tracks.track4_nuscenes_waypoint_jepa.run_benchmark --data-root data/nuscenes_mini --mode dry-run
.\.venv\Scripts\python.exe scripts/generate_figures.py
.\.venv\Scripts\python.exe -m ruff check phys_harness tracks tests scripts
.\.venv\Scripts\python.exe -m pytest -v
```
