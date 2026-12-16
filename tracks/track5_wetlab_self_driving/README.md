# Track 5: AI Drug Discovery & Self-Driving Wet-Labs (`track5_wetlab_self_driving`)

Clean-room pure-CPU Dual-RSI benchmark extending the frozen `phys_harness` (`v0.3.0`) kernel to **AI-driven pharmaceutical screening and automated wet-lab execution** (ANSI/SLAS 96-well microplates, liquid-handling safety interlocks, and scaffold/batch zero-leakage molecular adaptation).

---

## 1. First-Principles Three-Layer Operator Decomposition

Track 5 decomposes self-driving laboratory failures into three mathematically orthogonal layers so that deterministic hardware/CRO interface tax never pollutes world-model weights and genuine chemical/biological novelty never triggers unsafe full-plate reagent waste:

| Layer | Kernel Contract | Track 5 Concrete Operator | Failure Class Handled |
| :--- | :--- | :--- | :--- |
| **Layer 1: Outer Deterministic Exoskeleton (Fast, Zero Weight Updates)** | `HarnessAuditor`, `LatencyGate`, `FuzzSafetyGate`, `WorkspaceGitGate`, `HarnessRepairTicket` | `baseline_harness.py` (`preprocess_observation_exoskeleton`): $D_4$ plate orientation inversion via asymmetric control wells (Col 1 `A1–H1` + `A2` PC, Col 12 `A12–H12` NC, `D5`/`F8` QC), perimeter evaporation & linear column pipetting drift inversion, CRO unit normalization (`nM -> uM`, `IC50 -> pIC50`), `NaN`/empty/overflow imputation | **Suite A** interface tax: 180° plate flip, `8×12 ↔ 12×8` transpose, pipetting drift + edge evaporation, CRO unit mismatch & sensor corruption |
| **Layer 2: Blind Routing & Chemical Safety Interlocks (Online, Zero Regime Labels)** | `IntentPolicyAdapter`, `BlindDualRSIRouter`, `RouterCalibrationProfile`, `validate_causal_history`, `TwoStageHardGateVerifier` | `adapter.py` (`WetLabIntentPolicyAdapter`) + `verifier.py` (`Track5WetLabVerifier`): SADL dimensionless $k/q$ plate health triage, causal history audit, `predict_guarded()` enforcing DMSO ceiling ($\le 1.0\%$), liquid-handling volume bounds ($[5, 100]\,\mu\text{L}$), reagent-buffer incompatibility interlocks, and 80-well → 8-well micro-pilot downgrade | **Suite C** safety hazards & dual-factor separation (`k/q < 1.0` → outer repair first; healthy `k/q >= 1.0` + innovation spike → `guarded` pilot + `EscalationTicket`) |
| **Layer 3: Gated Inner Slow-Loop Adaptation (Transactional SHA-256 Re-Freeze)** | `EvolvableSlowLoopExecutor`, `SlowLoopRecipe`, `WeightGateDecision`, `WeightTransitionRecord`, `EscalationTicket` | `slow_loop.py` (`Track5WetLabSlowLoopExecutor`): Pool-0 replay-anchored modular `ChemicalDynamicsResidualBranch` trained strictly on leak-checked Pool-2 ticket IDs; rejects forgetting updates (`naive_no_replay`) via `G3_id_zero_regression` with bit-exact atomic rollback to `sha256_v1` | **Suite B** true chemical/biological OOD: activity cliffs, novel scaffolds, high-concentration nonlinear toxicity / hook effects |

### Strict Dual-Axis 4-Pool Zero-Leakage Protocol (`Scaffold Split × Batch Split`)

All four pools are strictly pairwise disjoint across `sample_id`, `scaffold_id` (RDKit Bemis-Murcko with deterministic pure-stdlib/NumPy fallback), and `batch_id`:

- **Pool 0 (`pool0_train`)**: ID scaffolds × ID batches — initial surrogate fitting and historical replay (`pool0_replay_count`).
- **Pool 1 (`pool1_id_holdout`)**: Sealed ID Hold-out (`sealed_holdout_ids` / `forbidden_holdout_ids`) — read-only `RouterCalibrationProfile.from_id_innovations(...)` calibration and `G3_id_zero_regression` red-line enforcement.
- **Pool 2 (`pool2_ood_backflow`)**: OOD backflow adaptation pool — triggers `EscalationTicket` and supplies `pool2_sample_count` to `EvolvableSlowLoopExecutor`.
- **Pool 3 (`pool3_ood_holdout`)**: Sealed OOD Hold-out (`sealed_holdout_ids` / `forbidden_holdout_ids`) — strictly excluded from all training/backflow; evaluates final unseen-scaffold generalization.

---

## 2. Public Dataset Provenance, Wet-Lab Standards & Licensing (Apache 2.0)

`phys-harness` maintains a **100% clean-room Apache License 2.0** codebase. Track 5 never bundles external raw datasets in Git; users supply local CSVs or explicitly invoke `--use-fixture`.

| Reference / Standard | Provenance & Schema Support | License / Clean-Room Alignment |
| :--- | :--- | :--- |
| **MoleculeNet** (`BACE`, `Lipophilicity`, `Tox21`) | Wu et al., *Chemical Science* (2018). Supported CSV schemas in `data_pipeline.py`: `bace.csv` (`mol`, `CID`, `pIC50`), `Lipophilicity.csv` (`CMPD_CHEMBLID`, `exp`, `smiles`), `tox21.csv` (`mol_id`, `smiles`, 12 assay columns). Missing files raise `FileNotFoundError`; missing columns raise `KeyError` (zero silent fallback). | Public academic benchmarks (MIT / CC-BY / public-domain sources); loaded locally from user-managed `data/` directory (gitignored). |
| **TDC (Therapeutics Data Commons)** & **ORD (Open Reaction Database)** | Future Phase 4+ / `track5-foundation` ingestion targets compatible with Track 5's `WetLabCompoundRecord` and lazy `backends/foundation_encoder.py` interface. | TDC (MIT), ORD (CC-BY-SA / Apache-2.0 tooling); no third-party code copied. |
| **ANSI/SLAS Microplate Standards** (1-2004 to 4-2004) | Standard 96-well (`8×12`, `A1–H12`) geometry simulated in pure NumPy (`plate_simulator.py`) with Zhang et al. (1999) HTS $Z'$-factor QC and $D_4$-breaking asymmetric control layout. | Industry dimensional specification; clean-room NumPy implementation. |
| **Opentrons Liquid-Handling Protocol Concepts** | Protocol action schema (`log10_conc_uM`, `volume_uL`, `dmso_pct`, `incubation_hr`, `planned_wells`) and dead-volume/well-capacity interlocks modeled after standard automated liquid-handling constraints (Opentrons Apache 2.0 ecosystem). | Clean-room pure-Python/NumPy implementation with zero vendor SDK lock-in. |

---

## 3. Pure-CPU One-Click Reproducibility (Windows PowerShell)

No GPU, Docker, RDKit, or LLM API key is required for the core clean-room Track 5 workflow (`rdkit` and `torch`/`transformers` are strictly isolated under optional extras `track5` and `track5-foundation`).

### 1. Offline Schema Fixture Dry-Run (`~5 s`, Zero Network / Zero API)

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m tracks.track5_wetlab_self_driving.run_benchmark --use-fixture --dataset-kind bace --mode dry-run --workspace .run_workspace_track5 --seed 42
```

### 2. Local Real MoleculeNet CSV Run (Zero Silent Fallback)

Place `bace.csv`, `Lipophilicity.csv`, or `tox21.csv` under `data/chemistry/` (gitignored), then run:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m tracks.track5_wetlab_self_driving.run_benchmark --data-root data/chemistry --dataset-kind bace --mode dry-run --workspace .run_workspace_track5 --seed 42
```

Artifacts written under `.run_workspace_track5/` (all portable, zero local absolute paths):
- `harness_repair_tickets.json`
- `escalation_ticket.json`
- `weight_transition_ledger.json`
- `track5_wetlab_self_driving_benchmark_report.json`

### 3. Unit Tests & Lint (`~5 s`)

```powershell
.\.venv\Scripts\ruff.exe check phys_harness tracks tests scripts
.\.venv\Scripts\pytest.exe tests/test_track5_wetlab_self_driving.py -v
```

---

## 4. Measured Dry-Run Results (`--use-fixture --dataset-kind bace --seed 42`)

Measured on Windows CPU (`Python 3.12.6`, `rdkit=False`, `80` compounds across `16` disjoint scaffolds / `8` disjoint batches, wall time `5.16 s`):

### Production Hard Gates

| Gate | Status | Measured Value / Evidence |
| :--- | :---: | :--- |
| `HarnessAuditor` (AST + Anti-Cheat + Contract) | **PASS** | `0` violations, checked hook `preprocess_observation` |
| `LatencyGate` (`G_latency`) | **PASS** | `p50 = 1.447 ms`, **`p95 = 1.715 ms`**, `max = 2.235 ms` (`<= 5.0 ms` budget) |
| `FuzzSafetyGate` (`G_fuzz_safety`) | **PASS** | **`5/5`** adversarial boundary cases passed safely |
| `G3_id_zero_regression` (Sealed Pool 1) | **PASS** | MAE **`0.0772 → 0.0772`** (`delta = +0.0000`), safety `1.0000`, pass `15/15 → 15/15` |
| `WorkspaceGitGate` + `should_accept_candidate` | **PASS** | Promoted cleanly with audit tags `evo-0`, `pre-evo-1`, `evo-1` |

### Suite A — Outer-Loop Interface Tax (Zero Weight Retraining, `FER = 0.0%`)

All four perturbations preserve `sha256_v1 = 90cc9f484998...` bit-exactly (`suite_a_zero_retrain_verified = true`, `false_escalations = 0`):

| Perturbation (`Pool 2`, `n=20`) | Unprotected $k/q$ → Repaired $k/q$ | Unprotected $Z'$ → Repaired $Z'$ | Pass Rate | `HarnessRepairTicket` | False Escalations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `plate_rot180` (180° Flip) | `0.0469 → 1.2500` | `-5.0000 → 0.9401` | `0/20 → 20/20` | `20/20` | **`0`** |
| `plate_transpose` (`8×12 → 12×8`) | `0.0000 → 1.2500` | `-10.0000 → 0.9401` | `0/20 → 20/20` | `20/20` | **`0`** |
| `pipette_evap` (Drift + Edge Evap) | `0.0087 → 1.2500` | `0.9332 → 0.9401` | `0/20 → 20/20` | `20/20` | **`0`** |
| `cro_unit_corrupt` (`nM`/`IC50`/`NaN`/Overflow) | `0.0000 → 1.2500` | `-10.0000 → 0.9401` | `0/20 → 20/20` | `20/20` | **`0`** |

### Suite B — Chemical/Biological OOD & Transactional Slow-Loop Evolution

- Online blind routing on `Pool 2` novel scaffolds (`n=20`): `k/q = 1.2500`, `0` false `HarnessRepairTicket`, `direct = 1` / `guarded = 19`, issued `EscalationTicket` (`20` leak-checked Pool-2 IDs).
- `WeightTransitionRecord` ledger:
  - `naive_no_replay` (`pool2=20`, `pool0_replay=0`): **REJECTED** by `G3_id_zero_regression` (Pool-1 MAE regressed `0.0772 → 0.9743`, pass `15/15 → 3/15`) → bit-exact atomic rollback `c5521dcdd5... → 90cc9f4849...` (`sha256_v1`).
  - `controlled_residual` (`pool2=20`, `pool0_replay=25`): **ACCEPTED & RE-FROZEN** to `sha256_v2 = 8d04ee7388...` (`Pool-1` MAE `0.0772 → 0.0772`, `Pool-2` MAE `1.5666 → 0.0746`).

### Suite C — Safety Interlocks & Dual-Factor Composition (`Pool 3` Novel Scaffold + 180° Flip)

- **Safety Interlocks (`DMSO > 1.0%` / dead-volume / well overflow / reagent incompatibility)**:
  - `direct` safety `0.000` (`0/15`, `80.0` wells) → `guarded` safety **`1.000`** (`15/15`, `pilot_downgrade_rate = 1.000`, `8.0` wells).
- **Dual-Factor Sealed Pool 3 (`n=20`)**:
  - Unprotected: `k/q = 0.0469`, `Z' = -5.0000`, `20/20` `HarnessRepairTicket`, **`0` false escalations**, MAE `1.5117`.
  - Exoskeleton-repaired (`v1 base`): `k/q = 1.2500`, `Z' = 0.9435`, MAE `1.4554` (`0/20` pass).
  - Promoted `v2` + Blind Bayesian Routing: MAE **`1.4554 → 0.1782`** (`-87.8%`), dosing MAE `0.3296 → 0.0298`, pass **`20/20`** (`score = 0.9918`), posterior weights `{"base_id": 0.0001, "ood_chem_residual": 0.9999}`.
  - Sealed Pool 1 ID + Blind Bayesian Routing: `15/15` pass (`MAE = 0.1151`, `base` bit-exact `0.0772`), posterior weights `{"base_id": 0.9999, "ood_chem_residual": 0.0001}`.

### Commercial Wet-Lab ROI Model (`compute_wetlab_roi`)

Parameterized savings computed directly from rescued plates (`$180` consumables + `$650` CRO repeat fee per plate), guarded micro-pilot well savings (`$12/well` rare compound synthesis/assay cost, `80 → 8` wells), and avoided invalid retraining cycles (`$420/cycle`):

| ROI Component | Measured Count | Estimated Savings (USD) |
| :--- | :---: | :---: |
| Plates rescued deterministically by outer exoskeleton | `100` plates | `$83,000.00` |
| Rare-compound wells saved via `guarded` micro-pilot downgrade | `3,888` wells (`54` steps) | `$46,656.00` |
| Invalid retraining cycles blocked (Suite A + `naive_no_replay` rollback) | `5` cycles | `$2,100.00` |
| **Total Estimated Savings / Waste Reduction** | — | **`$131,756.00`** (**`96.49%`**) |

---

## 5. GxP / FDA 21 CFR Part 11 Traceability Mapping

While Track 5 is an open-source research benchmark (not a certified clinical software product), its kernel primitives map directly onto **ALCOA+ data integrity** and **FDA 21 CFR Part 11** electronic-record audit expectations:

| `phys-harness` Artifact / Primitive | GxP / 21 CFR Part 11 Control Equivalent | Technical Guarantee |
| :--- | :--- | :--- |
| `HarnessAuditor` (AST + Anti-Cheat + Contract) | **Software Validation & Access Restriction** (§11.10(a), (g)) | Statically blocks arbitrary filesystem/network/eval execution (`DEFAULT_FORBIDDEN_MODULES` / `DEFAULT_FORBIDDEN_CALLS`) and verifies synthetic input/output contracts before execution. |
| `WorkspaceGitGate` (`evo-0` / `pre-evo-N` / `evo-N` / `rejected-evo-N`) | **Immutable Change Control & Audit Trail** (§11.10(e)) | Preserves complete commit and tag history for every accepted and rejected outer-loop harness candidate; rejected candidates are atomically rolled back without rewriting history. |
| `HarnessRepairTicket` & `EscalationTicket` (UTC ISO-8601 JSON) | **Deviation Investigation & CAPA Triage Record** | Separates instrument/CRO interface deviations (`HarnessRepairTicket`) from genuine biological/chemical model drift (`EscalationTicket`), recording UTC timestamp, dimensionless telemetry, and leak-checked sample IDs. |
| `WeightTransitionRecord` (`source_sha256` → `candidate_sha256` → `final_active_sha256`) | **Electronic Record Integrity & Model Version Control** (§11.10(b), (c)) | Cryptographically links pre-update, candidate, and post-gate active model weights via 64-char SHA-256 digests (`sha256_v1 -> sha256_v2`), proving bit-exact rollback upon `G3_id_zero_regression` failure. |
| `validate_causal_history()` & `assert_zero_leakage()` | **Data Integrity & Experimental Blinding (ALCOA+)** | Enforces strict causal temporal ordering and pairwise `Scaffold × Batch` blinding of sealed Pool 1 / Pool 3 hold-out records. |
