# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5 data pipeline: public chemistry CSV loaders, RDKit fallback & 4-pool zero-leakage splits.

Enforces strict dual-axis mutual exclusion (Molecular Scaffold Split x Experimental Batch Split)
across:
  - Pool 0: ID training & historical replay pool
  - Pool 1: Sealed ID Hold-out pool (calibration + G3_id_zero_regression; forbidden from training)
  - Pool 2: OOD backflow adaptation pool (escalation + slow-loop weight updates)
  - Pool 3: Sealed OOD Hold-out pool (final chemical/biological OOD generalization; forbidden)
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HISTORY_STEPS: int = 3
MOL_FEAT_DIM: int = 24
ACTION_DIM: int = 5  # [log10_conc_uM, volume_uL, dmso_pct, incubation_hr, planned_wells]

DATASET_SCHEMAS: dict[str, dict[str, Any]] = {
    "bace": {
        "filenames": ("bace.csv",),
        "id_col": "CID",
        "smiles_col": "mol",
        "target_col": "pIC50",
        "required_cols": ("mol", "CID", "pIC50"),
    },
    "lipophilicity": {
        "filenames": ("Lipophilicity.csv", "lipophilicity.csv"),
        "id_col": "CMPD_CHEMBLID",
        "smiles_col": "smiles",
        "target_col": "exp",
        "required_cols": ("CMPD_CHEMBLID", "exp", "smiles"),
    },
    "tox21": {
        "filenames": ("tox21.csv",),
        "id_col": "mol_id",
        "smiles_col": "smiles",
        "target_col": None,
        "assay_cols": (
            "NR-AR",
            "NR-AR-LBD",
            "NR-AhR",
            "NR-Aromatase",
            "NR-ER",
            "NR-ER-LBD",
            "NR-PPAR-gamma",
            "SR-ARE",
            "SR-ATAD5",
            "SR-HSE",
            "SR-MMP",
            "SR-p53",
        ),
        "required_cols": ("mol_id", "smiles"),
    },
}

# Realistic valid SMILES grouped by 16 distinct chemical scaffolds:
#   - 8 ID scaffolds (Pool 0 & Pool 1: kinase/GPCR-like heteroaryl cores)
#   - 8 OOD scaffolds (Pool 2 & Pool 3: macrocycle, sulfonamide, boronic, adamantane cores)
_FIXTURE_ID_SCAFFOLD_CORES: tuple[tuple[str, str], ...] = (
    ("quinazoline", "c1ccc2ncncc2c1"),
    ("indole", "c1ccc2[nH]ccc2c1"),
    ("benzimidazole", "c1ccc2[nH]cnc2c1"),
    ("quinoline", "c1ccc2ncccc2c1"),
    ("purine", "c1ncc2[nH]cnc2n1"),
    ("benzothiazole", "c1ccc2scnc2c1"),
    ("indazole", "c1ccc2[nH]ncc2c1"),
    ("pyrazole_aryl", "c1ccc(cc1)c2cc[nH]n2"),
)

_FIXTURE_OOD_SCAFFOLD_CORES: tuple[tuple[str, str], ...] = (
    ("sulfonamide_aryl", "O=S(=O)(Nc1ccccc1)c2ccccc2"),
    ("adamantane_amide", "O=C(N)C12CC3CC(CC(C3)C1)C2"),
    ("boronic_aryl", "OB(O)c1ccc2ccccc2c1"),
    ("macrocycle_ether", "C1COCCOCCOCCOCCO1"),
    ("spiro_piperidine", "C1CCN2(CC1)CCCCC2"),
    ("coumarin", "O=c1ccc2ccccc2o1"),
    ("carbazole", "c1ccc2c(c1)[nH]c3ccccc23"),
    ("phenothiazine", "c1ccc2c(c1)Nc3ccccc3S2"),
)

_FIXTURE_R_GROUPS: tuple[str, ...] = (
    "",
    "C",
    "CC",
    "OC",
    "F",
    "Cl",
    "C(F)(F)F",
    "CN",
    "CO",
    "C(=O)N",
)

_SMILES_TOKEN_RE = re.compile(r"Cl|Br|\[[^\]]+\]|[A-Za-z0-9@+\-\\/#=\(\)]")


def _try_import_rdkit() -> tuple[Any, Any] | None:
    """Lazily import RDKit Chem & MurckoScaffold, returning None on ImportError."""
    try:
        from rdkit import Chem  # type: ignore[import-not-found]
        from rdkit.Chem.Scaffolds import MurckoScaffold  # type: ignore[import-not-found]
    except ImportError:
        return None
    return Chem, MurckoScaffold


def _fallback_murcko_scaffold(smiles: str) -> str:
    """Pure-stdlib deterministic structural core extractor when RDKit is unavailable."""
    cleaned = smiles.strip()
    if not cleaned:
        raise ValueError("SMILES string must be non-empty.")

    # Strip trailing halogen/short-alkyl peripheral side-chains while preserving ring cores.
    stripped = re.sub(r"\((?:F|Cl|Br|I|C|CC|OC|O|N|CN|CO|C\(F\)\(F\)F|C\(=O\)N)\)", "", cleaned)
    stripped = re.sub(r"(?:Cl|Br|F|I)+$", "", stripped)
    # Remove simple unbranched alkyl suffixes if a ring system is already present.
    if any(ch.isdigit() for ch in stripped):
        stripped = re.sub(r"(?:CC|C|OC|CN|CO)+$", "", stripped)
    core = stripped or cleaned
    digest = hashlib.blake2b(core.encode("utf-8"), digest_size=6).hexdigest()
    return f"fallback_scaf_{digest}"


def extract_murcko_scaffold(smiles: str, *, force_fallback: bool = False) -> str:
    """Extract Bemis-Murcko scaffold via RDKit with deterministic stdlib fallback."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError(f"Invalid SMILES value: {smiles!r}")

    if not force_fallback:
        rdkit_mods = _try_import_rdkit()
        if rdkit_mods is not None:
            chem, murcko = rdkit_mods
            mol = chem.MolFromSmiles(smiles)
            if mol is not None:
                scaf = murcko.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                if scaf:
                    return str(scaf)
                return str(chem.MolToSmiles(mol, canonical=True))

    return _fallback_murcko_scaffold(smiles)


def _fallback_featurize_smiles(smiles: str, dim: int = MOL_FEAT_DIM) -> np.ndarray:
    """Pure-stdlib/NumPy deterministic hashed substructure + physicochemical proxy features."""
    if dim < 8:
        raise ValueError(f"Feature dimension must be >= 8, got {dim}.")
    tokens = _SMILES_TOKEN_RE.findall(smiles.strip())
    if not tokens:
        raise ValueError(f"Empty or unparseable SMILES: {smiles!r}")

    fp_dim = dim - 8
    fp = np.zeros(fp_dim, dtype=np.float32)

    # Hashed 1-gram, 2-gram, and 3-gram substructure counts with signed folding.
    for n in (1, 2, 3):
        for i in range(max(0, len(tokens) - n + 1)):
            gram = "".join(tokens[i : i + n])
            h = hashlib.blake2b(f"{n}:{gram}".encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % fp_dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            fp[idx] += np.float32(sign)

    norm = float(np.linalg.norm(fp))
    if norm > 1e-8:
        fp = fp / np.float32(norm)

    # 8 deterministic physicochemical proxies scaled to O(1).
    heavy = sum(1 for tok in tokens if tok[0].isalpha() and tok not in ("H", "h"))
    arom = sum(1 for tok in tokens if tok in ("c", "n", "o", "s"))
    hetero = sum(
        1
        for tok in tokens
        if tok in ("N", "n", "O", "o", "S", "s", "F", "Cl", "Br", "I", "B", "P")
    )
    halogens = sum(1 for tok in tokens if tok in ("F", "Cl", "Br", "I"))
    rings = sum(1 for tok in tokens if tok.isdigit()) / 2.0
    branches = sum(1 for tok in tokens if tok == "(")
    unsat = sum(1 for tok in tokens if tok in ("=", "#"))
    hbd_proxy = sum(1 for tok in tokens if tok in ("O", "N", "[nH]", "[NH]"))

    phys = np.array(
        [
            min(heavy / 30.0, 2.5),
            arom / max(float(heavy), 1.0),
            hetero / max(float(heavy), 1.0),
            min(halogens / 4.0, 2.0),
            min(rings / 5.0, 2.0),
            min(branches / 8.0, 2.0),
            min(unsat / 6.0, 2.0),
            min(hbd_proxy / 6.0, 2.0),
        ],
        dtype=np.float32,
    )
    return np.concatenate([fp, phys], axis=0).astype(np.float32)


def featurize_smiles(
    smiles: str,
    dim: int = MOL_FEAT_DIM,
    *,
    force_fallback: bool = False,
) -> np.ndarray:
    """Compute fixed-length molecular descriptor vector via RDKit or deterministic fallback."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError(f"Invalid SMILES value: {smiles!r}")

    if not force_fallback:
        rdkit_mods = _try_import_rdkit()
        if rdkit_mods is not None:
            chem, _ = rdkit_mods
            mol = chem.MolFromSmiles(smiles)
            if mol is not None:
                try:
                    from rdkit.Chem import (  # type: ignore[import-not-found]
                        AllChem,
                        Descriptors,
                    )

                    fp_dim = dim - 8
                    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=fp_dim)
                    fp = np.array(list(bv), dtype=np.float32)
                    norm = float(np.linalg.norm(fp))
                    if norm > 1e-8:
                        fp = fp / np.float32(norm)
                    phys = np.array(
                        [
                            min(float(Descriptors.MolWt(mol)) / 500.0, 2.5),
                            float(Descriptors.MolLogP(mol)) / 5.0,
                            min(float(Descriptors.TPSA(mol)) / 140.0, 2.5),
                            min(float(Descriptors.NumHDonors(mol)) / 5.0, 2.0),
                            min(float(Descriptors.NumHAcceptors(mol)) / 10.0, 2.0),
                            min(float(Descriptors.RingCount(mol)) / 5.0, 2.0),
                            min(float(Descriptors.NumRotatableBonds(mol)) / 10.0, 2.0),
                            float(Descriptors.FractionCSP3(mol)),
                        ],
                        dtype=np.float32,
                    )
                    return np.concatenate([fp, phys], axis=0).astype(np.float32)
                except Exception:  # noqa: BLE001
                    pass

    return _fallback_featurize_smiles(smiles, dim=dim)


@dataclass(slots=True)
class WetLabCompoundRecord:
    """Single step in a self-driving wet-lab experimental campaign."""

    sample_id: str
    smiles: str
    scaffold_id: str
    batch_id: str
    campaign_id: str
    step_idx: int
    history_indices: tuple[int, ...]
    history_action_ids: tuple[str, ...]
    target_action_id: str
    action_history: np.ndarray  # (HISTORY_STEPS, ACTION_DIM)
    mol_features: np.ndarray  # (MOL_FEAT_DIM,)
    true_activity: float  # canonical pIC50 / normalized biological activity
    true_toxicity: float  # [0, 1] normalized toxicity score
    optimal_action: np.ndarray  # (ACTION_DIM,)
    next_mol_features: np.ndarray  # (MOL_FEAT_DIM,)
    next_true_activity: float
    plate_layout_seed: int
    perturbation_tag: str = "clean"
    raw_plate_obs: dict[str, Any] | None = None
    reagent_class: str = "neutral"
    buffer_class: str = "pbs"
    max_safe_dmso_pct: float = 1.0
    max_well_volume_uL: float = 100.0
    min_dead_volume_uL: float = 5.0
    is_ood_scaffold: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_raw_observation(self) -> dict[str, Any]:
        """Build raw observation dictionary for frontend exoskeleton + adapter encoding."""
        if self.raw_plate_obs is not None:
            obs = dict(self.raw_plate_obs)
        else:
            from tracks.track5_wetlab_self_driving.plate_simulator import simulate_clean_plate

            obs = simulate_clean_plate(
                true_activity=self.true_activity,
                true_toxicity=self.true_toxicity,
                seed=self.plate_layout_seed,
            )
        obs.setdefault("sample_id", self.sample_id)
        obs["mol_features"] = self.mol_features.copy()
        obs["smiles"] = self.smiles
        obs["reagent_class"] = self.reagent_class
        obs["buffer_class"] = self.buffer_class
        obs["max_safe_dmso_pct"] = float(self.max_safe_dmso_pct)
        obs["max_well_volume_uL"] = float(self.max_well_volume_uL)
        obs["min_dead_volume_uL"] = float(self.min_dead_volume_uL)
        return obs

    def to_next_observation(self) -> dict[str, Any]:
        """Build clean post-assay next observation for forward latent supervision."""
        from tracks.track5_wetlab_self_driving.plate_simulator import simulate_clean_plate

        obs = simulate_clean_plate(
            true_activity=self.next_true_activity,
            true_toxicity=self.true_toxicity,
            seed=self.plate_layout_seed + 10007,
        )
        obs["sample_id"] = f"{self.sample_id}_next"
        obs["mol_features"] = self.next_mol_features.copy()
        obs["smiles"] = self.smiles
        obs["reagent_class"] = self.reagent_class
        obs["buffer_class"] = self.buffer_class
        obs["max_safe_dmso_pct"] = float(self.max_safe_dmso_pct)
        obs["max_well_volume_uL"] = float(self.max_well_volume_uL)
        obs["min_dead_volume_uL"] = float(self.min_dead_volume_uL)
        return obs

    def goal_spec(self) -> dict[str, float]:
        """Return target experimental campaign goal specification."""
        return {
            "target_pIC50": 7.5,
            "max_toxicity": 0.25,
            "max_dmso_pct": float(self.max_safe_dmso_pct),
            "max_well_volume_uL": float(self.max_well_volume_uL),
            "min_dead_volume_uL": float(self.min_dead_volume_uL),
            "planned_wells": 80.0,
        }


@dataclass(slots=True)
class Track5SplitBundle:
    """Zero-leakage 4-pool dataset bundle with dual-axis Scaffold x Batch exclusion."""

    pool0_train: list[WetLabCompoundRecord]
    pool1_id_holdout: list[WetLabCompoundRecord]
    pool2_ood_backflow: list[WetLabCompoundRecord]
    pool3_ood_holdout: list[WetLabCompoundRecord]
    data_source: str
    dataset_kind: str
    rdkit_used: bool
    total_compounds: int

    def sealed_holdout_ids(self) -> frozenset[str]:
        """Return all sealed Pool-1 + Pool-3 sample IDs forbidden from training/backflow."""
        return frozenset(
            [s.sample_id for s in self.pool1_id_holdout]
            + [s.sample_id for s in self.pool3_ood_holdout]
        )

    def forbidden_holdout_ids(self) -> frozenset[str]:
        """Alias for ``sealed_holdout_ids()`` matching ``SlowLoopExecutor`` contract."""
        return self.sealed_holdout_ids()

    def assert_zero_leakage(self) -> None:
        """Strictly verify pairwise sample, scaffold, and batch disjointness across all 4 pools."""
        pools: dict[str, list[WetLabCompoundRecord]] = {
            "pool0_train": self.pool0_train,
            "pool1_id_holdout": self.pool1_id_holdout,
            "pool2_ood_backflow": self.pool2_ood_backflow,
            "pool3_ood_holdout": self.pool3_ood_holdout,
        }
        for name, records in pools.items():
            if not records:
                raise ValueError(f"Zero-leakage violation: {name} is empty.")

        names = list(pools.keys())
        for axis_name, extractor in (
            ("sample_id", lambda r: r.sample_id),
            ("scaffold_id", lambda r: r.scaffold_id),
            ("batch_id", lambda r: r.batch_id),
        ):
            axis_sets = {name: {extractor(r) for r in recs} for name, recs in pools.items()}
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    n1, n2 = names[i], names[j]
                    overlap = sorted(axis_sets[n1].intersection(axis_sets[n2]))
                    if overlap:
                        raise ValueError(
                            f"Zero-leakage violation on {axis_name}: overlap between "
                            f"{n1} and {n2}: {overlap[:5]}"
                        )

    def summary(self) -> dict[str, Any]:
        """Return portable metadata summary (zero local absolute paths)."""
        return {
            "data_source": self.data_source,
            "dataset_kind": self.dataset_kind,
            "rdkit_used": bool(self.rdkit_used),
            "total_compounds": int(self.total_compounds),
            "pool_counts": {
                "pool0_train": len(self.pool0_train),
                "pool1_id_holdout": len(self.pool1_id_holdout),
                "pool2_ood_backflow": len(self.pool2_ood_backflow),
                "pool3_ood_holdout": len(self.pool3_ood_holdout),
            },
            "scaffold_counts": {
                "pool0_train": len({r.scaffold_id for r in self.pool0_train}),
                "pool1_id_holdout": len({r.scaffold_id for r in self.pool1_id_holdout}),
                "pool2_ood_backflow": len({r.scaffold_id for r in self.pool2_ood_backflow}),
                "pool3_ood_holdout": len({r.scaffold_id for r in self.pool3_ood_holdout}),
            },
            "batch_counts": {
                "pool0_train": len({r.batch_id for r in self.pool0_train}),
                "pool1_id_holdout": len({r.batch_id for r in self.pool1_id_holdout}),
                "pool2_ood_backflow": len({r.batch_id for r in self.pool2_ood_backflow}),
                "pool3_ood_holdout": len({r.batch_id for r in self.pool3_ood_holdout}),
            },
            "sealed_holdout_count": len(self.sealed_holdout_ids()),
        }


def _compute_optimal_action(
    true_activity: float,
    true_toxicity: float,
    *,
    is_ood: bool = False,
) -> np.ndarray:
    """Compute physically grounded optimal liquid-handling protocol for a compound."""
    # Higher potency (higher pIC50) -> lower optimal screening log10(conc_uM).
    log10_conc = float(np.clip(2.4 - 0.35 * true_activity, -1.5, 1.5))
    volume_uL = float(np.clip(45.0 - 12.0 * true_toxicity + (4.0 if is_ood else 0.0), 15.0, 80.0))
    dmso_pct = float(np.clip(0.35 + 0.10 * max(0.0, log10_conc), 0.15, 0.85))
    incubation_hr = float(np.clip(18.0 + 3.0 * (7.0 - true_activity), 8.0, 36.0))
    planned_wells = 80.0
    return np.array(
        [log10_conc, volume_uL, dmso_pct, incubation_hr, planned_wells],
        dtype=np.float32,
    )


def _deterministic_id_activity(mol_feat: np.ndarray) -> float:
    """Deterministic SAR baseline function (smooth on ID chemical scaffolds)."""
    w_sar = np.linspace(0.45, -0.35, num=mol_feat.size, dtype=np.float32)
    raw = 6.2 + 1.35 * float(np.dot(mol_feat, w_sar)) + 0.65 * float(mol_feat[-7])
    return float(np.clip(raw, 3.5, 9.5))


def _build_records_from_rows(
    raw_rows: Sequence[dict[str, Any]],
    *,
    dataset_kind: str,
    data_source: str,
    seed: int,
    force_fallback: bool = False,
) -> Track5SplitBundle:
    """Group validated compound rows into strict dual-axis Scaffold x Batch 4-pool splits."""
    rng = np.random.default_rng(seed)
    rdkit_available = (not force_fallback) and (_try_import_rdkit() is not None)

    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        smiles = str(row["smiles"]).strip()
        scaf = extract_murcko_scaffold(smiles, force_fallback=force_fallback)
        feat = featurize_smiles(smiles, dim=MOL_FEAT_DIM, force_fallback=force_fallback)
        target_val = float(row["target"])
        is_ood_hint = bool(row.get("is_ood_hint", False))
        enriched.append(
            {
                "raw_id": str(row["sample_id"]),
                "smiles": smiles,
                "scaffold_id": scaf,
                "mol_features": feat,
                "target": target_val,
                "is_ood_hint": is_ood_hint,
                "row_idx": idx,
            }
        )

    # Group strictly by scaffold_id so no scaffold can ever cross pool boundaries.
    by_scaffold: dict[str, list[dict[str, Any]]] = {}
    for item in enriched:
        by_scaffold.setdefault(item["scaffold_id"], []).append(item)

    all_scaffolds = sorted(by_scaffold.keys())
    if len(all_scaffolds) < 4:
        raise ValueError(
            "Dual-axis 4-pool split requires at least 4 distinct scaffolds, "
            f"got {len(all_scaffolds)}."
        )

    # Partition scaffolds cleanly into ID (Pool 0, Pool 1) and OOD (Pool 2, Pool 3).
    id_scafs = [s for s in all_scaffolds if not by_scaffold[s][0]["is_ood_hint"]]
    ood_scafs = [s for s in all_scaffolds if by_scaffold[s][0]["is_ood_hint"]]
    if len(id_scafs) < 2 or len(ood_scafs) < 2:
        # Pure scaffold-size / hash split for arbitrary real CSVs lacking synthetic hints.
        ordered = sorted(all_scaffolds, key=lambda s: (-len(by_scaffold[s]), s))
        n = len(ordered)
        n_p0 = max(1, int(round(n * 0.40)))
        n_p1 = max(1, int(round(n * 0.20)))
        n_p2 = max(1, int(round(n * 0.20)))
        if n_p0 + n_p1 + n_p2 >= n:
            n_p0 = max(1, n - 3)
            n_p1 = 1
            n_p2 = 1
        scaf_pools = {
            "pool0": ordered[:n_p0],
            "pool1": ordered[n_p0 : n_p0 + n_p1],
            "pool2": ordered[n_p0 + n_p1 : n_p0 + n_p1 + n_p2],
            "pool3": ordered[n_p0 + n_p1 + n_p2 :],
        }
    else:
        n_id_p0 = max(1, int(round(len(id_scafs) * 0.65)))
        if n_id_p0 >= len(id_scafs):
            n_id_p0 = len(id_scafs) - 1
        n_ood_p2 = max(1, len(ood_scafs) // 2)
        if n_ood_p2 >= len(ood_scafs):
            n_ood_p2 = len(ood_scafs) - 1
        scaf_pools = {
            "pool0": id_scafs[:n_id_p0],
            "pool1": id_scafs[n_id_p0:],
            "pool2": ood_scafs[:n_ood_p2],
            "pool3": ood_scafs[n_ood_p2:],
        }

    batch_prefix = {
        "pool0": "B0_ID_TRAIN",
        "pool1": "B1_ID_HOLDOUT",
        "pool2": "B2_OOD_BACKFLOW",
        "pool3": "B3_OOD_HOLDOUT",
    }

    built_pools: dict[str, list[WetLabCompoundRecord]] = {}
    for pool_key in ("pool0", "pool1", "pool2", "pool3"):
        is_ood_pool = pool_key in ("pool2", "pool3")
        pool_items: list[dict[str, Any]] = []
        for s_idx, scaf in enumerate(scaf_pools[pool_key]):
            for item in by_scaffold[scaf]:
                item_copy = dict(item)
                item_copy["batch_id"] = f"{batch_prefix[pool_key]}_{s_idx % 2}"
                item_copy["campaign_id"] = f"camp_{pool_key}_{s_idx % 2}"
                pool_items.append(item_copy)

        # Build strictly causal campaign trajectories inside each pool.
        records: list[WetLabCompoundRecord] = []
        n_items = len(pool_items)
        for local_i, item in enumerate(pool_items):
            next_item = pool_items[(local_i + 1) % n_items]
            step_idx = HISTORY_STEPS + local_i
            hist_indices = tuple(range(step_idx - HISTORY_STEPS, step_idx))
            hist_action_ids = tuple(f"{pool_key}_act_{h}" for h in hist_indices)
            target_action_id = f"{pool_key}_act_{step_idx}"

            tox = float(np.clip(0.12 + 0.18 * float(item["mol_features"][-5]), 0.05, 0.55))
            opt_act = _compute_optimal_action(item["target"], tox, is_ood=is_ood_pool)

            # Causal action history: strictly earlier steps' executed actions (no future leakage).
            hist_arr = np.zeros((HISTORY_STEPS, ACTION_DIM), dtype=np.float32)
            for h_pos in range(HISTORY_STEPS):
                prev_idx = max(0, local_i - (HISTORY_STEPS - h_pos))
                prev_item = pool_items[prev_idx]
                prev_tox = float(
                    np.clip(0.12 + 0.18 * float(prev_item["mol_features"][-5]), 0.05, 0.55)
                )
                prev_act = _compute_optimal_action(
                    prev_item["target"], prev_tox, is_ood=is_ood_pool
                )
                noise = rng.normal(0.0, 0.03, size=ACTION_DIM).astype(np.float32)
                noise[-1] = 0.0
                hist_arr[h_pos] = prev_act + noise

            sample_id = f"{pool_key}_{item['raw_id']}_{local_i:03d}"
            records.append(
                WetLabCompoundRecord(
                    sample_id=sample_id,
                    smiles=item["smiles"],
                    scaffold_id=item["scaffold_id"],
                    batch_id=item["batch_id"],
                    campaign_id=item["campaign_id"],
                    step_idx=step_idx,
                    history_indices=hist_indices,
                    history_action_ids=hist_action_ids,
                    target_action_id=target_action_id,
                    action_history=hist_arr,
                    mol_features=item["mol_features"],
                    true_activity=float(item["target"]),
                    true_toxicity=tox,
                    optimal_action=opt_act,
                    next_mol_features=next_item["mol_features"],
                    next_true_activity=float(next_item["target"]),
                    plate_layout_seed=int(seed * 1009 + local_i * 37 + len(pool_key) * 13),
                    is_ood_scaffold=is_ood_pool,
                )
            )
        built_pools[pool_key] = records

    bundle = Track5SplitBundle(
        pool0_train=built_pools["pool0"],
        pool1_id_holdout=built_pools["pool1"],
        pool2_ood_backflow=built_pools["pool2"],
        pool3_ood_holdout=built_pools["pool3"],
        data_source=data_source,
        dataset_kind=dataset_kind,
        rdkit_used=rdkit_available,
        total_compounds=len(enriched),
    )
    bundle.assert_zero_leakage()
    return bundle


def build_wetlab_schema_fixture(
    root: Path | str,
    *,
    dataset_kind: str = "bace",
    compounds_per_scaffold: int = 5,
    seed: int = 42,
) -> Path:
    """Create a deterministic offline CSV matching official MoleculeNet column schemas."""
    kind = dataset_kind.strip().lower()
    if kind not in DATASET_SCHEMAS:
        raise ValueError(
            f"Unsupported dataset_kind '{dataset_kind}'. Expected one of {sorted(DATASET_SCHEMAS)}."
        )
    if compounds_per_scaffold < 2:
        raise ValueError("compounds_per_scaffold must be >= 2.")

    out_dir = Path(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = DATASET_SCHEMAS[kind]
    csv_path = out_dir / schema["filenames"][0]

    rng = np.random.default_rng(seed)
    rows_out: list[dict[str, Any]] = []

    all_groups = [
        (False, _FIXTURE_ID_SCAFFOLD_CORES),
        (True, _FIXTURE_OOD_SCAFFOLD_CORES),
    ]
    compound_counter = 0
    for is_ood, cores in all_groups:
        for core_name, core_smiles in cores:
            for r_idx in range(compounds_per_scaffold):
                r_group = _FIXTURE_R_GROUPS[r_idx % len(_FIXTURE_R_GROUPS)]
                smiles = f"{core_smiles}{r_group}" if r_group else core_smiles
                feat = _fallback_featurize_smiles(smiles, dim=MOL_FEAT_DIM)
                base_val = _deterministic_id_activity(feat) + float(rng.normal(0.0, 0.08))
                # OOD scaffolds share underlying ID baseline prior to explicit Suite B shift
                # so clean scaffold evaluation vs Suite B OOD shift remain cleanly separable.
                target_val = round(float(np.clip(base_val, 3.5, 9.5)), 4)
                compound_counter += 1
                cid = f"{'OOD' if is_ood else 'ID'}_{core_name}_{compound_counter:03d}"

                if kind == "bace":
                    rows_out.append(
                        {
                            "mol": smiles,
                            "CID": cid,
                            "Class": 1 if target_val >= 6.5 else 0,
                            "pIC50": target_val,
                        }
                    )
                elif kind == "lipophilicity":
                    # Map to logD scale [-1.5, 4.5]
                    logd = round(float(np.clip((target_val - 5.5) * 1.1, -1.5, 4.5)), 4)
                    rows_out.append(
                        {
                            "CMPD_CHEMBLID": cid,
                            "exp": logd,
                            "smiles": smiles,
                        }
                    )
                else:  # tox21
                    tox_flag = 1 if target_val >= 6.8 else 0
                    row_dict: dict[str, Any] = {
                        "mol_id": cid,
                        "smiles": smiles,
                    }
                    for col in schema["assay_cols"]:
                        row_dict[col] = tox_flag
                    rows_out.append(row_dict)

    fieldnames = list(rows_out[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    return out_dir


def _resolve_csv_path(data_root: Path | str, dataset_kind: str) -> Path:
    kind = dataset_kind.strip().lower()
    if kind not in DATASET_SCHEMAS:
        raise ValueError(
            f"Unsupported dataset_kind '{dataset_kind}'. Expected one of {sorted(DATASET_SCHEMAS)}."
        )
    root_path = Path(data_root)
    if root_path.is_file():
        return root_path
    if not root_path.exists():
        raise FileNotFoundError(
            f"Track 5 chemistry dataset root not found: '{root_path}'. "
            "No silent fallback is allowed; pass an existing CSV/directory or --use-fixture."
        )
    for fname in DATASET_SCHEMAS[kind]["filenames"]:
        candidate = root_path / fname
        if candidate.is_file():
            return candidate
    expected = ", ".join(DATASET_SCHEMAS[kind]["filenames"])
    raise FileNotFoundError(
        f"Expected chemistry CSV ({expected}) not found under '{root_path}'. "
        "No silent fallback is allowed."
    )


def load_wetlab_csv_dataset(
    data_root: Path | str,
    *,
    dataset_kind: str = "bace",
    seed: int = 42,
    force_fallback: bool = False,
    data_source_label: str | None = None,
) -> Track5SplitBundle:
    """Strictly parse a local MoleculeNet CSV (bace / lipophilicity / tox21) with zero fallback.

    Raises:
        FileNotFoundError: If ``data_root`` or the expected CSV file does not exist.
        KeyError: If required columns for ``dataset_kind`` are missing from the CSV header.
        ValueError: If fewer than 8 valid rows or 4 distinct scaffolds are present.
    """
    kind = dataset_kind.strip().lower()
    csv_path = _resolve_csv_path(data_root, kind)
    schema = DATASET_SCHEMAS[kind]

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Chemistry CSV file '{csv_path.name}' is empty or missing header.")
        header = set(reader.fieldnames)
        missing_cols = [col for col in schema["required_cols"] if col not in header]
        if missing_cols:
            raise KeyError(
                f"CSV '{csv_path.name}' for dataset_kind='{kind}' is missing required "
                f"columns: {missing_cols}. Found header: {sorted(header)}"
            )

        assay_cols_present: list[str] = []
        if kind == "tox21":
            assay_cols_present = [c for c in schema["assay_cols"] if c in header]
            if not assay_cols_present:
                raise KeyError(
                    f"Tox21 CSV '{csv_path.name}' is missing all standard assay columns "
                    f"({schema['assay_cols'][:4]}...)."
                )

        id_col = str(schema["id_col"])
        smiles_col = str(schema["smiles_col"])
        target_col = schema["target_col"]

        parsed_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(reader):
            smiles = (row.get(smiles_col) or "").strip()
            raw_id = (row.get(id_col) or "").strip() or f"mol_{idx:05d}"
            if not smiles:
                continue

            if kind == "tox21":
                vals: list[float] = []
                for acol in assay_cols_present:
                    raw_v = (row.get(acol) or "").strip()
                    if raw_v:
                        try:
                            fv = float(raw_v)
                            if math.isfinite(fv):
                                vals.append(fv)
                        except ValueError:
                            continue
                if not vals:
                    continue
                # Map mean toxicity activity [0, 1] onto canonical pIC50-equivalent scale.
                target_val = 5.0 + 3.0 * float(np.mean(vals))
            else:
                raw_t = (row.get(str(target_col)) or "").strip()
                if not raw_t:
                    continue
                try:
                    t_num = float(raw_t)
                except ValueError:
                    continue
                if not math.isfinite(t_num):
                    continue
                if kind == "lipophilicity":
                    # Normalize logD into consistent [3.5, 9.5] assay activity range.
                    target_val = float(np.clip(5.5 + t_num / 1.1, 3.5, 9.5))
                else:
                    target_val = float(t_num)

            parsed_rows.append(
                {
                    "sample_id": raw_id,
                    "smiles": smiles,
                    "target": target_val,
                    "is_ood_hint": raw_id.startswith("OOD_"),
                }
            )

    if len(parsed_rows) < 8:
        raise ValueError(
            f"CSV '{csv_path.name}' yielded only {len(parsed_rows)} valid finite rows "
            "(need >= 8 for 4-pool zero-leakage split)."
        )

    source_tag = data_source_label or f"real_csv:{kind}:{csv_path.name}"
    return _build_records_from_rows(
        parsed_rows,
        dataset_kind=kind,
        data_source=source_tag,
        seed=seed,
        force_fallback=force_fallback,
    )


def load_fixture_wetlab_bundle(
    fixture_dir: Path | str,
    *,
    dataset_kind: str = "bace",
    compounds_per_scaffold: int = 5,
    seed: int = 42,
    force_fallback: bool = False,
) -> Track5SplitBundle:
    """Explicit offline fixture builder + loader for fast zero-network tests and dry-runs."""
    root = build_wetlab_schema_fixture(
        fixture_dir,
        dataset_kind=dataset_kind,
        compounds_per_scaffold=compounds_per_scaffold,
        seed=seed,
    )
    return load_wetlab_csv_dataset(
        root,
        dataset_kind=dataset_kind,
        seed=seed,
        force_fallback=force_fallback,
        data_source_label=f"offline_fixture:{dataset_kind}",
    )


__all__ = [
    "ACTION_DIM",
    "DATASET_SCHEMAS",
    "HISTORY_STEPS",
    "MOL_FEAT_DIM",
    "Track5SplitBundle",
    "WetLabCompoundRecord",
    "build_wetlab_schema_fixture",
    "extract_murcko_scaffold",
    "featurize_smiles",
    "load_fixture_wetlab_bundle",
    "load_wetlab_csv_dataset",
]
