"""Pre-finetuning diversity baseline for the 1,800 already-generated negative-control molecules.

Pure RDKit over the SDFs in ~/drugflow/runs/negctrl/gen/ (300 molecules per pocket, six
pockets). No docking, no GPU, no generation. This is the reference line future RL /
finetuning runs are compared against, so the definitions are fixed here:

  validity    - fraction of SDF records RDKit parses AND sanitizes
  unique      - distinct canonical SMILES / valid molecules
  scaffolds   - distinct Bemis-Murcko scaffolds (SMILES of the BM scaffold) / valid
  diversity   - mean pairwise Tanimoto DISTANCE (1 - similarity), Morgan r=2, 2048 bits,
                over all valid molecules in the scope
  heavy atoms - distribution over valid molecules

The pooled row is all 1,800 at once, so its pairwise term includes cross-pocket pairs and is
the number to beat for "does finetuning collapse diversity"; per-pocket rows are within-pocket.
"""
import csv
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import BulkTanimotoSimilarity

RDLogger.DisableLog("rdApp.*")

GEN = Path.home() / "drugflow/runs/negctrl/gen"
OUT = Path.home() / "pmml-generative-chem/poster_assets/baseline/diversity_baseline.csv"
GEN_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

FIELDS = [
    "scope", "n_records", "n_valid", "validity_frac", "n_unique_smiles", "unique_frac",
    "n_scaffolds", "scaffold_frac", "mean_pairwise_tanimoto_dist", "sd_pairwise_tanimoto_dist",
    "n_pairs", "ha_mean", "ha_sd", "ha_min", "ha_p25", "ha_median", "ha_p75", "ha_max",
]


def load(path):
    """Return (n_records, [mol]). Records RDKit cannot sanitize come back as None and are
    counted as invalid rather than silently dropped."""
    supplier = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False)
    mols = list(supplier)
    return len(mols), [m for m in mols if m is not None]


def pairwise_distance(mols):
    """Mean and sd of 1 - Tanimoto over every unordered pair, via bulk similarity row by row."""
    fps = [GEN_FP.GetFingerprint(m) for m in mols]
    total = 0.0
    total_sq = 0.0
    n_pairs = 0
    for i in range(1, len(fps)):
        sims = np.asarray(BulkTanimotoSimilarity(fps[i], fps[:i]))
        d = 1.0 - sims
        total += d.sum()
        total_sq += (d * d).sum()
        n_pairs += d.size
    if n_pairs == 0:
        return float("nan"), float("nan"), 0
    mean = total / n_pairs
    var = max(total_sq / n_pairs - mean * mean, 0.0)
    return mean, var**0.5, n_pairs


def summarize(scope, n_records, mols):
    smiles = [Chem.MolToSmiles(m) for m in mols]
    scaffolds = set()
    for m in mols:
        try:
            scaffolds.add(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)))
        except Exception:
            pass
    ha = np.array([m.GetNumHeavyAtoms() for m in mols], dtype=float)
    mean_d, sd_d, n_pairs = pairwise_distance(mols)
    n_valid = len(mols)
    return {
        "scope": scope,
        "n_records": n_records,
        "n_valid": n_valid,
        "validity_frac": round(n_valid / n_records, 4) if n_records else float("nan"),
        "n_unique_smiles": len(set(smiles)),
        "unique_frac": round(len(set(smiles)) / n_valid, 4) if n_valid else float("nan"),
        "n_scaffolds": len(scaffolds),
        "scaffold_frac": round(len(scaffolds) / n_valid, 4) if n_valid else float("nan"),
        "mean_pairwise_tanimoto_dist": round(mean_d, 4),
        "sd_pairwise_tanimoto_dist": round(sd_d, 4),
        "n_pairs": n_pairs,
        "ha_mean": round(float(ha.mean()), 2),
        "ha_sd": round(float(ha.std(ddof=1)), 2),
        "ha_min": int(ha.min()),
        "ha_p25": round(float(np.percentile(ha, 25)), 1),
        "ha_median": round(float(np.median(ha)), 1),
        "ha_p75": round(float(np.percentile(ha, 75)), 1),
        "ha_max": int(ha.max()),
    }


def main():
    rows = []
    pooled_mols = []
    pooled_records = 0
    for path in sorted(GEN.glob("*.sdf")):
        n_records, mols = load(path)
        pooled_records += n_records
        pooled_mols.extend(mols)
        rows.append(summarize(path.stem, n_records, mols))
    rows.append(summarize("POOLED", pooled_records, pooled_mols))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"{GEN}  ->  {OUT}\n")
    head = (f"{'pocket':8} {'recs':>5} {'valid':>6} {'val%':>6} {'uniq':>5} {'uniq%':>6} "
            f"{'scaf':>5} {'scaf%':>6} {'meanTd':>7} {'sdTd':>6} "
            f"{'HA mean':>8} {'HA sd':>6} {'HA min-max':>11} {'HA med':>7}")
    print(head)
    print("-" * len(head))
    for r in rows:
        if r["scope"] == "POOLED":
            print("-" * len(head))
        print(f"{r['scope']:8} {r['n_records']:5d} {r['n_valid']:6d} "
              f"{r['validity_frac'] * 100:5.1f}% {r['n_unique_smiles']:5d} "
              f"{r['unique_frac'] * 100:5.1f}% {r['n_scaffolds']:5d} "
              f"{r['scaffold_frac'] * 100:5.1f}% {r['mean_pairwise_tanimoto_dist']:7.4f} "
              f"{r['sd_pairwise_tanimoto_dist']:6.4f} {r['ha_mean']:8.2f} {r['ha_sd']:6.2f} "
              f"{str(r['ha_min']) + '-' + str(r['ha_max']):>11} {r['ha_median']:7.1f}")


if __name__ == "__main__":
    main()
