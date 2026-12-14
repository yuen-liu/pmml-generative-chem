"""Select the six CrossDocked test pockets used by the negative control.

Mechanical and deterministic, fixed in notes/negctrl_prereg.md before any score existed:
keep pockets whose reference ligand parses in RDKit with 20-45 heavy atoms, sort by filename
(PDB-code order, unrelated to anything biological), take six evenly spaced indices.

Writes negctrl/pockets.csv. Run with the `drugflow` env and LD_LIBRARY_PATH=$CONDA_PREFIX/lib.
"""
import argparse
import csv
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

MIN_HEAVY, MAX_HEAVY = 20, 45
N_POCKETS = 6
DEFAULT_TESTDIR = Path("/home/bridget/drugflow/data/extracted/processed_crossdocked/test")
OUT = Path(__file__).resolve().parent / "pockets.csv"


def pocket_residues(pdb_path):
    """Count distinct (resname, resseq) pairs among ATOM records."""
    with open(pdb_path) as fh:
        return len({(l[17:20], l[22:27]) for l in fh if l.startswith("ATOM")})


def candidates(testdir):
    rows = []
    for pdb in sorted(testdir.glob("*-pocket10.pdb")):
        if pdb.name.startswith("._"):      # AppleDouble junk shipped in the zip
            continue
        sdfs = list(testdir.glob(pdb.name[:-4] + "_*.sdf"))
        if len(sdfs) != 1:
            continue
        mol = Chem.MolFromMolFile(str(sdfs[0]))
        if mol is None:
            continue
        rows.append({
            "pdb_id": pdb.name[:4],
            "receptor": pdb.name,
            "ref_ligand": sdfs[0].name,
            "ref_heavy_atoms": mol.GetNumHeavyAtoms(),
            "pocket_residues": pocket_residues(pdb),
            "ref_smiles": Chem.MolToSmiles(mol),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testdir", type=Path, default=DEFAULT_TESTDIR)
    args = ap.parse_args()

    allrows = candidates(args.testdir)
    eligible = [r for r in allrows if MIN_HEAVY <= r["ref_heavy_atoms"] <= MAX_HEAVY]
    n = len(eligible)
    if n < N_POCKETS:
        raise SystemExit(f"only {n} eligible pockets, need {N_POCKETS}")
    idx = [round(i * (n - 1) / (N_POCKETS - 1)) for i in range(N_POCKETS)]
    picked = [dict(eligible[i], rank=i) for i in idx]

    print(f"{len(allrows)} parsed pairs, {n} eligible ({MIN_HEAVY}-{MAX_HEAVY} heavy), "
          f"picked indices {idx}")
    for r in picked:
        print(f"  {r['pdb_id']}  heavy={r['ref_heavy_atoms']:3d}  "
              f"pocket_res={r['pocket_residues']:3d}  {r['receptor']}")

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(picked[0]))
        w.writeheader()
        w.writerows(picked)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
