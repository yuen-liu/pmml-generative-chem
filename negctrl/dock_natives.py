"""Positive control: dock each pocket's own crystallographic reference ligand into all six pockets.

Registered in notes/negctrl_prereg.md as a gate, not a descriptive extra. The native ligands
belong to their pockets, so they should show the largest intended-vs-mismatched gap in the
experiment. If they do not, the docking setup is wrong rather than the model unconditioned, and
no null result about DrugFlow may be read from the matrix.

Identical protocol to dock.py: same box rule, same seed, same scoring.
"""
import csv
from pathlib import Path

from rdkit import Chem, RDLogger

from dock import TESTDIR, DOCKDIR, load_pockets, run_gnina

RDLogger.DisableLog("rdApp.*")

OUT = DOCKDIR / "natives.csv"


def main():
    pockets = load_pockets()
    outdir = DOCKDIR / "_natives"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for source, sp in pockets.items():
        lig_path = TESTDIR / sp["ref_ligand"]
        mol = Chem.MolFromMolFile(str(lig_path))
        n_heavy = mol.GetNumHeavyAtoms()
        for target, tp in pockets.items():
            out_sdf = outdir / f"{source}__{target}.sdf"
            if not Path(str(out_sdf) + ".done").exists():
                rc, err = run_gnina(TESTDIR / tp["receptor"], TESTDIR / tp["ref_ligand"],
                                    lig_path, out_sdf, cpu=4)
                if rc != 0:
                    print(f"FAIL {source}->{target}: {err[-300:]}")
                    continue
                Path(str(out_sdf) + ".done").write_text("ok\n")
            best = None
            for pose in Chem.SDMolSupplier(str(out_sdf), sanitize=False):
                if pose is None or not pose.HasProp("minimizedAffinity"):
                    continue
                aff = float(pose.GetProp("minimizedAffinity"))
                best = aff if best is None else min(best, aff)
            rows.append({
                "source": source, "target": target, "heavy_atoms": n_heavy,
                "vina_score": best,
                "vina_efficiency": best / n_heavy if best is not None else None,
                "intended": source == target,
            })
            print(f"  {source} -> {target}: eff={rows[-1]['vina_efficiency']}", flush=True)

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
