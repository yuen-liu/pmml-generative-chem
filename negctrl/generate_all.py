"""Generate N molecules for each of the six pockets, one DrugFlow run per pocket.

Idempotent: a pocket whose output SDF already holds at least N records is skipped, so an
interrupted run resumes. Settings are the registered ones (seed 0, model-sampled molecule size,
default sampling); batch size is a compute detail only.
"""
import argparse
import subprocess
from pathlib import Path

from rdkit import Chem, RDLogger

from dock import TESTDIR, GENDIR, load_pockets

RDLogger.DisableLog("rdApp.*")

REPO = Path("/home/bridget/drugflow/repo")
CKPT = REPO / "checkpoints" / "drugflow.ckpt"
DATADIR = Path("/home/bridget/drugflow/data/extracted/processed_crossdocked")
SEED = 0


def count_records(path):
    if not path.exists():
        return 0
    return sum(1 for _ in Chem.SDMolSupplier(str(path), sanitize=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=100)
    args = ap.parse_args()

    GENDIR.mkdir(parents=True, exist_ok=True)
    for pdb_id, p in load_pockets().items():
        out = GENDIR / f"{pdb_id}.sdf"
        have = count_records(out)
        if have >= args.n_samples:
            print(f"[{pdb_id}] {have} molecules already present, skipping", flush=True)
            continue
        if have:
            print(f"[{pdb_id}] only {have} records, regenerating from scratch", flush=True)
            out.unlink()
        print(f"[{pdb_id}] generating {args.n_samples}...", flush=True)
        cmd = [
            "python", "src/generate.py",
            "--protein", str(TESTDIR / p["receptor"]),
            "--ref_ligand", str(TESTDIR / p["ref_ligand"]),
            "--checkpoint", str(CKPT),
            "--datadir", str(DATADIR),
            "--output", str(out),
            "--n_samples", str(args.n_samples),
            "--batch_size", str(args.batch_size),
            "--seed", str(SEED),
        ]
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode != 0:
            raise SystemExit(f"generation failed for {pdb_id}")
        print(f"[{pdb_id}] wrote {count_records(out)} molecules", flush=True)


if __name__ == "__main__":
    main()
