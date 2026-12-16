"""Dock generated molecules into pocket receptors with gnina, in parallel, with checkpointing.

Protocol fixed in notes/negctrl_prereg.md: every cell of the source x target matrix is docked
identically, including the diagonal -- molecules get no credit for arriving pre-posed in their
intended pocket. Box is auto-set from the *receiving* pocket's reference ligand.

Work is split into shards of molecules. Each shard writes its own output SDF plus a .done
marker, so an interrupted run resumes without redoing finished shards. Nothing is overwritten.

Run with the `drugflow` env and LD_LIBRARY_PATH=$CONDA_PREFIX/lib.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
POCKETS_CSV = HERE / "pockets.csv"
TESTDIR = Path("/home/bridget/drugflow/data/extracted/processed_crossdocked/test")
GENDIR = Path("/home/bridget/drugflow/runs/negctrl/gen")
DOCKDIR = Path("/home/bridget/drugflow/runs/negctrl/dock")

AUTOBOX_ADD = 4
SEED = 0
CNN_SCORING = "none"      # primary metric is the Vina term; CNN rescoring is pure cost


def load_pockets():
    with open(POCKETS_CSV) as fh:
        return {r["pdb_id"]: r for r in csv.DictReader(fh)}


def read_molecules(path):
    """Read generated molecules without sanitising; keep index so ids are stable."""
    out = []
    for i, mol in enumerate(Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)):
        if mol is None:
            out.append((i, None))
            continue
        mol.SetProp("_Name", f"mol{i:04d}")
        out.append((i, mol))
    return out


def write_shard(mols, path):
    w = Chem.SDWriter(str(path))
    w.SetKekulize(False)   # some generated molecules cannot be kekulized; keep them, let
                           # gnina decide, and count any it rejects as a docking failure
    n = 0
    for _, m in mols:
        if m is None:
            continue
        try:
            w.write(m)
            n += 1
        except Exception:
            pass
    w.close()
    return n


def run_gnina(receptor, ref_ligand, ligands_sdf, out_sdf, cpu=1,
              seed=SEED, exhaustiveness=None, autobox_add=AUTOBOX_ADD):
    """One gnina invocation.

    `seed` and `exhaustiveness` are explicit because gnina's Monte-Carlo search is stochastic:
    a single run on a single ligand carries run-to-run spread, so the native positive control
    replicates over seeds (see dock_natives.py). Defaults reproduce the matrix protocol exactly
    -- seed 0, gnina's own default exhaustiveness -- so dock.py is unaffected.
    """
    cmd = [
        "gnina",
        "-r", str(receptor),
        "-l", str(ligands_sdf),
        "--autobox_ligand", str(ref_ligand),
        "--autobox_add", str(autobox_add),
        "--seed", str(seed),
        "--cnn_scoring", CNN_SCORING,
        "--cpu", str(cpu),
        "-o", str(out_sdf),
    ]
    if exhaustiveness is not None:
        cmd += ["--exhaustiveness", str(exhaustiveness)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode, res.stderr[-2000:]


def dock_shard(task):
    """One shard = one gnina process. Returns (key, ok, message)."""
    source, target, shard_idx, shard_path, out_sdf, receptor, ref_ligand = task
    done = Path(str(out_sdf) + ".done")
    if done.exists():
        return (source, target, shard_idx, True, "cached")
    rc, err = run_gnina(receptor, ref_ligand, shard_path, out_sdf)
    if rc != 0 or not Path(out_sdf).exists():
        return (source, target, shard_idx, False, f"rc={rc} {err[-300:]}")
    done.write_text("ok\n")
    return (source, target, shard_idx, True, "docked")


def build_tasks(sources, targets, pockets, shard_size, shard_dir, n_molecules=None):
    tasks = []
    for source in sources:
        gen = GENDIR / f"{source}.sdf"
        if not gen.exists():
            raise SystemExit(f"missing generated molecules: {gen}")
        mols = read_molecules(gen)
        if n_molecules is not None:
            mols = mols[:n_molecules]   # first n in generation order; no selection on score
        shard_dir.mkdir(parents=True, exist_ok=True)
        shards = []
        for s in range(0, len(mols), shard_size):
            chunk = mols[s:s + shard_size]
            sp = shard_dir / f"{source}_shard{s // shard_size:03d}.sdf"
            if not sp.exists():
                write_shard(chunk, sp)
            shards.append((s // shard_size, sp))
        for target in targets:
            p = pockets[target]
            outdir = DOCKDIR / f"{source}__{target}"
            outdir.mkdir(parents=True, exist_ok=True)
            for idx, sp in shards:
                tasks.append((
                    source, target, idx, sp,
                    outdir / f"shard{idx:03d}.sdf",
                    TESTDIR / p["receptor"],
                    TESTDIR / p["ref_ligand"],
                ))
    return tasks


def collect(sources, targets, out_csv, n_molecules=None):
    """Parse docked poses into one tidy row per (source, target, molecule): best affinity."""
    rows = []
    for source in sources:
        heavy = {}
        gen_mols = read_molecules(GENDIR / f"{source}.sdf")
        if n_molecules is not None:
            gen_mols = gen_mols[:n_molecules]
        for i, m in gen_mols:
            heavy[f"mol{i:04d}"] = m.GetNumHeavyAtoms() if m is not None else None
        for target in targets:
            outdir = DOCKDIR / f"{source}__{target}"
            best = {}
            for sdf in sorted(outdir.glob("shard*.sdf")):
                if not Path(str(sdf) + ".done").exists():
                    continue
                for pose in Chem.SDMolSupplier(str(sdf), sanitize=False, removeHs=False):
                    if pose is None or not pose.HasProp("minimizedAffinity"):
                        continue
                    name = pose.GetProp("_Name")
                    aff = float(pose.GetProp("minimizedAffinity"))
                    if name not in best or aff < best[name]:
                        best[name] = aff
            for name, n_heavy in heavy.items():
                aff = best.get(name)
                rows.append({
                    "source": source,
                    "target": target,
                    "mol": name,
                    "heavy_atoms": n_heavy,
                    "vina_score": aff,
                    "vina_efficiency": (aff / n_heavy) if (aff is not None and n_heavy) else None,
                    "docked": aff is not None,
                })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["docked"] for r in rows)
    print(f"collected {len(rows)} rows ({ok} docked, {len(rows) - ok} failed) -> {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=44)
    ap.add_argument("--shard-size", type=int, default=25)
    ap.add_argument("--out-csv", type=Path, default=DOCKDIR / "docking_results.csv")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--n-molecules", type=int, default=None,
                    help="dock only the first N generated molecules per source pocket "
                         "(generation order, no selection on score); default: all")
    args = ap.parse_args()

    pockets = load_pockets()
    for p in args.sources + args.targets:
        if p not in pockets:
            raise SystemExit(f"unknown pocket {p}; known: {sorted(pockets)}")

    if not args.collect_only:
        shard_dir = DOCKDIR / "_shards"
        tasks = build_tasks(args.sources, args.targets, pockets, args.shard_size, shard_dir,
                            n_molecules=args.n_molecules)
        todo = [t for t in tasks if not Path(str(t[4]) + ".done").exists()]
        print(f"{len(tasks)} shards total, {len(tasks) - len(todo)} already done, "
              f"{len(todo)} to run on {args.jobs} workers", flush=True)
        failures = []
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(dock_shard, t): t for t in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                source, target, idx, ok, msg = fut.result()
                if not ok:
                    failures.append((source, target, idx, msg))
                    print(f"  FAIL {source}->{target} shard{idx}: {msg}", flush=True)
                if n % 20 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)} shards", flush=True)
        if failures:
            print(f"{len(failures)} shard failures", file=sys.stderr)

    collect(args.sources, args.targets, args.out_csv, n_molecules=args.n_molecules)


if __name__ == "__main__":
    main()
