"""Positive control: dock each pocket's own crystallographic reference ligand into all six pockets.

Registered in notes/negctrl_prereg.md as a gate, not a descriptive extra. The native ligands
belong to their pockets, so they should show the largest intended-vs-mismatched gap in the
experiment. If they do not, the docking setup is wrong rather than the model unconditioned, and
no null result about DrugFlow may be read from the matrix.

**Replicated over seeds.** The first pass ran one gnina process per cell, i.e. one docking run
per (ligand, pocket) pair with no within-cell variance. gnina's search is a stochastic
Monte-Carlo procedure, so run-to-run spread on a single ligand is of the same order as the
effect being measured and a single-run inversion in one cell carries no information. Each cell is
therefore docked under `--seeds` independent seeds, and per-cell mean and spread are reported.

**Run at both exhaustiveness settings.** Insufficient search is *biased*, not merely noisy: it
systematically returns worse poses by an amount that depends on receptor size and burial, which
is exactly the shape of artefact that could create or mask a matched-vs-mismatched gap. So the
control is run twice:

  - **exhaustiveness 8** -- gnina's default, the setting the 6x6 matrix itself uses. This arm is
    the real gate: it tests the protocol as specified.
  - **exhaustiveness 32** -- measures how much search bias the default carries.

A control run only at 32 would not be comparable to the matrix it gates. Outputs, pose
directories and `.done` markers are keyed by exhaustiveness, so the two arms never share work
and neither silently reuses the other's poses.

Ligand geometry and box are otherwise identical to dock.py: same autobox rule from the
*receiving* pocket's reference ligand, same `--cnn_scoring none`, same best-pose-per-run rule.

    python dock_natives.py --seeds 10 --exhaustiveness 8  --jobs 44   # the gate
    python dock_natives.py --seeds 10 --exhaustiveness 32 --jobs 44   # search-bias arm
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, pstdev

from rdkit import Chem, RDLogger

from dock import TESTDIR, DOCKDIR, load_pockets, run_gnina

RDLogger.DisableLog("rdApp.*")

def out_csv(exh):
    return DOCKDIR / f"natives_replicated_exh{exh:02d}.csv"


def out_dir(exh):
    """Pose directory, keyed by exhaustiveness: the two arms must not share .done markers."""
    return DOCKDIR / f"_natives_rep_exh{exh:02d}"


def best_affinity(sdf):
    """Lowest minimizedAffinity over the poses gnina wrote, or None if it placed nothing."""
    best = None
    for pose in Chem.SDMolSupplier(str(sdf), sanitize=False):
        if pose is None or not pose.HasProp("minimizedAffinity"):
            continue
        aff = float(pose.GetProp("minimizedAffinity"))
        best = aff if best is None else min(best, aff)
    return best


def dock_one(task):
    """One (source, target, seed) docking run. Checkpointed by a .done marker."""
    source, target, seed, lig_path, receptor, ref_ligand, exhaustiveness = task
    out_sdf = out_dir(exhaustiveness) / f"{source}__{target}__seed{seed:02d}.sdf"
    done = Path(str(out_sdf) + ".done")
    if not done.exists():
        rc, err = run_gnina(receptor, ref_ligand, lig_path, out_sdf,
                            cpu=1, seed=seed, exhaustiveness=exhaustiveness)
        if rc != 0 or not out_sdf.exists():
            return (source, target, seed, None, f"rc={rc} {err[-300:]}")
        done.write_text("ok\n")
    return (source, target, seed, best_affinity(out_sdf), "ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10,
                    help="independent gnina seeds per cell (seeds 0..S-1)")
    ap.add_argument("--exhaustiveness", type=int, default=8,
                    help="gnina --exhaustiveness; recorded in the output and in every path. "
                         "8 is the matrix default and the real gate; 32 measures search bias")
    ap.add_argument("--jobs", type=int, default=44)
    args = ap.parse_args()

    pockets = load_pockets()
    exh = args.exhaustiveness
    OUT = out_csv(exh)
    out_dir(exh).mkdir(parents=True, exist_ok=True)

    heavy = {}
    tasks = []
    for source, sp in pockets.items():
        lig_path = TESTDIR / sp["ref_ligand"]
        mol = Chem.MolFromMolFile(str(lig_path))
        heavy[source] = mol.GetNumHeavyAtoms()
        for target, tp in pockets.items():
            for seed in range(args.seeds):
                tasks.append((source, target, seed, lig_path,
                              TESTDIR / tp["receptor"], TESTDIR / tp["ref_ligand"], exh))

    print(f"{len(tasks)} runs ({len(pockets)}x{len(pockets)} cells x {args.seeds} seeds) "
          f"at exhaustiveness {exh} on {args.jobs} workers -> {OUT}", flush=True)

    results = {}
    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(dock_one, t) for t in tasks]
        for n, fut in enumerate(as_completed(futs), 1):
            source, target, seed, aff, msg = fut.result()
            if aff is None:
                failures.append((source, target, seed, msg))
                print(f"  FAIL {source}->{target} seed{seed}: {msg}", flush=True)
            else:
                results[(source, target, seed)] = aff
            if n % 30 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} runs", flush=True)

    rows = []
    for (source, target, seed), aff in sorted(results.items()):
        rows.append({
            "source": source, "target": target, "seed": seed,
            "exhaustiveness": exh,
            "heavy_atoms": heavy[source],
            "vina_score": aff,
            "vina_efficiency": aff / heavy[source],
            "intended": source == target,
        })
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {OUT}")
    if failures:
        print(f"{len(failures)} runs failed and are absent from the CSV")

    # Per-cell mean +/- spread, so the gate is read against replication, not a single run.
    names = sorted(pockets)
    print(f"\nper-cell vina efficiency, mean +/- sd over {args.seeds} seeds "
          f"(exhaustiveness {exh}):")
    for source in names:
        cells = []
        for target in names:
            vals = [results[(source, target, s)] / heavy[source]
                    for s in range(args.seeds) if (source, target, s) in results]
            if not vals:
                cells.append(f"{target}: n/a")
                continue
            star = "*" if source == target else " "
            cells.append(f"{target}{star} {mean(vals):+.3f}+/-{pstdev(vals):.3f}")
        print(f"  {source}: " + "  ".join(cells))


if __name__ == "__main__":
    main()
