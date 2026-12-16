"""POST-HOC SENSITIVITY — the by-target matrix gap on RDKit-valid molecules only.

NOT the registered primary. The registered primary is negctrl/analyze_matrix.py, unchanged and
committed; this script imports its loader and its bootstrap (same B, same seed) and differs only
by dropping docking rows whose molecule fails RDKit sanitisation.

Why it exists: negctrl/dock.py reads the generated SDFs with sanitize=False (dock.py:44), so the
docking path accepted every record RDKit's sanitising reader rejects. About a sixth of the docked
ligands are therefore chemically dubious. This asks whether the registered null survives dropping
them. It is declared post-hoc and decides nothing.

Molecule ids are stable: dock.py names the i-th SDF record mol{i:04d} whether or not it
sanitises, so the valid set is the set of indices a sanitising supplier returns non-None.
"""
import csv
import statistics as st
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from analyze_matrix import B, CSV, boot_diff, load

RDLogger.DisableLog("rdApp.*")

GEN = Path.home() / "drugflow/runs/negctrl/gen"
OUTDIR = Path.home() / "pmml-generative-chem/poster_assets/baseline"
RNG = np.random.default_rng(0)   # same seed as the registered script


def valid_ids():
    """{pocket: {molNNNN, ...}} for records that parse AND sanitise."""
    out = {}
    for path in sorted(GEN.glob("*.sdf")):
        ids = set()
        n = 0
        for i, mol in enumerate(Chem.SDMolSupplier(str(path), sanitize=True, removeHs=False)):
            n += 1
            if mol is not None:
                ids.add(f"mol{i:04d}")
        out[path.stem] = (ids, n)
    return out


def load_filtered(keep):
    """Same cells as analyze_matrix.load, but only rows whose SOURCE molecule sanitises."""
    cells = {}
    dropped = 0
    with open(CSV) as fh:
        for r in csv.DictReader(fh):
            if r["docked"].lower() not in ("true", "1"):
                continue
            if r["mol"] not in keep[r["source"]][0]:
                dropped += 1
                continue
            cells.setdefault((r["source"], r["target"]), []).append(float(r["vina_efficiency"]))
    return cells, dropped


def by_target(cells, pockets):
    gaps = {}
    cis = {}
    ns = {}
    for t in pockets:
        matched = cells[(t, t)]
        mismatched = [v for s in pockets if s != t for v in cells[(s, t)]]
        gaps[t] = st.mean(matched) - st.mean(mismatched)
        cis[t] = boot_diff(matched, mismatched)
        ns[t] = (len(matched), len(mismatched))
    return gaps, cis, ns


def pooled(gaps, pockets):
    g = np.array([gaps[t] for t in pockets])
    reps = g[RNG.integers(0, len(g), (B, len(g)))].mean(axis=1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return g.mean(), lo, hi, int((g < 0).sum())


def main():
    keep = valid_ids()
    pockets = sorted(keep)

    unf, _ = load()
    filt, dropped = load_filtered(keep)

    g_unf, _, _ = by_target(unf, pockets)
    g_filt, ci_filt, n_filt = by_target(filt, pockets)

    p_unf = pooled(g_unf, pockets)
    p_filt = pooled(g_filt, pockets)

    ha = {}
    for t in pockets:
        vals = [float(r["heavy_atoms"]) for r in csv.DictReader(open(CSV))
                if r["source"] == t and r["mol"] in keep[t][0]]
        ha[t] = st.mean(vals) if vals else float("nan")

    print("POST-HOC SENSITIVITY — RDKit-valid molecules only")
    print("Registered primary (negctrl/analyze_matrix.py) is unchanged and remains the "
          "reported result.\n")
    print(f"docked rows: {sum(len(v) for v in unf.values())} unfiltered, "
          f"{sum(len(v) for v in filt.values())} valid-only ({dropped} dropped)\n")

    print("VALIDITY OF THE GENERATED SETS (records that parse and sanitise)")
    print(f"{'pocket':8} {'records':>8} {'valid':>6} {'invalid':>8} {'valid%':>7}")
    for t in pockets:
        ids, n = keep[t]
        print(f"{t:8} {n:8d} {len(ids):6d} {n - len(ids):8d} {len(ids) / n * 100:6.1f}%")
    tot_n = sum(n for _, n in keep.values())
    tot_v = sum(len(i) for i, _ in keep.values())
    print(f"{'TOTAL':8} {tot_n:8d} {tot_v:6d} {tot_n - tot_v:8d} {tot_v / tot_n * 100:6.1f}%\n")

    head = (f"{'target':8} {'gap (reg)':>10} {'gap (valid)':>12} {'delta':>8}  "
            f"{'95% CI valid (molecules)':>26} {'n_match':>8} {'mean HA':>8}")
    print("BY-TARGET GAP, SIDE BY SIDE")
    print(head)
    print("-" * len(head))
    for t in pockets:
        lo, hi = ci_filt[t]
        print(f"{t:8} {g_unf[t]:+10.4f} {g_filt[t]:+12.4f} {g_filt[t] - g_unf[t]:+8.4f}"
              f"  [{lo:+.4f}, {hi:+.4f}]{'':>7} {n_filt[t][0]:8d} {ha[t]:8.1f}")

    for label, (m, lo, hi, neg) in (("registered", p_unf), ("valid-only", p_filt)):
        print(f"\npooled gap ({label}) {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"(bootstrap over 6 targets);  negative in {neg}/6")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / "matrix_gap_valid_only.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "gap_registered", "gap_valid_only", "delta", "ci_lo_valid",
                    "ci_hi_valid", "n_matched_valid", "n_mismatched_valid", "mean_heavy_atoms",
                    "n_records", "n_valid"])
        for t in pockets:
            lo, hi = ci_filt[t]
            w.writerow([t, round(g_unf[t], 4), round(g_filt[t], 4),
                        round(g_filt[t] - g_unf[t], 4), round(lo, 4), round(hi, 4),
                        n_filt[t][0], n_filt[t][1], round(ha[t], 1),
                        keep[t][1], len(keep[t][0])])
        w.writerow(["POOLED", round(p_unf[0], 4), round(p_filt[0], 4),
                    round(p_filt[0] - p_unf[0], 4), round(p_filt[1], 4), round(p_filt[2], 4),
                    "", "", "", tot_n, tot_v])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
