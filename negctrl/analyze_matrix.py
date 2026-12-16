"""Registered by-target analysis of the 6x6 generated-molecule matrix.

Primary view (notes/negctrl_prereg.md, and Amendment 3): for each target pocket T, compare the
300 molecules generated FOR T against the 1,500 generated for the other five, all docked INTO T.
The receptor, box and scoring function are fixed within a column, so receptor-strength offsets
cancel from the contrast exactly.

Two levels of uncertainty, deliberately different:
  - within a target column, molecules are the unit -> bootstrap over molecules;
  - the pooled gap across the six targets is bootstrapped OVER TARGETS, n = 6, as in the native
    control. Pooling molecules across columns would treat 10,800 correlated docking runs as
    independent and give a vacuous CI.
"""
import csv
import statistics as st
from pathlib import Path

import numpy as np

CSV = Path("/home/bridget/drugflow/runs/negctrl/dock/docking_results.csv")
B = 10000
RNG = np.random.default_rng(0)


def load():
    cells = {}
    failed = 0
    with open(CSV) as fh:
        for r in csv.DictReader(fh):
            if r["docked"].lower() not in ("true", "1"):
                failed += 1
                continue
            cells.setdefault((r["source"], r["target"]), []).append(float(r["vina_efficiency"]))
    return cells, failed


def boot_diff(matched, mismatched):
    """Bootstrap the matched-minus-mismatched difference over molecules, within one column."""
    m, f = np.asarray(matched), np.asarray(mismatched)
    d = RNG.integers(0, len(m), (B, len(m))), RNG.integers(0, len(f), (B, len(f)))
    reps = m[d[0]].mean(axis=1) - f[d[1]].mean(axis=1)
    return np.percentile(reps, [2.5, 97.5])


def main():
    cells, failed = load()
    pockets = sorted({t for _, t in cells})
    print(f"{CSV}\n{sum(len(v) for v in cells.values())} docked rows, {failed} failed\n")

    print("BY-TARGET (registered primary view): receptor fixed within each row of this table")
    print(f"{'target':8} {'matched':>9} {'mismatched':>11} {'gap':>9}  {'95% CI (molecules)':>22}"
          f"  {'n_match':>8} {'n_mis':>6}")
    gaps = {}
    for t in pockets:
        matched = cells[(t, t)]
        mismatched = [v for s in pockets if s != t for v in cells[(s, t)]]
        gap = st.mean(matched) - st.mean(mismatched)
        gaps[t] = gap
        lo, hi = boot_diff(matched, mismatched)
        print(f"{t:8} {st.mean(matched):+9.4f} {st.mean(mismatched):+11.4f} {gap:+9.4f}"
              f"  [{lo:+.4f}, {hi:+.4f}]  {len(matched):8d} {len(mismatched):6d}")

    g = np.array([gaps[t] for t in pockets])
    pooled = g.mean()
    reps = g[RNG.integers(0, 6, (B, 6))].mean(axis=1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    neg = int((g < 0).sum())
    own = st.mean([st.mean(cells[(t, t)]) for t in pockets])

    print(f"\npooled gap {pooled:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (bootstrap over 6 targets)")
    print(f"negative in {neg}/6 targets")
    print(f"|gap| as % of mean own-pocket efficiency: {abs(pooled) / abs(own) * 100:.1f}%")
    print("registered thresholds: >=5% supported, 2-5% ambiguous, <2% null; "
          "direction requires >=5/6")


if __name__ == "__main__":
    main()
