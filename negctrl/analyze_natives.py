"""Read the native positive control and apply the registered gate.

Reads one or both arms of dock_natives.py (natives_replicated_exh{08,32}.csv) and reports, per
arm: the per-cell mean and seed spread, the per-source intended-minus-mismatched gap, the pooled
gap with a CI bootstrapped over source pockets (effective n = 6, per the prereg -- never the
360 runs), and receptor/ligand marginals, which is where a promiscuous site shows up.

With both arms present it also applies the registered undersearch rule: a gap present at 32 but
absent or inverted at 8 means the matrix protocol is undersearched.

Nothing here decides the gate on the user's behalf -- it prints the quantities the prereg names.

    python analyze_natives.py                 # both arms if present
    python analyze_natives.py --arms 8
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from dock import DOCKDIR

N_BOOT = 10000
BOOT_SEED = 0


def load_arm(exh):
    path = DOCKDIR / f"natives_replicated_exh{exh:02d}.csv"
    if not path.exists():
        return None
    eff = defaultdict(list)
    for r in csv.DictReader(open(path)):
        eff[(r["source"], r["target"])].append(float(r["vina_efficiency"]))
    return eff


def gaps_by_source(eff, pockets):
    """Per-source gap: own-pocket mean minus the mean over the five mismatched pockets.

    Note this is the *by source* view. The prereg's primary view for the generated matrix is by
    target, but the native control has one ligand per source, so by-source is the only view in
    which 'the ligand that belongs here' is held fixed.
    """
    out = {}
    for s in pockets:
        own = mean(eff[(s, s)])
        mism = mean([mean(eff[(s, t)]) for t in pockets if t != s])
        out[s] = (own, mism, own - mism)
    return out


def boot_ci(values, n_boot=N_BOOT, seed=BOOT_SEED):
    """95% CI for the mean, resampling the six source pockets -- effective n = 6."""
    rng = random.Random(seed)
    k = len(values)
    means = sorted(mean([values[rng.randrange(k)] for _ in range(k)]) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def report_arm(exh, eff, pockets):
    n_seeds = len(eff[(pockets[0], pockets[0])])
    print(f"\n{'=' * 78}\nARM: exhaustiveness {exh}"
          f"{'  (THE GATE -- the matrix setting)' if exh == 8 else '  (search-bias reference)'}"
          f"\n{'=' * 78}")
    print(f"{n_seeds} seeds per cell, {len(pockets)}x{len(pockets)} cells\n")

    spreads = [pstdev(v) for v in eff.values()]
    print(f"seed spread across all 36 cells: max sd {max(spreads):.4f}, "
          f"median sd {sorted(spreads)[len(spreads) // 2]:.4f}")

    print("\nper-cell mean vina efficiency (rows = ligand source, cols = receiving pocket; "
          "* = intended):")
    print("            " + "".join(f"{t:>12}" for t in pockets))
    for s in pockets:
        cells = "".join(f"{mean(eff[(s, t)]):>11.3f}{'*' if s == t else ' '}" for t in pockets)
        print(f"  {s:<10}" + cells)

    g = gaps_by_source(eff, pockets)
    print("\nper-source gap (own - mismatched; negative = ligand prefers its own pocket):")
    for s in pockets:
        own, mism, gap = g[s]
        flag = "" if gap < 0 else "   <-- INVERTED"
        print(f"  {s:<6} own {own:+.3f}   mismatched {mism:+.3f}   gap {gap:+.4f}{flag}")

    vals = [g[s][2] for s in pockets]
    lo, hi = boot_ci(vals)
    pooled = mean(vals)
    n_neg = sum(v < 0 for v in vals)
    own_mean = mean([g[s][0] for s in pockets])
    print(f"\n  pooled gap {pooled:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"(bootstrap over {len(vals)} source pockets)")
    print(f"  negative in {n_neg}/6 pockets"
          f"   |gap| as % of mean own-pocket efficiency: {abs(pooled / own_mean) * 100:.1f}%")
    print(f"  registered thresholds: >=5% supported, 2-5% ambiguous, <2% null; "
          f"direction requires >=5/6")

    # Marginals: a site that scores everything alike, or everything well, shows up here. The
    # pockets were filtered on reference-ligand heavy-atom count, not on burial, so a shallow
    # solvent-exposed site scoring all ligands well is a live confound for the diagonal.
    print("\nreceptor marginal (mean over the 5 foreign ligands docked INTO it):")
    for t in pockets:
        foreign = [mean(eff[(s, t)]) for s in pockets if s != t]
        print(f"  {t:<6} {mean(foreign):+.3f}  (spread across ligands {pstdev(foreign):.3f})")
    print("\nligand marginal (mean of one ligand over the 5 foreign pockets):")
    for s in pockets:
        foreign = [mean(eff[(s, t)]) for t in pockets if t != s]
        print(f"  {s:<6} {mean(foreign):+.3f}  (spread across pockets {pstdev(foreign):.3f})")
    return {"pooled": pooled, "ci": (lo, hi), "n_neg": n_neg,
            "pct": abs(pooled / own_mean) * 100, "gaps": vals}


def additive_fit(eff, pockets):
    """POST-HOC. Least-squares fit of score(i,j) = mu + receptor(i) + ligand(j) + delta*1[i=j].

    delta is the specificity term with additive receptor and ligand main effects removed: how
    much better a ligand scores in its own pocket than the row and column strengths alone
    predict. Solved by alternating projection (the design is a two-way layout plus one extra
    column, so this converges in a few sweeps and needs no linear-algebra dependency).

    Declared post-hoc in results/README.md and NOT used to decide the gate.
    """
    cells = {(s, t): mean(eff[(s, t)]) for s in pockets for t in pockets}
    lig = {s: 0.0 for s in pockets}       # ligand (row/source) effects
    rec = {t: 0.0 for t in pockets}       # receptor (column/target) effects
    mu, delta = mean(cells.values()), 0.0
    for _ in range(500):
        resid = {k: cells[k] - mu - lig[k[0]] - rec[k[1]] - (delta if k[0] == k[1] else 0.0)
                 for k in cells}
        mu += mean(resid.values())
        resid = {k: cells[k] - mu - rec[k[1]] - (delta if k[0] == k[1] else 0.0) for k in cells}
        for s in pockets:
            lig[s] = mean([resid[(s, t)] for t in pockets])
        resid = {k: cells[k] - mu - lig[k[0]] - (delta if k[0] == k[1] else 0.0) for k in cells}
        for t in pockets:
            rec[t] = mean([resid[(s, t)] for s in pockets])
        delta = mean([cells[(s, s)] - mu - lig[s] - rec[s] for s in pockets])
    return mu, lig, rec, delta


def delta_ci(eff, pockets, n_boot=N_BOOT, seed=BOOT_SEED):
    """CI for delta, resampling the six pockets as units -- the same n = 6 the prereg uses.

    A pocket is resampled as a unit: its row and its column go together, since dropping a pocket
    removes both its ligand and its receptor from the design.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot // 10):   # the fit is iterative; 1000 resamples is plenty for a CI
        picked = [pockets[rng.randrange(len(pockets))] for _ in pockets]
        uniq = sorted(set(picked))
        if len(uniq) < 3:
            continue
        out.append(additive_fit(eff, uniq)[3])
    out.sort()
    return out[int(0.025 * len(out))], out[int(0.975 * len(out))]


def diagonal_ranks(eff, pockets):
    """POST-HOC. For each receptor, the rank of its own ligand among the six docked into it.

    Rank 1 = the receptor's own ligand scores best of the six. Purely ordinal within a column, so
    it is immune to additive receptor offsets -- a uniformly strong or weak site cannot shift it.

    Declared post-hoc in results/README.md and NOT used to decide the gate.
    """
    ranks = {}
    for t in pockets:
        col = sorted(pockets, key=lambda s: mean(eff[(s, t)]))   # most negative = best = rank 1
        ranks[t] = col.index(t) + 1
    return ranks


def report_posthoc(exh, eff, pockets):
    print(f"\n{'-' * 78}\nPOST-HOC on the same 36 cells, exhaustiveness {exh} "
          f"(declared post-hoc; NOT used to decide the gate)\n{'-' * 78}")

    mu, lig, rec, delta = additive_fit(eff, pockets)
    lo, hi = delta_ci(eff, pockets)
    print("\n1. Additive two-way fit: score(i,j) = mu + receptor(i) + ligand(j) + delta*1[i=j]")
    print(f"   mu {mu:+.4f}")
    print("   receptor effects (negative = generically stronger site):")
    for t in pockets:
        print(f"     {t:<6} {rec[t]:+.4f}")
    print("   ligand effects (negative = generically better binder):")
    for s in pockets:
        print(f"     {s:<6} {lig[s]:+.4f}")
    print(f"\n   delta (specificity, main effects removed) {delta:+.4f}  "
          f"95% CI [{lo:+.4f}, {hi:+.4f}]")
    print("   (resampling pockets as units, row and column together; n = 6)")

    ranks = diagonal_ranks(eff, pockets)
    print("\n2. Diagonal rank: rank of each receptor's OWN ligand among the six docked into it")
    print("   (1 = own ligand scores best; immune to additive receptor offsets)")
    for t in pockets:
        print(f"     {t:<6} rank {ranks[t]} of {len(pockets)}")
    rv = list(ranks.values())
    print(f"\n   mean rank {mean(rv):.2f} of {len(pockets)}  (chance = "
          f"{(len(pockets) + 1) / 2:.1f});  rank 1 in {sum(r == 1 for r in rv)}/{len(pockets)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", type=int, default=[8, 32])
    args = ap.parse_args()

    pockets = sorted({k[0] for k in (load_arm(args.arms[0]) or load_arm(args.arms[-1]) or {})})
    if not pockets:
        raise SystemExit("no arm CSVs found; run dock_natives.py first")

    summary = {}
    for exh in args.arms:
        eff = load_arm(exh)
        if eff is None:
            print(f"\n(arm exhaustiveness {exh}: not run yet)")
            continue
        summary[exh] = report_arm(exh, eff, pockets)
        n_floor = sum(1 for v in summary[exh]["gaps"] if v < -0.005)
        print(f"\n  SENSITIVITY ONLY (the registered rule is the raw count above): with a "
              f"magnitude floor\n  of 0.005, negative in {n_floor}/6 rather than "
              f"{summary[exh]['n_neg']}/6. The 5-of-6 rule as registered\n  counts sign without a "
              f"floor; recorded as a lesson, not amended retroactively.")
        report_posthoc(exh, eff, pockets)

    if 8 in summary and 32 in summary:
        print(f"\n{'=' * 78}\nSEARCH BIAS AND THE UNDERSEARCH RULE\n{'=' * 78}")
        print(f"  pooled gap at exh 8  (gate): {summary[8]['pooled']:+.4f}  "
              f"CI [{summary[8]['ci'][0]:+.4f}, {summary[8]['ci'][1]:+.4f}]  "
              f"{summary[8]['n_neg']}/6 negative")
        print(f"  pooled gap at exh 32       : {summary[32]['pooled']:+.4f}  "
              f"CI [{summary[32]['ci'][0]:+.4f}, {summary[32]['ci'][1]:+.4f}]  "
              f"{summary[32]['n_neg']}/6 negative")
        print("\n  per-source gap, 8 vs 32:")
        for s, g8, g32 in zip(pockets, summary[8]["gaps"], summary[32]["gaps"]):
            print(f"    {s:<6} {g8:+.4f} -> {g32:+.4f}   (delta {g32 - g8:+.4f})")
        print("\n  Registered rule: if the gap is present at 32 but absent or inverted at 8, the")
        print("  matrix protocol is undersearched -- raise matrix exhaustiveness and recost")
        print("  before generating the full 6x6. The matrix is not run at a setting the control")
        print("  could not pass.")


if __name__ == "__main__":
    main()
