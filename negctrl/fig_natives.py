"""Poster figure for the native positive control: the between-receptor offset vs the
diagonal specificity effect, on one shared axis.

Both quantities come from the SAME post-hoc additive fit in analyze_natives.py,
    score(i,j) = mu + receptor(i) + ligand(j) + delta * 1[i=j],
so they are in the same units (Vina efficiency, kcal/mol per heavy atom) and are directly
comparable on one axis. That comparability is the whole point of the figure: the spread of
receptor main effects is several times the diagonal term that is supposed to carry pocket
specificity.

The additive fit is declared post-hoc in the prereg. The figure is a description of the
control's geometry, not the registered gate -- the gate's numbers live in
dock/natives_analysis.txt.

    python fig_natives.py [--arm 8|32]
"""
import argparse
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from analyze_natives import additive_fit, boot_ci, load_arm
from dock import DOCKDIR

HERE = DOCKDIR
POCKETS = ["14gs", "1umd", "3kc1", "4g3d", "4tos", "5w2g"]

# Categorical slots 1 and 2 of the validated reference palette (light mode).
C_RECEPTOR = "#257de0"
C_DIAGONAL = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#d8d8d8"
SURFACE = "#ffffff"


def delta_ci(eff, pockets, n_boot=2000, seed=0):
    """CI for delta, resampling pockets as units (row and column together), as in the analysis."""
    import random
    rng = random.Random(seed)
    k = len(pockets)
    out = []
    for _ in range(n_boot):
        pick = [pockets[rng.randrange(k)] for _ in range(k)]
        sub = {}
        for a, s in enumerate(pick):
            for b, t in enumerate(pick):
                sub[(f"r{a}", f"c{b}")] = mean(eff[(s, t)])
        # relabel so the diagonal of the resampled layout is the own-pocket cell
        names = [f"r{a}" for a in range(k)]
        cells = {(f"r{a}", f"c{b}"): sub[(f"r{a}", f"c{b}")] for a in range(k) for b in range(k)}
        out.append(_delta_only(cells, names))
    out.sort()
    return out[int(0.025 * n_boot)], out[int(0.975 * n_boot)]


def _delta_only(cells, names):
    lig = {s: 0.0 for s in names}
    rec = {f"c{i}": 0.0 for i in range(len(names))}
    cols = list(rec)
    mu, delta = mean(cells.values()), 0.0
    for _ in range(40):   # alternating projection converges in a few sweeps
        resid = {k: cells[k] - mu - lig[k[0]] - rec[k[1]]
                 - (delta if k[0][1:] == k[1][1:] else 0.0) for k in cells}
        mu += mean(resid.values())
        resid = {k: cells[k] - mu - rec[k[1]] - (delta if k[0][1:] == k[1][1:] else 0.0)
                 for k in cells}
        for s in names:
            lig[s] = mean([resid[(s, c)] for c in cols])
        resid = {k: cells[k] - mu - lig[k[0]] - (delta if k[0][1:] == k[1][1:] else 0.0)
                 for k in cells}
        for c in cols:
            rec[c] = mean([cells[(s, c)] - mu - lig[s]
                           - (delta if s[1:] == c[1:] else 0.0) for s in names])
        delta = mean([cells[(f"r{i}", f"c{i}")] - mu - lig[f"r{i}"] - rec[f"c{i}"]
                      for i in range(len(names))])
    return delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=int, default=8, choices=(8, 32))
    args = ap.parse_args()

    eff = load_arm(args.arm)
    if eff is None:
        raise SystemExit(f"no arm {args.arm}; run dock_natives.py first")

    mu, lig, rec, delta = additive_fit(eff, POCKETS)
    lo, hi = delta_ci(eff, POCKETS)

    order = sorted(POCKETS, key=lambda p: rec[p])          # strongest site first
    rec_vals = [rec[p] for p in order]
    spread = max(rec_vals) - min(rec_vals)
    ratio = spread / abs(delta)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    y_rec = list(range(len(order), 0, -1))                 # 6..1
    y_delta = -0.9

    # Reference band: the diagonal effect's magnitude, laid over the receptor rows so the
    # reader can see the whole specificity effect fits inside a fraction of the offset spread.
    ax.axvspan(delta, 0, color=C_DIAGONAL, alpha=0.10, lw=0, zorder=0)
    ax.axvline(0, color=TEXT_SECONDARY, lw=1.0, zorder=1)

    # Receptor main effects: stem from zero + dot.
    for y, p in zip(y_rec, order):
        ax.plot([0, rec[p]], [y, y], color=C_RECEPTOR, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([rec[p]], [y], "o", ms=9, color=C_RECEPTOR, mec=SURFACE, mew=2, zorder=3)
        off = 10 if rec[p] >= 0 else -10
        ax.annotate(f"{rec[p]:+.3f}", (rec[p], y), xytext=(off, 0),
                    textcoords="offset points",
                    ha="left" if rec[p] >= 0 else "right", va="center",
                    fontsize=8.5, color=TEXT_SECONDARY)

    # Diagonal specificity effect with its CI.
    ax.plot([lo, hi], [y_delta, y_delta], color=C_DIAGONAL, lw=2,
            solid_capstyle="round", zorder=2)
    for b in (lo, hi):
        ax.plot([b, b], [y_delta - 0.16, y_delta + 0.16], color=C_DIAGONAL, lw=2, zorder=2)
    ax.plot([delta], [y_delta], "o", ms=10, color=C_DIAGONAL, mec=SURFACE, mew=2, zorder=3)
    ax.annotate(f"{delta:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]", (hi, y_delta),
                xytext=(10, 0), textcoords="offset points", ha="left", va="center",
                fontsize=8.5, color=TEXT_SECONDARY)

    ax.set_yticks(y_rec + [y_delta])
    ax.set_yticklabels(order + ["specificity\n($\\delta$, diagonal)"], fontsize=10)
    for t, p in zip(ax.get_yticklabels(), order + [None]):
        t.set_color(TEXT_PRIMARY)
    ax.get_yticklabels()[-1].set_color(TEXT_PRIMARY)

    ax.axhline(0.05, color=GRID, lw=1, zorder=1)

    ax.set_xlabel("effect on Vina efficiency  (kcal mol$^{-1}$ per heavy atom)",
                  fontsize=10, color=TEXT_PRIMARY)
    ax.xaxis.set_major_locator(MultipleLocator(0.02))
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    ax.set_title("The receptor a ligand is docked into moves the score more than\n"
                 "docking it into the pocket it belongs to",
                 fontsize=12.5, color=TEXT_PRIMARY, loc="left", pad=12)

    ax.annotate(
        f"receptor offsets span {spread:.3f} — {ratio:.1f}× the diagonal effect "
        f"({abs(delta):.3f}, shaded)\n"
        f"native ligands, 6×6 pockets, 10 seeds per cell, exhaustiveness {args.arm}; "
        f"additive fit, declared post-hoc",
        xy=(0.0, -0.30), xycoords="axes fraction", fontsize=8.5,
        color=TEXT_SECONDARY, va="top")

    ax.set_xlim(min(min(rec_vals), lo) - 0.022, max(rec_vals) + 0.030)
    ax.set_ylim(-1.9, len(order) + 0.8)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        out = HERE / f"fig_natives_offset_vs_diagonal_exh{args.arm:02d}.{ext}"
        fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print(f"wrote {out}")
    print(f"\nreceptor offsets (ranked): "
          + ", ".join(f"{p} {rec[p]:+.4f}" for p in order))
    print(f"spread {spread:.4f}   delta {delta:+.4f} [{lo:+.4f}, {hi:+.4f}]   ratio {ratio:.2f}")


if __name__ == "__main__":
    main()
