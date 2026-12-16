"""The figure: TV and mode coverage against training steps, three samplers.

Left panel is exact TV to pi (enumerated q, no estimator noise), with the plug-in TV of
exact iid draws from pi drawn as the floor that any finite-support estimate faces. Right
panel is the fraction of the K planted modes receiving at least 1% of the sampler's mass,
with pi's own coverage as the ceiling.

Only the configuration selected by mean reward is plotted per sampler; the band is the
spread across seeds. Every configuration is in results/selection.csv.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import FIGURES_DIR, RESULTS_DIR  # noqa: E402

COLOURS = {"rl": "#C44E52", "gfn": "#4C72B0", "smc": "#55A868"}
LABELS = {"rl": "RL (KL-regularized)", "gfn": "GFlowNet (TB)", "smc": "SMC (annealed)"}


def _read_rows(path: Path) -> list[dict]:
    with open(path) as fh:
        return [
            {k: (float(v) if k not in {"sampler", "config_label"} else v) for k, v in row.items()}
            for row in csv.DictReader(fh)
        ]


def make_figure(results_dir: Path | None = None, figures_dir: Path | None = None) -> Path:
    results_dir = results_dir or RESULTS_DIR
    figures_dir = figures_dir or FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_rows(results_dir / "metrics.csv")
    selection = _read_rows(results_dir / "selection.csv")
    reference = {r["quantity"]: float(r["value"]) for r in csv.DictReader(open(results_dir / "reference.csv"))}

    chosen = {r["sampler"]: r["config_value"] for r in selection if r["selected"] == 1.0}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for sampler, value in chosen.items():
        series = [r for r in rows if r["sampler"] == sampler and r["config_value"] == value]
        by_step: dict[float, list[dict]] = defaultdict(list)
        for r in series:
            by_step[r["step"]].append(r)
        steps = np.array(sorted(by_step))
        for ax, key in zip(axes, ("exact_tv", "mode_coverage")):
            mean = np.array([np.mean([r[key] for r in by_step[s]]) for s in steps])
            lo = np.array([np.min([r[key] for r in by_step[s]]) for s in steps])
            hi = np.array([np.max([r[key] for r in by_step[s]]) for s in steps])
            ax.plot(steps, mean, color=COLOURS[sampler], label=LABELS[sampler], lw=1.8)
            ax.fill_between(steps, lo, hi, color=COLOURS[sampler], alpha=0.18, lw=0)

    axes[0].axhline(
        reference["iid_plugin_tv_floor"],
        color="0.45",
        ls=":",
        lw=1.2,
        label="plug-in TV floor (exact iid draws)",
    )
    axes[0].set_ylabel("total variation to exact $\\pi$")
    axes[0].set_ylim(0, 1)
    axes[1].axhline(
        reference["pi_mode_coverage"], color="0.45", ls="--", lw=1.2, label="$\\pi$ itself (ceiling)"
    )
    axes[1].set_ylabel("planted modes covered ($\\geq$ 1% of mass)")
    axes[1].set_ylim(-0.03, 1.08)

    for ax in axes:
        ax.set_xlabel("training / annealing steps")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=8, loc="best", framealpha=0.9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Three samplers against an exactly enumerable $\\pi$ "
        "(|X| = 32768, K = 6 planted modes; band = spread over seeds)",
        fontsize=10,
    )
    # SMC's x-axis is a schedule, not progress: at step t it targets pi_t, which is not pi
    # until gamma reaches 1 at the last step. Its curve must not be read as "behind".
    fig.text(
        0.5,
        -0.035,
        "SMC's horizontal axis is its annealing schedule ($\\gamma$: 0 $\\rightarrow$ 1), not progress toward $\\pi$: "
        "by construction its intermediate targets are $\\pi_t \\neq \\pi$,\nso only its final point is a sample from $\\pi$. "
        "RL and GFlowNet target $\\pi$ at every step. Configuration selected by mean reward, never by TV or coverage.",
        ha="center",
        va="top",
        fontsize=7.5,
        color="0.3",
    )
    fig.tight_layout()
    out = figures_dir / "fig_toy1_tv_coverage.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(make_figure())
