"""The experiment: run three samplers against the exact pi and record every metric.

Two entry points, both reproducible from the config alone:

  run_single  -- one configuration per sampler, metrics at every checkpoint
  run_sweep   -- the budgeted sweep: six configurations per sampler, the reported one
                 selected BY MEAN REWARD, never by TV or coverage (notes/toy_prereg.md)

Outputs, written to results/:
  metrics.csv       per sampler, per configuration, per checkpoint
  ess.csv           SMC's normalised ESS per annealing step
  selection.csv     every configuration's final metrics and which one was selected
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR, load_config
from .metrics import iid_tv_floor, mean_reward, mode_coverage, plugin_tv, total_variation
from .samplers.gfn import gfn_from_config
from .samplers.rl import rl_from_config
from .samplers.smc import smc_from_config
from .target import cached_target

FACTORIES = {"rl": rl_from_config, "gfn": gfn_from_config, "smc": smc_from_config}
PARAMETRIC = {"rl", "gfn"}

METRIC_FIELDS = [
    "sampler",
    "config_label",
    "config_value",
    "seed",
    "step",
    "exact_tv",
    "plugin_tv",
    "plugin_tv_se",
    "mode_coverage",
    "mean_reward",
    "covered_modes",
    "ess",
]


def evaluate(sampler, target, cfg, rng, *, bootstrap: bool) -> dict:
    """Every metric for one sampler at one checkpoint, against the exact pi."""
    q = sampler.dist()
    n = cfg["metrics"]["tv_eval_samples"]
    samples = sampler.sample(n)
    tv_hat, tv_se = plugin_tv(
        samples,
        target.pi,
        n_bootstrap=cfg["metrics"]["bootstrap_resamples"] if bootstrap else 0,
        rng=rng,
    )
    threshold = cfg["metrics"]["coverage_mass_threshold"]
    mass = target.basin_mass(q)
    return {
        "exact_tv": total_variation(q, target.pi),
        "plugin_tv": tv_hat,
        "plugin_tv_se": tv_se,
        "mode_coverage": mode_coverage(q, target.basins, threshold),
        "mean_reward": mean_reward(q, target.rewards),
        "covered_modes": int((mass >= threshold).sum()),
        "ess": getattr(sampler, "ess", float("nan")),
    }


def run_one(
    name, target, cfg, overrides, *, label, value, seed, checkpoints=True, bootstrap=True
):
    """Fit one sampler at one seed, evaluating at every checkpoint. Returns (rows, sampler)."""
    run_cfg = {**cfg, "run": {**cfg["run"], "seed": seed}}
    sampler = FACTORIES[name](target.space, target, run_cfg, overrides)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    every = cfg["run"]["checkpoint_every"]

    def record(step, s):
        if not checkpoints and step != cfg["run"]["train_steps"]:
            return
        if step % every and step != cfg["run"]["train_steps"]:
            return
        row = {
            "sampler": name,
            "config_label": label,
            "config_value": value,
            "seed": seed,
            "step": step,
        }
        row.update(evaluate(s, target, cfg, rng, bootstrap=bootstrap))
        rows.append(row)

    sampler.fit(cfg["run"]["train_steps"], record)
    if not rows or rows[-1]["step"] != cfg["run"]["train_steps"]:
        row = {
            "sampler": name,
            "config_label": label,
            "config_value": value,
            "seed": seed,
            "step": cfg["run"]["train_steps"],
        }
        row.update(evaluate(sampler, target, cfg, rng, bootstrap=bootstrap))
        rows.append(row)
    return rows, sampler


def run_sweep(cfg: dict, results_dir: Path | None = None) -> dict:
    """The budgeted comparison. Six configurations per sampler, selected by mean reward."""
    results_dir = results_dir or RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    target = cached_target(cfg, results_dir)

    grids = {
        "rl": ("learning_rate", cfg["sweep"]["rl_learning_rates"]),
        "gfn": ("learning_rate", cfg["sweep"]["gfn_learning_rates"]),
        "smc": ("ess_threshold", cfg["sweep"]["smc_ess_thresholds"]),
    }
    budget = {len(values) for _, values in grids.values()}
    assert len(budget) == 1, f"samplers must share one budget, got {budget}"

    seeds = [cfg["run"]["seed"] + i for i in range(cfg["run"]["n_seeds"])]
    all_rows: list[dict] = []
    selected: dict[str, dict] = {}
    ess_rows: list[dict] = []
    final_step = cfg["run"]["train_steps"]

    for name, (label, values) in grids.items():
        per_value: dict[float, list[dict]] = {}
        for value in values:
            t0 = time.time()
            finals = []
            for seed in seeds:
                rows, sampler = run_one(
                    name, target, cfg, {label: value}, label=label, value=value, seed=seed
                )
                all_rows.extend(rows)
                finals.append(rows[-1])
                if name == "smc":
                    ess_rows.extend(
                        {
                            "sampler": name,
                            "config_value": value,
                            "seed": seed,
                            "step": step,
                            "ess": ess,
                        }
                        for step, ess in sampler.ess_history
                    )
            per_value[value] = finals
            print(
                f"  {name:4s} {label}={value:<7} "
                f"exact_tv={_mean(finals, 'exact_tv'):.4f}+-{_sd(finals, 'exact_tv'):.4f} "
                f"coverage={_mean(finals, 'covered_modes'):.1f}/{cfg['reward']['n_modes']} "
                f"mean_reward={_mean(finals, 'mean_reward'):.4f}+-{_sd(finals, 'mean_reward'):.4f} "
                f"[{time.time() - t0:.1f}s, {len(seeds)} seeds]"
            )
        # SELECTION RULE: mean reward averaged over seeds, never TV or coverage.
        # See notes/toy_prereg.md. Ties are impossible at this precision; if they arose,
        # max() would take the first, which is the smallest grid value.
        best_value = max(per_value, key=lambda v: _mean(per_value[v], "mean_reward"))
        selected[name] = {
            "sampler": name,
            "config_label": label,
            "config_value": best_value,
            "step": final_step,
            **{
                key: _mean(per_value[best_value], key)
                for key in ("exact_tv", "plugin_tv", "mode_coverage", "mean_reward", "covered_modes", "ess")
            },
            **{
                f"{key}_sd": _sd(per_value[best_value], key)
                for key in ("exact_tv", "plugin_tv", "mode_coverage", "mean_reward")
            },
        }
        print(f"  -> {name}: selected {label}={best_value} by mean reward\n")

    _write_csv(results_dir / "metrics.csv", METRIC_FIELDS, all_rows)
    if ess_rows:
        _write_csv(results_dir / "ess.csv", list(ess_rows[0].keys()), ess_rows)
    _write_csv(
        results_dir / "selection.csv",
        METRIC_FIELDS + ["selected"],
        [
            {
                **row,
                "selected": int(row["config_value"] == selected[row["sampler"]]["config_value"]),
            }
            for row in all_rows
            if row["step"] == final_step
        ],
    )

    floor = iid_tv_floor(target.pi, cfg["metrics"]["tv_eval_samples"], rng=np.random.default_rng(0))
    _write_csv(
        results_dir / "reference.csv",
        ["quantity", "value"],
        [
            {"quantity": "pi_mean_reward", "value": target.mean_reward(target.pi)},
            {"quantity": "prior_mean_reward", "value": target.mean_reward(target.prior_probs)},
            {"quantity": "pi_mode_coverage", "value": mode_coverage(
                target.pi, target.basins, cfg["metrics"]["coverage_mass_threshold"])},
            {"quantity": "pi_basin_mass_total", "value": float(target.basin_mass(target.pi).sum())},
            {"quantity": "iid_plugin_tv_floor", "value": floor},
            {"quantity": "log_z", "value": target.log_z},
        ],
    )
    return {"rows": all_rows, "selected": selected, "target": target, "floor": floor}


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def _sd(rows: list[dict], key: str) -> float:
    values = [r[key] for r in rows]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    print(f"toy benchmark: {cfg['_path']}")
    t0 = time.time()
    run_sweep(cfg)
    print(f"done in {time.time() - t0:.1f}s; results in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
