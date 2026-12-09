# robustness_study.py
"""
Monte Carlo robustness study of the lateral MPC.

    python robustness_study.py                 # 100 samples per condition (~10 min on 16 cores)
    python robustness_study.py --samples 300   # tighter confidence intervals
    python robustness_study.py --quick         # CI smoke test (5 samples, 1 scenario)
    python robustness_study.py --save-assets   # copy figures to assets/results/robustness

The controller always uses the nominal vehicle model. Per sample, the plant
gets ±20 % mass/inertia and ±30 % front/rear cornering stiffness, the
controller sees noisy measurements, and steering is delayed by 60-100 ms.

Outputs (default runs/robustness/):
    robustness_report.json       every run + summary statistics
    delay_margin.png             linear spectral radius vs delay
    max_deviation.png            distribution of peak path deviation per condition
    sensitivity.png              peak deviation vs delay and stiffness (no compensation)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.analysis.robustness import (  # noqa: E402
    Condition,
    Scenario,
    UncertaintySpec,
    delay_margin_table,
    draw_samples,
    run_one,
    summarise,
)
from src.factories.controller_factories import build_mpc  # noqa: E402
from src.factories.vehicle_factories import build_vehicle  # noqa: E402
from src.utils.config_loader import load_config  # noqa: E402

LOGGER = logging.getLogger("robustness")

SCENARIOS = [
    Scenario("Long wavy 12 m/s (Mark 2)", "long_wavy_highway", "intermediate", 12.0, "model_2"),
    Scenario("90° junction 12 m/s (Mark 1)", "junction_90", "default", 12.0, "model_1"),
    Scenario("Sine lane change 12 m/s (Mark 1)", "sine_lane_change", "default", 12.0, "model_1"),
]

COMP_STEPS = 4  # the compensator assumes 80 ms; the true delay is 60-100 ms

CONDITIONS = [
    Condition("nominal", params=False, noise=False, delay=False),
    Condition("params + noise", params=True, noise=True, delay=False),
    Condition("params + noise + delay", params=True, noise=True, delay=True),
    Condition("params + noise + delay, compensated", params=True, noise=True, delay=True,
              comp_steps=COMP_STEPS),
]


def lane_margin(cfg) -> float:
    """Lateral room before a wheel crosses the lane line, centred in the lane."""
    viz = cfg.get("viz", {})
    return 0.5 * (float(viz.get("lane_width", 3.5)) - 2.0 * float(viz.get("half_w", 0.8)))


def plot_delay_margin(mpc, out):
    delays = list(range(0, 11))
    ms = [20 * d for d in delays]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, comp, title in ((axes[0], 0, "no delay compensation"),
                            (axes[1], COMP_STEPS, f"compensator assumes {20 * COMP_STEPS} ms")):
        for vx, color in ((8, "C0"), (12, "C1"), (20, "C2"), (30, "C3")):
            nom = delay_margin_table(mpc, [vx], delays, comp)[float(vx)]
            lo = delay_margin_table(mpc, [vx], delays, comp, stiffness_scale=0.7)[float(vx)]
            hi = delay_margin_table(mpc, [vx], delays, comp, stiffness_scale=1.3)[float(vx)]
            ax.plot(ms, nom, "o-", color=color, label=f"vx = {vx} m/s")
            ax.fill_between(ms, np.minimum(lo, hi), np.maximum(lo, hi), color=color, alpha=0.12)
        ax.axhline(1.0, color="r", lw=1)
        ax.axvspan(60, 100, color="gray", alpha=0.12, label="tested delay range")
        ax.set_xlabel("actual steering delay [ms]")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("closed-loop spectral radius ρ")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Linear delay margin (band: cornering stiffness ±30 %)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_distributions(results, margin, out):
    scen = [s.label for s in SCENARIOS if any(r["scenario"] == s.label for r in results)]
    conds = [c.name for c in CONDITIONS]
    fig, axes = plt.subplots(1, len(scen), figsize=(5.2 * len(scen), 4.6), squeeze=False)
    for ax, s in zip(axes[0], scen):
        data = [[r["max_path_dist"] for r in results if r["scenario"] == s and r["condition"] == c]
                for c in conds]
        ax.boxplot(data, whis=(5, 95), showfliers=True)
        ax.set_xticks(range(1, len(conds) + 1))
        ax.set_xticklabels(["nominal", "params\n+noise", "+delay", "+delay\ncompensated"], fontsize=8)
        ax.axhline(margin, color="r", ls="--", lw=1, label=f"lane margin {margin:.2f} m")
        ax.set_yscale("log")
        ax.set_title(s, fontsize=10)
        ax.set_ylabel("peak distance to path [m]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_sensitivity(results, margin, out):
    rs = [r for r in results if r["condition"] == "params + noise + delay"]
    rc = [r for r in results if r["condition"] == "params + noise + delay, compensated"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, data, title in ((axes[0], rs, "uncompensated"), (axes[1], rc, "compensated")):
        if not data:
            continue
        jitter = np.random.default_rng(0).uniform(-4, 4, len(data))
        sc = ax.scatter(np.array([r["delay_ms"] for r in data]) + jitter,
                        [r["max_path_dist"] for r in data],
                        c=[r["caf_scale"] for r in data], cmap="coolwarm", s=14, vmin=0.7, vmax=1.3)
        ax.axhline(margin, color="r", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("actual steering delay [ms]")
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("peak distance to path [m]")
    fig.colorbar(sc, ax=axes, label="front cornering stiffness scale")
    fig.suptitle("Where the failures come from (all scenarios)", fontsize=11)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="src/config/mini_cooper_s.yaml")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="runs/robustness")
    ap.add_argument("--quick", action="store_true", help="5 samples, first scenario only")
    ap.add_argument("--save-assets", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
    logging.getLogger("src").setLevel(logging.ERROR)

    cfg = load_config(args.config)
    veh = build_vehicle(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = UncertaintySpec()
    margin = lane_margin(cfg)
    scenarios = SCENARIOS[:1] if args.quick else SCENARIOS
    n = 5 if args.quick else args.samples

    # 1. linear delay margin --------------------------------------------------
    mpc = build_mpc(cfg, veh)
    delays = list(range(0, 11))
    lin = {"no_comp": delay_margin_table(mpc, [8, 12, 20, 30], delays, 0),
           "comp": delay_margin_table(mpc, [8, 12, 20, 30], delays, COMP_STEPS)}
    LOGGER.info("1) Linear delay margin: largest stable delay [ms]")
    for vx in (8.0, 12.0, 20.0, 30.0):
        stable = [20 * d for d, rho in zip(delays, lin["no_comp"][vx]) if rho < 1.0]
        stable_c = [20 * d for d, rho in zip(delays, lin["comp"][vx]) if rho < 1.0]
        LOGGER.info("   vx=%4.0f m/s  uncompensated: up to %3d ms   compensated (assumes %d ms): %s",
                    vx, max(stable), 20 * COMP_STEPS,
                    f"stable for {min(stable_c)}-{max(stable_c)} ms" if stable_c else "unstable")
    plot_delay_margin(mpc, out / "delay_margin.png")

    # 2. Monte Carlo ------------------------------------------------------------
    samples = draw_samples(spec, n, args.seed)
    jobs = [{"cfg": cfg, "scenario": asdict(s), "condition": asdict(c), "sample": smp, "spec": asdict(spec)}
            for s in scenarios for c in CONDITIONS for smp in samples]
    LOGGER.info("2) Monte Carlo: %d runs (%d scenarios x %d conditions x %d samples) on %d workers",
                len(jobs), len(scenarios), len(CONDITIONS), n, args.workers)
    # one BLAS thread per worker process, otherwise 15 workers x N threads thrash the CPU
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_one, jobs, chunksize=2))
    LOGGER.info("   done in %.0f s", time.perf_counter() - t0)

    summary = summarise(results, margin)
    LOGGER.info("   lane margin = %.2f m (lane %.1f m, vehicle %.1f m wide)", margin,
                cfg["viz"]["lane_width"], 2 * cfg["viz"]["half_w"])
    for row in summary:
        lo, hi = row["departure_ci95"]
        LOGGER.info("   %-34s %-38s RMSE p50 %.3f p95 %.3f | peak p50 %.3f p95 %.3f worst %.3f | "
                    "departures %d/%d (95%% CI %.1f-%.1f%%)", row["scenario"], row["condition"],
                    row["rmse_p50"], row["rmse_p95"], row["max_dist_p50"], row["max_dist_p95"],
                    row["max_dist_worst"], row["departures"], row["n"], 100 * lo, 100 * hi)

    plot_distributions(results, margin, out / "max_deviation.png")
    plot_sensitivity(results, margin, out / "sensitivity.png")

    report = {"spec": asdict(spec), "lane_margin": margin, "comp_steps": COMP_STEPS, "seed": args.seed,
              "linear_delay_margin": {k: {str(vx): v for vx, v in tab.items()} for k, tab in lin.items()},
              "summary": summary, "runs": results}
    with open(out / "robustness_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    LOGGER.info("Report written to %s", out)

    if args.save_assets:
        dst = Path("assets/results/robustness")
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("delay_margin.png", "max_deviation.png", "sensitivity.png"):
            shutil.copy(out / name, dst / name)
        LOGGER.info("Figures copied to %s", dst)


if __name__ == "__main__":
    main()
