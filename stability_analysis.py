# stability_analysis.py
"""
Lyapunov stability report for the lateral MPC.

    python stability_analysis.py                    # full report
    python stability_analysis.py --quick            # coarse grid, ~1 min
    python stability_analysis.py --save-assets      # also copy figures to assets/

Outputs (default runs/stability/):
    stability_report.json      all numbers below
    poles_and_radius.png       closed-loop poles + spectral radius vs speed
    lyapunov_decay.png         J*(x_k) and x'Px along nonlinear regulation runs
    region_of_attraction.png   empirical region of attraction per speed
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from src.analysis.stability import (  # noqa: E402
    ROA_CONVERGED,
    ROA_FAILED,
    ROA_MONOTONE,
    linear_stability_sweep,
    region_of_attraction,
    regulation_run,
)
from src.factories.controller_factories import build_mpc  # noqa: E402
from src.factories.vehicle_factories import build_vehicle  # noqa: E402
from src.utils.config_loader import load_config  # noqa: E402

LOGGER = logging.getLogger("stability")


def plot_poles(results, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    th = np.linspace(0, 2 * np.pi, 400)
    ax1.plot(np.cos(th), np.sin(th), "k--", lw=0.8, label="unit circle")
    cmap = plt.get_cmap("viridis")
    vmax = max(r.vx for r in results)
    for r in results:
        ax1.scatter(r.eigenvalues.real, r.eigenvalues.imag, s=18, color=cmap(r.vx / vmax))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=ax1, label="vx [m/s]")
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.3, 0.3)
    ax1.set_aspect("auto")
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Closed-loop poles (unconstrained MPC)")
    ax1.set_xlabel("Re")
    ax1.set_ylabel("Im")

    vx = [r.vx for r in results]
    ax2.plot(vx, [r.spectral_radius for r in results], "o-", label="nominal model")
    ax2.plot(vx, [r.rho_stiffness_low for r in results], "s--", label="cornering stiffness -30%")
    ax2.plot(vx, [r.rho_stiffness_high for r in results], "^--", label="cornering stiffness +30%")
    ax2.axhline(1.0, color="r", lw=1, label="stability limit")
    ax2.set_xlabel("vx [m/s]")
    ax2.set_ylabel("spectral radius ρ(A_cl)")
    ax2.set_title("Spectral radius vs speed (same gain K)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_decay(runs, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for r in runs:
        lbl = f"vx={r.vx:.0f}, e_y0={r.e_y0:+.1f} m, e_ψ0={r.e_psi0:+.2f} rad"
        ax1.semilogy(r.t[:len(r.J)], r.J / r.J[0], label=lbl)
        ax2.semilogy(r.t, r.V / r.V[0], label=lbl)
    for ax, title in ((ax1, "MPC value function  J*(x_k) / J*(x_0)"),
                      (ax2, "Quadratic Lyapunov function  x'Px / x0'Px0  (P = DARE)")):
        ax.axhline(1e-4, color="gray", ls=":", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("t [s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylim(1e-8, 5)
    ax1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roa(roa, e_y_grid, e_psi_grid, path):
    speeds = sorted(roa)
    fig, axes = plt.subplots(1, len(speeds), figsize=(4.2 * len(speeds), 4), squeeze=False)
    cmap = ListedColormap(["#d62728", "#ffbf00", "#2ca02c"])
    for ax, vx in zip(axes[0], speeds):
        ax.imshow(roa[vx], origin="lower", cmap=cmap, vmin=0, vmax=2, aspect="auto",
                  extent=[e_y_grid[0], e_y_grid[-1], e_psi_grid[0], e_psi_grid[-1]])
        ax.set_title(f"vx = {vx:g} m/s")
        ax.set_xlabel("initial lateral error e_y0 [m]")
        ax.set_ylabel("initial heading error e_ψ0 [rad]")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.colors[::-1]]
    fig.legend(handles, ["settled, J* strictly decreasing", "settled, J* not monotone",
                         "not settled within 6 s (none diverged)"],
               loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="src/config/mini_cooper_s.yaml")
    ap.add_argument("--out", default="runs/stability")
    ap.add_argument("--quick", action="store_true", help="coarse region-of-attraction grid")
    ap.add_argument("--save-assets", action="store_true", help="copy figures to assets/results/stability")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
    logging.getLogger("src").setLevel(logging.ERROR)

    cfg = load_config(args.config)
    veh = build_vehicle(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": args.config, "terminal_cost": cfg["mpc"].get("terminal_cost", "output")}

    # 1. linear certificate --------------------------------------------------
    mpc = build_mpc(cfg, veh)
    speeds = [6, 8, 10, 12, 15, 20, 25, 30, 35, 40]
    lin = linear_stability_sweep(mpc, speeds)
    report["linear"] = [r.as_dict() for r in lin]
    LOGGER.info("1) Linear certificate (unconstrained MPC on prediction model)")
    LOGGER.info("   vx   rho     P>0    ||K-K_lqr||/||K||   rho(-30%% C)  rho(+30%% C)")
    for r in lin:
        LOGGER.info("   %4.0f %.5f %-5s  %.1e             %.5f      %.5f", r.vx, r.spectral_radius,
                    r.P_min_eig > 0, r.gain_diff_to_lqr, r.rho_stiffness_low, r.rho_stiffness_high)
    plot_poles(lin, out / "poles_and_radius.png")

    # 2. Lyapunov decrease on the nonlinear plant ---------------------------
    LOGGER.info("2) Lyapunov decrease along nonlinear regulation runs")
    cases = [(8, 1.0, 0.1), (12, 2.0, 0.2), (12, -3.0, -0.3), (25, 1.5, 0.1), (25, 3.0, -0.4)]
    decay = [regulation_run(cfg, veh, vx, ey, ep) for vx, ey, ep in cases]
    report["regulation"] = [d.summary() for d in decay]
    for d in decay:
        LOGGER.info("   vx=%4.0f e_y0=%+.1f e_psi0=%+.2f  converged=%-5s  J* decreasing on %5.1f%% of steps"
                    "  x'Px decreasing on %5.1f%%  steer sat %4.1f%%  front slip clips %d",
                    d.vx, d.e_y0, d.e_psi0, d.converged, 100 * d.J_decrease_fraction,
                    100 * d.decrease_fraction, 100 * d.delta_saturation_ratio, d.slip_clips_front)
    plot_decay(decay, out / "lyapunov_decay.png")

    # 3. empirical region of attraction --------------------------------------
    n_ey, n_ep = (5, 5) if args.quick else (11, 9)
    e_y_grid = np.linspace(-5.0, 5.0, n_ey)
    e_psi_grid = np.linspace(-0.6, 0.6, n_ep)
    roa_speeds = [8, 15] if args.quick else [8, 15, 25]
    roa, report["region_of_attraction"] = {}, {}
    LOGGER.info("3) Empirical region of attraction (%d x %d grid)", n_ey, n_ep)
    for vx in roa_speeds:
        t0 = time.perf_counter()
        status, runs = region_of_attraction(cfg, veh, vx, e_y_grid, e_psi_grid)
        roa[vx] = status
        counts = {name: int(np.sum(status == code)) for name, code in
                  (("monotone", ROA_MONOTONE), ("settled", ROA_CONVERGED), ("not_settled", ROA_FAILED))}
        # "not settled" only means outside the 0.05 m / 0.01 rad band at T; divergence
        # is checked separately: the Lyapunov candidate must not end above its start.
        counts["diverged"] = int(sum((r["V0"] > 0 and r["V_end"] > r["V0"]) or not np.isfinite(r["V_end"]) for r in runs))
        counts["worst_V_end_over_V0"] = float(max(r["V_end"] / r["V0"] for r in runs if r["V0"] > 0))
        report["region_of_attraction"][str(vx)] = {
            "e_y_grid": e_y_grid.tolist(), "e_psi_grid": e_psi_grid.tolist(),
            "status": status.tolist(), "counts": counts, "runs": runs,
        }
        LOGGER.info("   vx=%2d m/s: %s  (%.0f s)", vx, counts, time.perf_counter() - t0)
    plot_roa(roa, e_y_grid, e_psi_grid, out / "region_of_attraction.png")

    with open(out / "stability_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    LOGGER.info("Report written to %s", out)

    if args.save_assets:
        dst = Path("assets/results/stability")
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("poles_and_radius.png", "lyapunov_decay.png", "region_of_attraction.png"):
            shutil.copy(out / name, dst / name)
        LOGGER.info("Figures copied to %s", dst)


if __name__ == "__main__":
    main()
