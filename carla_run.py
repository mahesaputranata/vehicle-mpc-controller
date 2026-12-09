# carla_run.py
"""
Software-in-the-loop validation: drive the same MPC on a CARLA road and on
our own nonlinear model, and compare.

    1. Start the server:   C:\\CARLA_0.9.15\\WindowsNoEditor\\CarlaUE4.exe -quality-level=Low
    2. Run (Python 3.7-3.10 with `carla==0.9.15`):
           python carla_run.py                      # Town04, auto-picked curvy route
           python carla_run.py --spawn 12 --vx 15 --record

Only one synchronous client may drive the server at a time: do not run
generate_traffic.py / manual_control.py alongside this script.

Outputs (in --out, default runs/carla/):
    carla_vs_model.png   route, distance to path and steering, CARLA vs model
    carla_run.json       KPIs of both runs, CARLA vehicle physics, frame checks
    carla_chase.gif      chase-camera recording (with --record)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from main import apply_overrides, generate_speed_profile
from src.factories.controller_factories import build_mpc
from src.factories.vehicle_factories import build_vehicle
from src.models.nonlinear_plant import NonlinearPlant
from src.simulation.simulator import Simulator
from src.utils.config_loader import load_config

LOGGER = logging.getLogger("carla_run")


def make_simulator(cfg, veh, plant, delay_comp: int) -> Simulator:
    m = cfg["mpc"]
    return Simulator(
        build_mpc(cfg, veh), kp_long=cfg["sim"]["kp_long"], Ts=m["Ts"], plant=plant,
        ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
        da_min=m["da_min"], da_max=m["da_max"],
        delta_min=m["delta_min"], delta_max=m["delta_max"],
        a_min=m["a_min"], a_max=m["a_max"],
        reference_mode="path", delay_compensation_steps=delay_comp,
    )


def kpi_row(name: str, a: dict) -> str:
    return (f"{name:16s} {a['RMSE_path_dist']:8.3f} {a['max_path_dist']:8.3f} "
            f"{np.degrees(a['RMSE_e_psi']):9.2f} {np.degrees(a['max_delta']):8.1f} "
            f"{a['delta_saturation_ratio']*100:7.1f}% {int(a['qp_fail_count']):5d}")


def plot_comparison(path: Path, ref, mil, sil, sil_log, Ts: float, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X_ref, Y_ref = ref
    fig, ax = plt.subplots(3, 1, figsize=(10, 11), gridspec_kw={"height_ratios": [1.6, 1, 1]})

    ax[0].plot(X_ref, Y_ref, "k--", lw=1.2, label="route (CARLA lane centre)")
    ax[0].plot(mil["x"][:, 4], mil["x"][:, 5], lw=1.4, label="own nonlinear model (MIL)")
    ax[0].plot(sil["x"][:, 4], sil["x"][:, 5], lw=1.4, label="CARLA PhysX vehicle (SIL)")
    ax[0].plot(X_ref[0], Y_ref[0], "go", label="start")
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set_xlabel("X [m]  (right-handed: Y = -y_CARLA)")
    ax[0].set_ylabel("Y [m]")
    ax[0].legend(loc="best", fontsize=8)
    ax[0].set_title(title)

    for run, lbl in ((mil, "model (MIL)"), (sil, "CARLA (SIL)")):
        m = run["meta"]["metrics"]
        on = m["on_path"]
        ax[1].plot(m["s"][on], m["path_dist"][on], lw=1.2, label=lbl)
    ax[1].axhline(0.0, color="k", lw=0.6)
    ax[1].set_xlabel("arc length s [m]")
    ax[1].set_ylabel("distance to path [m]")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)

    t_mil = np.arange(len(mil["meta"]["metrics"]["delta"])) * Ts
    t_sil = np.arange(len(sil["meta"]["metrics"]["delta"])) * Ts
    ax[2].plot(t_mil, np.degrees(mil["meta"]["metrics"]["delta"]), lw=1.0, label="δ cmd, model")
    ax[2].plot(t_sil, np.degrees(sil["meta"]["metrics"]["delta"]), lw=1.0, label="δ cmd, CARLA")
    wa = np.asarray(sil_log["wheel_angle"], dtype=float)
    if np.any(np.isfinite(wa)):
        ax[2].plot(np.arange(1, len(wa) + 1) * Ts, np.degrees(wa), lw=1.0, ls=":",
                   label="δ measured at CARLA wheels")
    ax[2].set_xlabel("t [s]")
    ax[2].set_ylabel("road-wheel angle [deg]")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def frame_check(x: np.ndarray, Ts: float) -> dict:
    """Consistency of the CARLA->right-handed conversion on the recorded run."""
    psi_dot = np.diff(np.unwrap(x[:, 2])) / Ts
    r = x[1:, 3]
    heading = np.arctan2(np.diff(x[:, 5]), np.diff(x[:, 4]))   # direction of travel
    mask = x[1:, 0] > 2.0
    hd = np.angle(np.exp(1j * (heading[mask] - x[1:, 2][mask])))
    return {
        "yaw_rate_vs_dpsi_corr": float(np.corrcoef(psi_dot[mask], r[mask])[0, 1]) if mask.sum() > 5 else float("nan"),
        "yaw_rate_vs_dpsi_rmse": float(np.sqrt(np.mean((psi_dot[mask] - r[mask]) ** 2))),
        "travel_vs_heading_max_deg": float(np.degrees(np.max(np.abs(hd)))) if mask.any() else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="src/config/mini_cooper_s.yaml")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town04")
    ap.add_argument("--spawn", default="auto", help="spawn point index, or 'auto' for the curviest drivable route")
    ap.add_argument("--length", type=float, default=600.0, help="route length [m]")
    ap.add_argument("--vx", type=float, default=15.0, help="nominal speed [m/s]")
    ap.add_argument("--planner", default="model_1", choices=["model_1", "model_2"])
    ap.add_argument("--blueprint", default="vehicle.mini.cooper_s")
    ap.add_argument("--delay-comp", type=int, default=0, help="assumed steering delay to compensate [steps]")
    ap.add_argument("--record", action="store_true", help="save a chase-camera GIF")
    ap.add_argument("--no-mil", action="store_true", help="skip the comparison run on the own model")
    ap.add_argument("--out", default="runs/carla")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("src.simulation.simulator", "src.controllers.mpc_controller"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # imported here so --help works without the CARLA client
    from src.carla_bridge.carla_plant import CameraConfig, CarlaPlant, CarlaSession, pick_spawn_point, trace_route
    from src.carla_bridge.frames import route_arrays

    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, argparse.Namespace(vx=args.vx, planner=args.planner))
    veh = build_vehicle(cfg)
    Ts = cfg["mpc"]["Ts"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with CarlaSession(args.host, args.port, args.town, Ts) as session:
        spawn_points = session.map.get_spawn_points()
        idx = pick_spawn_point(session.map, args.length) if args.spawn == "auto" else int(args.spawn)
        poses, wp0 = trace_route(session.map, spawn_points[idx], args.length, spacing=0.5)
        X_ref, Y_ref, psi_ref = route_arrays(poses)
        route_len = float(np.sum(np.hypot(np.diff(X_ref), np.diff(Y_ref))))
        x_dot_ref = generate_speed_profile(cfg, veh, psi_ref, X_ref, Y_ref)
        T_end = route_len / max(float(np.mean(x_dot_ref)), 1.0) + 3.0
        t = np.arange(0.0, T_end, Ts)
        LOGGER.info("Route: spawn %d, %.0f m, %d points, v_ref %.1f-%.1f m/s, %.1f s",
                    idx, route_len, len(X_ref), x_dot_ref.min(), x_dot_ref.max(), T_end)

        session.spawn_vehicle(wp0.transform, args.blueprint, v0=float(x_dot_ref[0]))
        if args.record:
            session.attach_chase_camera(CameraConfig())
        plant = CarlaPlant(session, Ts)
        x0 = plant.read_state()
        LOGGER.info("CARLA vehicle physics: %s", plant.physics)

        sim = make_simulator(cfg, veh, plant, args.delay_comp)
        t0 = time.perf_counter()
        x, u, _, meta = sim.run(t, x_dot_ref, psi_ref, X_ref, Y_ref, x0=x0, store_predictions=False)
        wall = time.perf_counter() - t0
        sil = {"x": x, "u": u, "meta": meta}
        sil_log = plant.log
        collisions = list(session.collisions)
        if args.record and session.save_gif(str(out / "carla_chase.gif")):
            LOGGER.info("Saved %s (%d frames)", out / "carla_chase.gif", len(session.frames))

    LOGGER.info("CARLA run: %d steps in %.1f s wall (%.1f ms/step incl. physics + rendering)",
                len(t), wall, 1000 * wall / len(t))

    mil = None
    if not args.no_mil:
        sim_m = make_simulator(cfg, veh, NonlinearPlant(veh, Ts), args.delay_comp)
        xm, um, _, meta_m = sim_m.run(t, x_dot_ref, psi_ref, X_ref, Y_ref, x0=x0, store_predictions=False)
        mil = {"x": xm, "u": um, "meta": meta_m}

    header = f"{'plant':16s} {'RMSE[m]':>8s} {'peak[m]':>8s} {'RMSEpsi':>9s} {'maxdelta':>8s} {'d-sat':>8s} {'QPf':>5s}"
    print("\n" + header + "\n" + "-" * len(header))
    if mil:
        print(kpi_row("own model (MIL)", mil["meta"]["analysis"]))
    print(kpi_row("CARLA (SIL)", meta["analysis"]))
    print(f"\ncollisions: {len(collisions)}   steer saturations: {plant.debug_stats['steer_saturation_count']}"
          f"   path completed: {bool(meta['analysis']['path_completed'])}")
    checks = frame_check(x, Ts)
    print(f"frame check: corr(r, dpsi/dt) = {checks['yaw_rate_vs_dpsi_corr']:.3f}, "
          f"max |travel dir - heading| = {checks['travel_vs_heading_max_deg']:.1f} deg")

    title = (f"{args.town}, spawn {idx}, {route_len:.0f} m, v_nom {args.vx:g} m/s, "
             f"{args.planner}, delay comp {args.delay_comp}")
    if mil:
        plot_comparison(out / "carla_vs_model.png", (X_ref, Y_ref), mil, sil, sil_log, Ts, title)
        LOGGER.info("Saved %s", out / "carla_vs_model.png")

    report = {
        "args": vars(args),
        "route": {"spawn_index": idx, "length_m": route_len, "n_points": len(X_ref)},
        "carla_physics": plant.physics,
        "frame_check": checks,
        "collisions": collisions,
        "plant_debug_stats": meta.get("plant_debug_stats", {}),
        "wall_ms_per_step": 1000 * wall / len(t),
        "kpis": {"carla": meta["analysis"], **({"model": mil["meta"]["analysis"]} if mil else {})},
    }
    with open(out / "carla_run.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    LOGGER.info("Saved %s", out / "carla_run.json")


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    main()
