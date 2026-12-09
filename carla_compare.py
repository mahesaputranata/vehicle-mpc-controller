# carla_compare.py
"""
Compare the MPC with two non-MPC baselines on a set of CARLA scenarios.

    python carla_compare.py                          # all scenarios, all controllers
    python carla_compare.py --scenarios urban_turns roundabout

Controllers (src/controllers/baselines.py):
    mpc        the project's MPC (cornering feedforward + disturbance observer)
    stanley    Stanley + yaw damping + the same model-based feedforward + integral,
               gains tuned on the own model with tune_stanley.py (strong baseline)
    carla_pid  port of CARLA's own VehiclePIDController with its default gains
               (off-the-shelf baseline)

Every controller gets the same route, speed profile, longitudinal controller,
steering-angle and steering-rate limits and the same initial state, on both
plants: the CARLA PhysX vehicle (SIL) and the own nonlinear model (MIL).

Conditions:
    nominal     no delay, all scenarios
    delay       --delay-steps steering transport delay (default 4 = 80 ms) on
                --delay-scenarios, uncompensated, plus "mpc+comp" and
                "stanley+comp" with the delay-compensating predictor
    repeat      --repeat-scenario run --repeats times with the MPC to measure
                CARLA's run-to-run repeatability

Start the server first, headless:
    C:\\CARLA_0.9.15\\WindowsNoEditor\\CarlaUE4.exe -RenderOffScreen
The script also switches CARLA to no-rendering mode (physics only).
Do not use -quality-level=Low: CARLA 0.9.15 then crashes when switching towns
("Shader compilation failures are Fatal").

Vehicle model inside the controllers (the plant is always CARLA's car):
    default         the config vehicle (src/config/mini_cooper_s.yaml)
    --vehicle-file  e.g. src/config/carla_mini_identified.yaml from sysid_carla.py

Besides RMSE and peak, each run reports the 95th-percentile steering rate.
A value at the steering-rate limit means the steering is oscillating
bang-bang (a limit cycle) even if RMSE looks small; such runs are flagged.

Outputs in --out (default runs/carla_compare/): results.json, results.md,
and one plot per scenario.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from main import apply_overrides, generate_speed_profile
from src.controllers.baselines import build_controller
from src.factories.vehicle_factories import build_vehicle
from src.models.nonlinear_plant import NonlinearPlant
from src.simulation.simulator import Simulator
from src.utils.config_loader import load_config

LOGGER = logging.getLogger("carla_compare")
LANE_MARGIN = 0.95          # same lane-departure threshold as the Monte Carlo study
LIMIT_CYCLE_FRACTION = 0.9  # p95 steering rate >= 90 % of the rate limit -> limit cycle


def make_sim(cfg, ctrl, plant, delay: int, comp: int) -> Simulator:
    m = cfg["mpc"]
    return Simulator(ctrl, kp_long=cfg["sim"]["kp_long"], Ts=m["Ts"], plant=plant,
                     ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
                     da_min=m["da_min"], da_max=m["da_max"],
                     delta_min=m["delta_min"], delta_max=m["delta_max"],
                     a_min=m["a_min"], a_max=m["a_max"], reference_mode="path",
                     actuator_delay_steps=delay, delay_compensation_steps=comp)


def summarise(meta: dict, wall: float, n: int, rate_limit: float, Ts: float) -> dict:
    a = meta["analysis"]
    m = meta["metrics"]
    on = m["on_path"] if np.any(m["on_path"]) else np.ones(len(m["delta"]), bool)
    ddelta = np.abs(np.diff(m["delta"][on])) if on.sum() > 1 else np.zeros(1)
    p95 = float(np.percentile(ddelta, 95))
    return {
        "steer_rate_p95_deg_s": float(np.degrees(p95) / Ts),
        "limit_cycle": bool(p95 >= LIMIT_CYCLE_FRACTION * rate_limit),
        "rmse": float(a["RMSE_path_dist"]),
        "peak": float(a["max_path_dist"]),
        "rmse_epsi_deg": float(np.degrees(a["RMSE_e_psi"])),
        "delta_sat": float(a["delta_saturation_ratio"]),
        "max_delta_deg": float(np.degrees(a["max_delta"])),
        "path_completed": bool(a["path_completed"]),
        "departure": bool(a["max_path_dist"] > LANE_MARGIN),
        "qp_fails": int(a.get("qp_fail_count", 0)),
        "ms_per_step": 1000.0 * wall / max(n, 1),
    }


def run_variants(args):
    """(condition, label, kind, delay, comp) for every run of one scenario."""
    out = [("nominal", k, k, 0, 0) for k in args.controllers]
    return out


def delay_variants(args):
    d = args.delay_steps
    out = [("delay", k, k, d, 0) for k in args.controllers]
    for k in ("mpc", "stanley"):
        if k in args.controllers:
            out.append(("delay", f"{k}+comp", k, d, d))
    return out


def plot_scenario(path: Path, name: str, ref, runs: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X_ref, Y_ref = ref
    fig, ax = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [1.4, 1]})
    ax[0].plot(X_ref, Y_ref, "k--", lw=1.0, label="route")
    for label, run in runs.items():
        ax[0].plot(run["x"][:, 4], run["x"][:, 5], lw=1.2, label=label)
        m = run["meta"]["metrics"]
        on = m["on_path"]
        ax[1].plot(m["s"][on], m["path_dist"][on], lw=1.1, label=label)
    ax[0].plot(X_ref[0], Y_ref[0], "go")
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set_title(f"{name}: CARLA (SIL), nominal")
    ax[0].legend(fontsize=8)
    ax[1].axhline(0.0, color="k", lw=0.6)
    ax[1].set_xlabel("arc length s [m]")
    ax[1].set_ylabel("distance to path [m]")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def markdown(rows: list[dict]) -> str:
    lines = ["| Scenario | Condition | Controller | Plant | RMSE [m] | Peak [m] | RMSE e_psi [deg] "
             "| δ sat | steer rate p95 [deg/s] | limit cycle | departure | collisions |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['condition']} | {r['controller']} | {r['plant']} "
                     f"| {r['rmse']:.3f} | {r['peak']:.3f} | {r['rmse_epsi_deg']:.2f} "
                     f"| {100 * r['delta_sat']:.1f}% | {r['steer_rate_p95_deg_s']:.1f} "
                     f"| {'YES' if r['limit_cycle'] else 'no'} "
                     f"| {'YES' if r['departure'] else 'no'} | {r.get('collisions', '—')} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="src/config/mini_cooper_s.yaml")
    ap.add_argument("--scenario-file", default="src/config/carla_scenarios.yaml")
    ap.add_argument("--scenarios", nargs="*", default=None, help="default: all")
    ap.add_argument("--controllers", nargs="*", default=["mpc", "stanley", "carla_pid"])
    ap.add_argument("--delay-steps", type=int, default=4)
    ap.add_argument("--delay-scenarios", nargs="*",
                    default=["highway_curves", "urban_turns", "urban_hills"])
    ap.add_argument("--repeat-scenario", default="highway_curves")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--blueprint", default="vehicle.mini.cooper_s")
    ap.add_argument("--vehicle-file", default=None,
                    help="YAML with a 'vehicle' section for the controllers' model (e.g. from sysid_carla.py)")
    ap.add_argument("--out", default="runs/carla_compare")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("src.simulation.simulator", "src.controllers.mpc_controller"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from src.carla_bridge.scenarios import load_scenarios, route_reference

    scenarios = load_scenarios(args.scenario_file)
    names = args.scenarios or list(scenarios)
    unknown = set(names) - set(scenarios)
    if unknown:
        raise SystemExit(f"unknown scenarios: {sorted(unknown)}")
    base_cfg = load_config(args.config)
    vehicle_override = None
    if args.vehicle_file:
        with open(args.vehicle_file, encoding="utf-8") as f:
            vehicle_override = yaml.safe_load(f)["vehicle"]
        LOGGER.info("controller vehicle model from %s", args.vehicle_file)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    by_town = defaultdict(list)
    for n in names:
        by_town[scenarios[n].town].append(scenarios[n])

    rows: list[dict] = []
    t_start = time.perf_counter()

    from src.carla_bridge.carla_plant import CarlaPlant, CarlaSession

    for town, scs in by_town.items():
        LOGGER.info("=== %s: %s", town, ", ".join(s.name for s in scs))
        with CarlaSession(args.host, args.port, town, base_cfg["mpc"]["Ts"], timeout=180.0,
                          follow_spectator=False, no_rendering=True) as session:
            for sc in scs:
                cfg = apply_overrides(load_config(args.config),
                                      argparse.Namespace(vx=sc.vx, planner=sc.planner))
                # speed profile from the config vehicle, so both model variants
                # drive the same reference
                v_ref_veh = build_vehicle(cfg)
                if vehicle_override:
                    cfg["vehicle"].update(vehicle_override)
                veh = build_vehicle(cfg)
                Ts = cfg["mpc"]["Ts"]
                rate_limit = float(cfg["mpc"]["ddelta_max"])
                X_ref, Y_ref, psi_ref, start_tf = route_reference(session.map, sc)
                v_ref = generate_speed_profile(cfg, v_ref_veh, psi_ref, X_ref, Y_ref)
                length = float(np.sum(np.hypot(np.diff(X_ref), np.diff(Y_ref))))
                t = np.arange(0.0, length / max(float(np.mean(v_ref)), 1.0) + 3.0, Ts)
                LOGGER.info("%s: %.0f m, v_ref %.1f-%.1f m/s, %d steps",
                            sc.name, length, v_ref.min(), v_ref.max(), len(t))

                variants = run_variants(args)
                if sc.name in args.delay_scenarios:
                    variants += delay_variants(args)
                if sc.name == args.repeat_scenario and "mpc" in args.controllers:
                    variants += [("repeat", f"mpc#{i + 2}", "mpc", 0, 0) for i in range(args.repeats - 1)]

                plot_runs = {}
                for cond, label, kind, delay, comp in variants:
                    # ---- CARLA (SIL)
                    session.destroy_actors()
                    session.spawn_vehicle(start_tf, args.blueprint, v0=float(v_ref[0]))
                    if sc.friction_scale != 1.0:
                        pc = session.vehicle.get_physics_control()
                        wheels = pc.wheels
                        for w in wheels:
                            w.tire_friction *= sc.friction_scale
                        pc.wheels = wheels
                        session.vehicle.apply_physics_control(pc)
                        session.tick()
                    plant = CarlaPlant(session, Ts)
                    x0 = plant.read_state()
                    sim = make_sim(cfg, build_controller(kind, cfg, veh), plant, delay, comp)
                    w0 = time.perf_counter()
                    x, u, _, meta = sim.run(t, v_ref, psi_ref, X_ref, Y_ref, x0=x0, store_predictions=False)
                    row = {"scenario": sc.name, "condition": cond, "controller": label, "plant": "CARLA",
                           **summarise(meta, time.perf_counter() - w0, len(t), rate_limit, Ts),
                           "collisions": len(session.collisions)}
                    rows.append(row)
                    if cond == "nominal":
                        plot_runs[label] = {"x": x, "meta": meta}
                    LOGGER.info("  %-8s %-13s CARLA  rmse %.3f  peak %.3f  sat %4.1f%%  coll %d%s",
                                cond, label, row["rmse"], row["peak"], 100 * row["delta_sat"],
                                row["collisions"], "  LIMIT CYCLE" if row["limit_cycle"] else "")
                    if cond == "repeat":
                        continue
                    # ---- model-in-the-loop on the controller's own vehicle model
                    # (the config model, or the identified one with --vehicle-file)
                    sim_m = make_sim(cfg, build_controller(kind, cfg, veh), NonlinearPlant(veh, Ts),
                                     delay, comp)
                    w0 = time.perf_counter()
                    _, _, _, meta_m = sim_m.run(t, v_ref, psi_ref, X_ref, Y_ref, x0=x0,
                                                store_predictions=False)
                    row_m = {"scenario": sc.name, "condition": cond, "controller": label,
                             "plant": "identified model" if vehicle_override else "own model",
                             **summarise(meta_m, time.perf_counter() - w0, len(t), rate_limit, Ts)}
                    rows.append(row_m)
                    LOGGER.info("  %-8s %-13s model  rmse %.3f  peak %.3f", cond, label,
                                row_m["rmse"], row_m["peak"])

                plot_scenario(out / f"{sc.name}.png", sc.name, (X_ref, Y_ref), plot_runs)
                with open(out / "results.json", "w", encoding="utf-8") as f:
                    json.dump({"args": vars(args), "rows": rows}, f, indent=1)
            session.destroy_actors()

    (out / "results.md").write_text(markdown(rows), encoding="utf-8")
    LOGGER.info("done in %.0f s; results in %s", time.perf_counter() - t_start, out)


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    main()
