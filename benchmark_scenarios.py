# benchmark_scenarios.py
"""
Re-runs the README scenario matrix headless and prints a markdown table.

    python benchmark_scenarios.py                       # path-indexed reference
    python benchmark_scenarios.py --compare-time-mode   # also run the legacy time-indexed reference

Results are written to runs/benchmark/benchmark.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np

from main import generate_speed_profile
from src.factories.controller_factories import build_mpc
from src.factories.vehicle_factories import build_vehicle
from src.models.nonlinear_plant import NonlinearPlant
from src.simulation.simulator import Simulator
from src.trajectories.trajectory_selector import select_trajectory
from src.utils.config_loader import load_config

SCENARIOS = [
    # (label, trajectory type, preset, vx)
    ("Sinusoidal", "sine_lane_change", "default", 8.0),
    ("Sinusoidal", "sine_lane_change", "default", 12.0),
    ("Long wavy", "long_wavy_highway", "intermediate", 8.0),
    ("Long wavy", "long_wavy_highway", "intermediate", 12.0),
    ("90° junction", "junction_90", "default", 8.0),
    ("90° junction", "junction_90", "default", 12.0),
    ("Aggressive wavy", "long_wavy_highway", "aggressive", 4.0),
]


def run_scenario(base_cfg, veh, traj, preset, vx, planner, reference_mode):
    cfg = copy.deepcopy(base_cfg)
    cfg["trajectory"].update(type=traj, preset=preset)
    cfg["sim"]["vx"] = vx
    cfg["speed_planner"]["model"] = planner
    Ts = cfg["mpc"]["Ts"]
    m = cfg["mpc"]

    t, psi, X, Y = select_trajectory(cfg, cfg["sim"]["T_end"], Ts, vx)
    v = generate_speed_profile(cfg, veh, psi, X, Y)
    plant = NonlinearPlant(veh, Ts)
    sim = Simulator(build_mpc(cfg, veh), kp_long=cfg["sim"]["kp_long"], Ts=Ts, plant=plant,
                    ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
                    delta_min=m["delta_min"], delta_max=m["delta_max"],
                    a_min=m["a_min"], a_max=m["a_max"], reference_mode=reference_mode)
    x0 = np.array([v[0], 0.0, psi[0], 0.0, X[0], Y[0]])
    t0 = time.perf_counter()
    _, _, _, meta = sim.run(t, v, psi, X, Y, x0=x0, store_predictions=False)
    wall = time.perf_counter() - t0
    a = meta["analysis"]
    return {
        "RMSE_e_y": a["RMSE_e_y"], "RMSE_path_dist": a["RMSE_path_dist"],
        "max_path_dist": a["max_path_dist"], "delta_saturation_ratio": a["delta_saturation_ratio"],
        "slip_clips_front": meta["plant_debug_stats"]["slip_clip_count_front"],
        "qp_fail_count": int(a["qp_fail_count"]), "path_completed": bool(a["path_completed"]),
        "v_ref_min": float(np.min(v)), "v_ref_max": float(np.max(v)),
        "ms_per_step": 1e3 * wall / (len(t) - 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="src/config/mini_cooper_s.yaml")
    ap.add_argument("--compare-time-mode", action="store_true")
    ap.add_argument("--out", default="runs/benchmark/benchmark.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("src").setLevel(logging.ERROR)

    base = load_config(args.config)
    veh = build_vehicle(base)
    modes = ["path", "time"] if args.compare_time_mode else ["path"]

    rows = []
    for label, traj, preset, vx in SCENARIOS:
        for planner in ("model_1", "model_2"):
            row = {"label": label, "trajectory": traj, "preset": preset, "vx": vx, "planner": planner}
            for mode in modes:
                row[mode] = run_scenario(base, veh, traj, preset, vx, planner, mode)
            rows.append(row)
            p = row["path"]
            line = (f"| {label} | {vx:g} | {'Mark 1' if planner == 'model_1' else 'Mark 2'} "
                    f"| {p['RMSE_path_dist']:.3f} | {p['max_path_dist']:.3f} | {100 * p['delta_saturation_ratio']:.1f}% "
                    f"| {p['slip_clips_front']} | [{p['v_ref_min']:.2f}, {p['v_ref_max']:.2f}] |")
            if "time" in row:
                line += f" {row['time']['RMSE_e_y']:.3f} |"
            print(line, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    steps = [r["path"]["ms_per_step"] for r in rows]
    print(f"\nmean closed-loop step time {np.mean(steps):.1f} ms (controller + plant), written {out}")


if __name__ == "__main__":
    main()
