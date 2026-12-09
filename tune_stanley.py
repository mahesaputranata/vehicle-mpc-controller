# tune_stanley.py
"""
Grid-search the Stanley baseline's gains on the own nonlinear model.

The baseline is tuned on the same scenarios, and on the same plant, as the
MPC was: the benchmark paths on the own model. CARLA is never used for
tuning, so it stays an unseen test plant for both controllers.

    python tune_stanley.py                 # full grid, writes runs/tuning/stanley.json
    python tune_stanley.py --quick         # small grid

Objective (lower is better), averaged over the scenarios:
    RMSE path distance + 0.25 * peak path distance

The runs include the Monte Carlo study's sensor noise (fixed seed). Without
noise the optimum runs off to ever higher gains: with perfect measurements,
more gain always helps (a noise-free grid put the optimum at its k_e = 24
edge). Noise penalises the steering jitter of high gains, which is what
limits them on a real car. --no-noise reproduces the noise-free tuning.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SCENARIOS = [
    ("sine_lane_change", "default", 8.0),
    ("sine_lane_change", "default", 12.0),
    ("long_wavy_highway", "intermediate", 8.0),
    ("long_wavy_highway", "intermediate", 12.0),
    ("junction_90", "default", 8.0),
    ("junction_90", "default", 12.0),
]

GRID = {
    "k_e": [4.0, 8.0, 12.0, 16.0, 24.0, 32.0],
    "k_psi": [1.0, 2.0, 3.0, 4.0],
    "k_r": [0.0, 0.05, 0.1],
    "k_i": [0.0, 0.2],
    "ff_preview_s": [0.05, 0.1],
}
# same sensor noise as robustness_study.py (src/analysis/robustness.py)
NOISE = {"X": 0.05, "Y": 0.05, "psi": 0.005, "vx": 0.1, "vy": 0.05, "r": 0.005}
QUICK_GRID = {"k_e": [3.0, 5.0], "k_psi": [1.0, 1.5], "k_r": [0.0], "k_i": [0.2], "ff_preview_s": [0.1]}

_CTX = {}


def _init(config_path: str, noise: bool = True) -> None:
    logging.disable(logging.WARNING)
    from main import generate_speed_profile
    from src.factories.vehicle_factories import build_vehicle
    from src.trajectories.trajectory_selector import select_trajectory
    from src.utils.config_loader import load_config

    base = load_config(config_path)
    veh = build_vehicle(base)
    cases = []
    for traj, preset, vx in SCENARIOS:
        cfg = copy.deepcopy(base)
        cfg["trajectory"].update(type=traj, preset=preset)
        cfg["sim"]["vx"] = vx
        cfg["speed_planner"]["model"] = "model_1"
        Ts = cfg["mpc"]["Ts"]
        t, psi, X, Y = select_trajectory(cfg, cfg["sim"]["T_end"], Ts, vx)
        v = generate_speed_profile(cfg, veh, psi, X, Y)
        cases.append((cfg, t, v, psi, X, Y))
    _CTX.update(veh=veh, cases=cases, noise=NOISE if noise else None)


def evaluate(params: dict) -> dict:
    from src.controllers.baselines import StanleyController
    from src.models.nonlinear_plant import NonlinearPlant
    from src.simulation.simulator import Simulator

    veh, rows = _CTX["veh"], []
    for cfg, t, v, psi, X, Y in _CTX["cases"]:
        m = cfg["mpc"]
        Ts = m["Ts"]
        ctrl = StanleyController(veh, Ts, delta_max=m["delta_max"], **params)
        sim = Simulator(ctrl, kp_long=cfg["sim"]["kp_long"], Ts=Ts, plant=NonlinearPlant(veh, Ts),
                        ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
                        delta_min=m["delta_min"], delta_max=m["delta_max"],
                        a_min=m["a_min"], a_max=m["a_max"],
                        measurement_noise=_CTX["noise"], noise_seed=7)
        _, _, _, meta = sim.run(t, v, psi, X, Y, x0=np.array([v[0], 0, psi[0], 0, X[0], Y[0]]),
                                store_predictions=False)
        a = meta["analysis"]
        rows.append((a["RMSE_path_dist"], a["max_path_dist"]))
    rows = np.array(rows)
    if not np.all(np.isfinite(rows)):
        return {"params": params, "objective": float("inf"), "per_scenario": rows.tolist()}
    obj = float(np.mean(rows[:, 0] + 0.25 * rows[:, 1]))
    return {"params": params, "objective": obj, "per_scenario": rows.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="src/config/mini_cooper_s.yaml")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-noise", action="store_true", help="tune on noise-free measurements")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="runs/tuning/stanley.json")
    args = ap.parse_args()

    grid = QUICK_GRID if args.quick else GRID
    combos = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())]
    print(f"{len(combos)} gain sets x {len(SCENARIOS)} scenarios on {args.workers} workers")
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.config, not args.no_noise)) as ex:
        results = sorted(ex.map(evaluate, combos, chunksize=4), key=lambda r: r["objective"])

    print("\nbest gain sets (objective = mean RMSE + 0.25 * mean peak):")
    for r in results[:8]:
        print(f"  {r['objective']:.4f}  {r['params']}")
    best = results[0]
    print("\nbest per scenario (RMSE / peak):")
    for (traj, preset, vx), (rm, pk) in zip(SCENARIOS, best["per_scenario"]):
        print(f"  {traj:18s} {vx:4.0f} m/s  {rm:.3f} / {pk:.3f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"scenarios": SCENARIOS, "grid": grid, "noise": None if args.no_noise else NOISE,
                   "results": results}, f, indent=1)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
