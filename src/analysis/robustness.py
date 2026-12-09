# src/analysis/robustness.py
"""
Robustness of the lateral MPC to model error, sensor noise and actuator delay.

Two complementary tools:

1. Linear delay margin (fast, exact for the nominal linear loop)
   Closed-loop spectral radius as a function of the steering transport delay,
   with and without the delay-compensating predictor, and with cornering
   stiffness mismatch between controller model and plant.

2. Monte Carlo on the nonlinear plant
   The controller keeps the nominal Mini Cooper model. The *plant* gets
   randomly perturbed mass / inertia / cornering stiffness, the controller sees
   noisy measurements, and the steering command is delayed. Every condition is
   run on the same random samples (common random numbers), so differences
   between conditions are paired, not sampling noise.
"""

from __future__ import annotations

import copy
import logging
import math
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from src.controllers.mpc_controller import lateral_error_model_discrete


LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# 1. Linear delay margin
# --------------------------------------------------------------------------- #
def closed_loop_spectral_radius(mpc, vx: float, delay_steps: int, comp_steps: int = 0,
                                stiffness_scale: float = 1.0) -> float:
    """
    Spectral radius of the linear closed loop
        controller : Δδ = -K [x_hat; δ_prev],  δ_k = δ_{k-1} + Δδ
                     x_hat = x predicted comp_steps ahead with the *nominal* model
        plant      : x_{k+1} = Ad' x_k + Bd' δ_{k-delay}  (stiffness scaled)
    State: z = [x (4), δ_{k-1}, δ_{k-2}, ..., δ_{k-D}],  D = max(delay, comp, 1).
    """
    K, _, _ = mpc.unconstrained_gain(vx)
    Kx, Ku = K[0, :4], float(K[0, 4])
    vx_m = mpc.model_speed(vx)
    Ad_c, Bd_c = lateral_error_model_discrete(vx_m, mpc.veh, mpc.Ts)
    veh_p = copy.copy(mpc.veh)
    veh_p.Caf = mpc.veh.Caf * stiffness_scale
    veh_p.Car = mpc.veh.Car * stiffness_scale
    Ad_p, Bd_p = lateral_error_model_discrete(vx_m, veh_p, mpc.Ts)

    d, dc = int(delay_steps), int(comp_steps)
    D = max(d, dc, 1)

    def step(z):
        x, m = z[:4], z[4:]                 # m[j] = δ_{k-1-j}
        x_hat = x.copy()
        for j in range(dc - 1, -1, -1):      # in-flight commands, oldest first
            x_hat = Ad_c @ x_hat + Bd_c[:, 0] * m[j]
        c = m[0] - Kx @ x_hat - Ku * m[0]
        applied = c if d == 0 else m[d - 1]
        x_next = Ad_p @ x + Bd_p[:, 0] * applied
        return np.concatenate([x_next, [c], m[:-1]])

    n = 4 + D
    A = np.column_stack([step(e) for e in np.eye(n)])
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def delay_margin_table(mpc, speeds, delays_steps, comp_steps=0, stiffness_scale=1.0):
    return {float(vx): [closed_loop_spectral_radius(mpc, vx, d, comp_steps, stiffness_scale)
                        for d in delays_steps] for vx in speeds}


# --------------------------------------------------------------------------- #
# 2. Monte Carlo
# --------------------------------------------------------------------------- #
@dataclass
class UncertaintySpec:
    """Ranges are uniform; noise is zero-mean white Gaussian per control period."""
    mass_pct: float = 0.20            # ±20 % mass (inertia scaled by the same factor)
    stiffness_pct: float = 0.30       # ±30 % front and rear cornering stiffness, independent
    delay_steps: tuple[int, int] = (3, 5)   # 60 – 100 ms at Ts = 20 ms (inclusive)
    noise_sigma: dict[str, float] = field(default_factory=lambda: {
        "X": 0.05, "Y": 0.05,         # m   (localisation)
        "psi": 0.005,                 # rad (~0.3 deg heading)
        "vx": 0.10, "vy": 0.05,       # m/s
        "r": 0.005,                   # rad/s (gyro)
    })


def draw_samples(spec: UncertaintySpec, n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        samples.append({
            "sample_id": i,
            "mass_scale": float(rng.uniform(1 - spec.mass_pct, 1 + spec.mass_pct)),
            "caf_scale": float(rng.uniform(1 - spec.stiffness_pct, 1 + spec.stiffness_pct)),
            "car_scale": float(rng.uniform(1 - spec.stiffness_pct, 1 + spec.stiffness_pct)),
            "delay_steps": int(rng.integers(spec.delay_steps[0], spec.delay_steps[1] + 1)),
            "noise_seed": int(rng.integers(0, 2**31 - 1)),
        })
    return samples


@dataclass
class Condition:
    name: str
    params: bool          # perturb plant parameters
    noise: bool           # measurement noise
    delay: bool           # actuator delay (sampled)
    comp_steps: int = 0   # delay the controller assumes and compensates


@dataclass
class Scenario:
    label: str
    trajectory: str
    preset: str
    vx: float
    planner: str


def perturbed_vehicle(veh, sample):
    v = copy.copy(veh)
    v.m = veh.m * sample["mass_scale"]
    v.Iz = veh.Iz * sample["mass_scale"]
    v.Caf = veh.Caf * sample["caf_scale"]
    v.Car = veh.Car * sample["car_scale"]
    return v


def run_one(job: dict[str, Any]) -> dict[str, Any]:
    """Single Monte Carlo run. Top-level so it can be used with multiprocessing."""
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")

    from main import generate_speed_profile
    from src.factories.controller_factories import build_mpc
    from src.factories.vehicle_factories import build_vehicle
    from src.models.nonlinear_plant import NonlinearPlant
    from src.simulation.simulator import Simulator
    from src.trajectories.trajectory_selector import select_trajectory

    cfg = copy.deepcopy(job["cfg"])
    sc, cond, sample, spec = job["scenario"], job["condition"], job["sample"], job["spec"]
    cfg["trajectory"].update(type=sc["trajectory"], preset=sc["preset"])
    cfg["sim"]["vx"] = sc["vx"]
    cfg["speed_planner"]["model"] = sc["planner"]
    Ts, m = cfg["mpc"]["Ts"], cfg["mpc"]

    veh_nominal = build_vehicle(cfg)
    veh_plant = perturbed_vehicle(veh_nominal, sample) if cond["params"] else veh_nominal

    t, psi, X, Y = select_trajectory(cfg, cfg["sim"]["T_end"], Ts, sc["vx"])
    v = generate_speed_profile(cfg, veh_nominal, psi, X, Y)

    sim = Simulator(
        build_mpc(cfg, veh_nominal), kp_long=cfg["sim"]["kp_long"], Ts=Ts,
        plant=NonlinearPlant(veh_plant, Ts),
        ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
        delta_min=m["delta_min"], delta_max=m["delta_max"], a_min=m["a_min"], a_max=m["a_max"],
        measurement_noise=spec["noise_sigma"] if cond["noise"] else None,
        noise_seed=sample["noise_seed"],
        actuator_delay_steps=sample["delay_steps"] if cond["delay"] else 0,
        delay_compensation_steps=cond["comp_steps"],
    )
    x0 = np.array([v[0], 0.0, psi[0], 0.0, X[0], Y[0]])
    _, _, _, meta = sim.run(t, v, psi, X, Y, x0=x0, store_predictions=False)
    a = meta["analysis"]
    return {
        "scenario": sc["label"], "condition": cond["name"], **sample,
        "delay_ms": (sample["delay_steps"] * Ts * 1e3) if cond["delay"] else 0.0,
        "RMSE_path_dist": a["RMSE_path_dist"], "max_path_dist": a["max_path_dist"],
        "delta_saturation_ratio": a["delta_saturation_ratio"],
        "slip_clips_front": int(meta["plant_debug_stats"].get("slip_clip_count_front", 0)),
        "qp_fail_count": int(a["qp_fail_count"]),
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % confidence interval for a binomial rate (works for k = 0)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(results: list[dict[str, Any]], lane_margin: float) -> list[dict[str, Any]]:
    rows = []
    keys = sorted({(r["scenario"], r["condition"]) for r in results},
                  key=lambda k: (k[0], [r["condition"] for r in results].index(k[1])))
    for scen, cond in keys:
        rs = [r for r in results if r["scenario"] == scen and r["condition"] == cond]
        rmse = np.array([r["RMSE_path_dist"] for r in rs])
        mx = np.array([r["max_path_dist"] for r in rs])
        sat = np.array([r["delta_saturation_ratio"] for r in rs])
        departures = int(np.sum(mx > lane_margin))
        lo, hi = wilson_interval(departures, len(rs))
        rows.append({
            "scenario": scen, "condition": cond, "n": len(rs),
            "rmse_p50": float(np.median(rmse)), "rmse_p95": float(np.percentile(rmse, 95)),
            "max_dist_p50": float(np.median(mx)), "max_dist_p95": float(np.percentile(mx, 95)),
            "max_dist_worst": float(mx.max()),
            "sat_p95": float(np.percentile(sat, 95)),
            "departures": departures, "departure_rate": departures / len(rs),
            "departure_ci95": (lo, hi),
            "qp_fails_total": int(sum(r["qp_fail_count"] for r in rs)),
        })
    return rows


def as_jsonable(obj):
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    return obj
