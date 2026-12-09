# src/main.py

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.utils.config_loader import load_config

# Model
from src.models.nonlinear_plant import NonlinearPlant

# Vehicle
from src.factories.vehicle_factories import build_vehicle

# Controller
from src.factories.controller_factories import build_mpc

# Speed planner
from src.controllers.speed_planner.speed_planner_mark1 import generate_speed_profile_mark_1
from src.controllers.speed_planner.speed_planner_mark2 import generate_speed_profile_mark_2

# Trajectories
from src.trajectories.trajectory_selector import select_trajectory

# Simulation
from src.simulation.simulator import Simulator

# Visualization
from src.visualization.animate import animate_results
from src.visualization.analysis_plots import plot_mpc_analysis

# Utils
from src.utils.json_logger import save_run_json
from src.utils.reporting import print_analysis_summary


LOGGER = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def log_trajectory_debug(
    cfg: dict[str, Any],
    t: np.ndarray,
    psi_ref: np.ndarray,
    x_ref: np.ndarray,
    y_ref: np.ndarray,
) -> None:
    """Log trajectory statistics for debugging."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    dx_ref = np.diff(x_ref)

    LOGGER.debug("=== TRAJECTORY GENERATION ===")
    LOGGER.debug("Trajectory type        : %s", cfg["trajectory"]["type"])
    LOGGER.debug("vx config              : %.3f", cfg["sim"]["vx"])
    LOGGER.debug("T_end                  : %.3f", cfg["sim"]["T_end"])
    LOGGER.debug("Ts                     : %.3f", cfg["mpc"]["Ts"])
    LOGGER.debug(
        "Expected vx*T_end      : %.3f",
        cfg["sim"]["vx"] * cfg["sim"]["T_end"],
    )
    LOGGER.debug("t range                : [%.3f, %.3f]", t[0], t[-1])
    LOGGER.debug("len(t)                 : %d", len(t))
    LOGGER.debug("X_ref min/max          : [%.3f, %.3f]", np.min(x_ref), np.max(x_ref))
    LOGGER.debug("Y_ref min/max          : [%.3f, %.3f]", np.min(y_ref), np.max(y_ref))
    LOGGER.debug("psi_ref min/max        : [%.3f, %.3f]", np.min(psi_ref), np.max(psi_ref))
    LOGGER.debug("sum(diff(X_ref))       : %.3f", np.sum(dx_ref))


def log_speed_profile_debug(
    x_dot_ref: np.ndarray,
    ts: float,
) -> None:
    """Log speed profile statistics for debugging."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    LOGGER.debug("=== SPEED PROFILE ===")
    LOGGER.debug("x_dot_ref min/max      : [%.3f, %.3f]", np.min(x_dot_ref), np.max(x_dot_ref))
    LOGGER.debug("x_dot_ref mean         : %.3f", np.mean(x_dot_ref))
    LOGGER.debug("Approx distance by int : %.3f", np.sum(x_dot_ref) * ts)


def log_simulation_debug(
    x: np.ndarray,
    u: np.ndarray,
) -> None:
    """Log simulator output statistics for debugging."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    LOGGER.debug("=== SIMULATION OUTPUT ===")
    LOGGER.debug("X shape                : %s", x.shape)
    LOGGER.debug("U shape                : %s", u.shape)

    if x.shape[1] >= 6:
        LOGGER.debug("X_actual min/max       : [%.3f, %.3f]", np.min(x[:, 4]), np.max(x[:, 4]))
        LOGGER.debug("Y_actual min/max       : [%.3f, %.3f]", np.min(x[:, 5]), np.max(x[:, 5]))
        LOGGER.debug("psi_actual min/max     : [%.3f, %.3f]", np.min(x[:, 2]), np.max(x[:, 2]))
        LOGGER.debug("x_dot_actual min/max   : [%.3f, %.3f]", np.min(x[:, 0]), np.max(x[:, 0]))
        LOGGER.debug("Approx actual distance : %.3f", x[-1, 4] - x[0, 4])


def log_animation_debug(
    meta: dict[str, Any],
    x: np.ndarray,
    x_ref: np.ndarray,
) -> None:
    """Log animation input statistics."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    LOGGER.debug("=== ANIMATION INPUT ===")
    LOGGER.debug("meta keys              : %s", list(meta.keys()))
    LOGGER.debug("meta vx                : %s", meta.get("vx"))
    LOGGER.debug("meta Ts                : %s", meta.get("Ts"))
    LOGGER.debug("X_ref max for plot     : %.3f", np.max(x_ref))
    LOGGER.debug("X actual max for plot  : %.3f", np.max(x[:, 4]))


def generate_speed_profile(
    cfg: dict[str, Any],
    veh: Any,
    psi_ref: np.ndarray,
    x_ref: np.ndarray,
    y_ref: np.ndarray,
) -> np.ndarray:
    """
    Generate the reference longitudinal speed profile.

    This function centralizes the braking/speed-planning logic and avoids
    large if/elif blocks inside main().
    """
    mode = cfg["speed_planner"]["model"]
    v_nominal = cfg["sim"]["vx"]

    planner_kwargs: dict[str, dict[str, Any]] = {
        "model_1": {
            "v_nominal": v_nominal,
            "a_lat_max": 4.0,
            "smoothing_alpha": 0.3,
        },
        "model_2": {
            "v_nominal": v_nominal,
            "a_lat_max": 4.0,
            "preview_distance": 70.0,
            "smoothing_alpha": 0.1,
        },
    }

    planners: dict[str, Callable[..., np.ndarray]] = {
        "model_1": generate_speed_profile_mark_1,
        "model_2": generate_speed_profile_mark_2,
    }

    if mode not in planners:
        valid_modes = ", ".join(planners.keys())
        raise ValueError(
            f"Unsupported speed planner model: {mode!r}. "
            f"Expected one of: {valid_modes}."
        )

    LOGGER.info("Using speed planner: %s", mode)

    vx_profile = planners[mode](
        psi_ref,
        x_ref,
        y_ref,
        **planner_kwargs[mode],
    )

    # Avoid singularities or unstable low-speed behavior in the MPC/model.
    min_speed = cfg.get("speed_planner", {}).get("min_speed", 1.0)
    vx_profile = np.maximum(vx_profile, min_speed)

    return vx_profile


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply command-line overrides on top of the YAML configuration."""
    if getattr(args, "trajectory", None):
        cfg["trajectory"]["type"] = args.trajectory
    if getattr(args, "preset", None):
        cfg["trajectory"]["preset"] = args.preset
    if getattr(args, "vx", None) is not None:
        cfg["sim"]["vx"] = float(args.vx)
    if getattr(args, "planner", None):
        cfg["speed_planner"]["model"] = args.planner
    if getattr(args, "reference_mode", None):
        cfg["sim"]["reference_mode"] = args.reference_mode
    if getattr(args, "terminal_cost", None):
        cfg["mpc"]["terminal_cost"] = args.terminal_cost
    return cfg


def run_simulation(config_path: str | Path, args: argparse.Namespace | None = None) -> None:
    """
    Run the full MPC vehicle simulation pipeline.

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file.
    args:
        Optional parsed command-line arguments with config overrides.
    """
    LOGGER.info("Loading config from %s", config_path)
    cfg = load_config(str(config_path))
    if args is not None:
        cfg = apply_overrides(cfg, args)

    LOGGER.info("Building vehicle model and nonlinear plant")
    veh = build_vehicle(cfg)
    plant = NonlinearPlant(veh, Ts=cfg["mpc"]["Ts"])

    LOGGER.info("Building MPC controller")
    mpc = build_mpc(cfg, veh)

    LOGGER.info("Generating reference trajectory")
    t, psi_ref, x_ref, y_ref = select_trajectory(
        cfg,
        cfg["sim"]["T_end"],
        cfg["mpc"]["Ts"],
        cfg["sim"]["vx"],
    )

    log_trajectory_debug(cfg, t, psi_ref, x_ref, y_ref)

    LOGGER.info("Generating speed profile")
    x_dot_ref = generate_speed_profile(
        cfg=cfg,
        veh=veh,
        psi_ref=psi_ref,
        x_ref=x_ref,
        y_ref=y_ref,
    )

    log_speed_profile_debug(x_dot_ref, cfg["mpc"]["Ts"])

    LOGGER.info("Initializing simulator")
    sim = Simulator(
        mpc,
        kp_long=cfg["sim"]["kp_long"],
        Ts=cfg["mpc"]["Ts"],
        plant=plant,
        ddelta_min=cfg["mpc"]["ddelta_min"],
        ddelta_max=cfg["mpc"]["ddelta_max"],
        da_min=cfg["mpc"]["da_min"],
        da_max=cfg["mpc"]["da_max"],
        delta_min=cfg["mpc"]["delta_min"],
        delta_max=cfg["mpc"]["delta_max"],
        a_min=cfg["mpc"]["a_min"],
        a_max=cfg["mpc"]["a_max"],
        reference_mode=cfg["sim"].get("reference_mode", "path"),
    )

    # intial setup
    x0 = np.array(
        [
            x_dot_ref[0],
            0.0,
            psi_ref[0],
            0.0,
            x_ref[0],
            y_ref[0],
        ],
        dtype=float,
    )

    LOGGER.info("Running simulation")
    x, u, ypred_list, meta = sim.run(
        t,
        x_dot_ref,
        psi_ref,
        x_ref,
        y_ref,
        x0=x0,
        u0=(0.0, 0.0),
    )

    log_simulation_debug(x, u)

    LOGGER.info("Printing performance summary")
    print_analysis_summary(meta)

    save_dir = getattr(args, "save_figures", None) if args is not None else None
    tag = "{}__{}__{}__{:g}mps".format(
        cfg["trajectory"]["type"], cfg["speed_planner"]["model"],
        cfg["trajectory"].get("preset", "default"), cfg["sim"]["vx"],
    )

    LOGGER.info("Creating MPC analysis plots")
    plot_mpc_analysis(
        t,
        x,
        u,
        x_ref,
        y_ref,
        psi_ref,
        meta,
        x_dot_ref=x_dot_ref,
        save_dir=save_dir,
        tag=tag,
    )

    log_animation_debug(meta, x, x_ref)

    if args is None or not getattr(args, "no_animation", False):
        LOGGER.info("Creating animation")
        animate_results(
            t,
            x,
            u,
            ypred_list,
            meta,
            X_ref=x_ref,
            Y_ref=y_ref,
            psi_ref=psi_ref,
            show_telemetry=True,
            save_path=str(Path(save_dir) / f"animation__{tag}.gif") if save_dir else None,
            frame_stride=2,
        )

    LOGGER.info("Saving run log")
    refs = {
        "psi_ref": psi_ref.tolist(),
        "X_ref": x_ref.tolist(),
        "Y_ref": y_ref.tolist(),
        "x_dot_ref": x_dot_ref.tolist(),
    }

    output_path = Path(cfg.get("logging", {}).get("run_log_path", "runs/mini_baseline/run_log.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_run_json(
        str(output_path),
        t,
        x,
        u,
        refs=refs,
        meta=meta,
        cfg=cfg,
    )

    LOGGER.info("Simulation completed successfully")
    LOGGER.info("Run log saved to %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MPC vehicle trajectory tracking simulation."
    )

    parser.add_argument(
        "--config",
        type=str,
        default="src/config/mini_cooper_s.yaml",
        help="Path to the YAML configuration file.",
    )

    parser.add_argument("--trajectory", type=str, default=None,
                        choices=["sine_lane_change", "constant_zero", "long_wavy_highway", "junction_90"],
                        help="Override trajectory type.")
    parser.add_argument("--preset", type=str, default=None,
                        help="Override trajectory preset (see src/config/trajectories.yaml).")
    parser.add_argument("--vx", type=float, default=None,
                        help="Override nominal speed [m/s].")
    parser.add_argument("--planner", type=str, default=None, choices=["model_1", "model_2"],
                        help="Override speed planner (model_1 = Mark 1, model_2 = Mark 2).")
    parser.add_argument("--reference-mode", type=str, default=None, choices=["path", "time"],
                        help="Reference indexing: path (closest point) or time (legacy).")
    parser.add_argument("--terminal-cost", type=str, default=None, choices=["dare", "output"],
                        help="MPC terminal cost.")

    parser.add_argument("--save-figures", type=str, default=None, metavar="DIR",
                        help="Save plots and the animation GIF to DIR instead of showing them.")
    parser.add_argument("--no-animation", action="store_true", help="Skip the animation.")

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)

    try:
        run_simulation(args.config, args)
    except Exception:
        LOGGER.exception("Simulation failed due to an unexpected error")
        raise


if __name__ == "__main__":
    main()