# src/trajectories/trajectory_selector.py

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.trajectories.trajectory_generator import (
    sine_lane_change,
    constant_zero,
    long_wavy_highway,
    right_angle_junction,
)


LOGGER = logging.getLogger(__name__)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Trajectory library file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML dictionary in {path}, got {type(data).__name__}")

    return data


def _resolve_trajectory_params(
    cfg: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    trajectory_cfg = cfg.get("trajectory", {})

    trajectory_type = trajectory_cfg.get("type")
    preset_name = trajectory_cfg.get("preset", "default")
    library_path = trajectory_cfg.get("library_path", "src/config/trajectories.yaml")

    if not trajectory_type:
        raise KeyError("Missing cfg['trajectory']['type'].")

    library = _load_yaml(library_path)

    if trajectory_type not in library:
        valid_types = ", ".join(library.keys())
        raise ValueError(
            f"Unknown trajectory type {trajectory_type!r}. "
            f"Available types: {valid_types}"
        )

    if preset_name not in library[trajectory_type]:
        valid_presets = ", ".join(library[trajectory_type].keys())
        raise ValueError(
            f"Unknown preset {preset_name!r} for trajectory {trajectory_type!r}. "
            f"Available presets: {valid_presets}"
        )

    params = library[trajectory_type][preset_name]

    if params is None:
        params = {}

    if not isinstance(params, dict):
        raise TypeError(
            f"Trajectory preset must be a dictionary. "
            f"Got {type(params).__name__} for {trajectory_type}.{preset_name}."
        )

    return trajectory_type, preset_name, params


def _use_vx_when_none(value: Any, vx: float) -> Any:
    """
    Let YAML use null to mean: use sim.vx.
    """
    return vx if value is None else value


def select_trajectory(
    cfg: dict[str, Any],
    T_end: float,
    Ts: float,
    vx: float,
):
    t = np.arange(0.0, T_end + Ts, Ts)

    trajectory_type, preset_name, params = _resolve_trajectory_params(cfg)

    LOGGER.info(
        "Selected trajectory: %s | preset: %s",
        trajectory_type,
        preset_name,
    )
    LOGGER.debug("Trajectory parameters: %s", params)

    if trajectory_type == "sine_lane_change":
        psi_ref, X_ref, Y_ref = sine_lane_change(
            t,
            amp=params.get("amp", 3.0),
            period=params.get("period", 6.0),
            X_speed=_use_vx_when_none(params.get("X_speed"), vx),
        )


    elif trajectory_type == "constant_zero":
        psi_ref, X_ref, Y_ref = constant_zero(
            t,
            X_speed=_use_vx_when_none(params.get("X_speed"), vx),
        )


    elif trajectory_type == "long_wavy_highway":
        psi_ref, X_ref, Y_ref = long_wavy_highway(
            t,
            total_length=params.get("total_length"),
            base_speed=_use_vx_when_none(params.get("base_speed"), vx),
            A1=params.get("A1", 3.0),
            L1=params.get("L1", 60.0),
            A2=params.get("A2", 1.5),
            L2=params.get("L2", 25.0),
            A3=params.get("A3", 0.7),
            L3=params.get("L3", 12.0),
            phi2=params.get("phi2", 0.6),
            phi3=params.get("phi3", 1.7),
        )


    elif trajectory_type == "junction_90":
        psi_ref, X_ref, Y_ref = right_angle_junction(
            t,
            vx=_use_vx_when_none(params.get("vx"), vx),
            L_pre=params.get("L_pre", 25.0),
            R=params.get("R", 8.0),
            L_post=params.get("L_post", 25.0),
            clockwise=bool(params.get("clockwise", False)),
        )

    else:
        raise ValueError(f"Unhandled trajectory type: {trajectory_type!r}")

    return t, psi_ref, X_ref, Y_ref