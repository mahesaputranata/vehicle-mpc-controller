# src/carla_bridge/scenarios.py
"""
CARLA test scenarios: town, route, speed and plant modifications.

Scenarios are defined in src/config/carla_scenarios.yaml. A route is either

    type: lane     follow the lane from a spawn point for `length` metres,
                   straightest option at junctions (the original SIL route)
    type: global   CARLA's GlobalRoutePlanner from spawn point `start` to
                   spawn point `end`, through junctions (turns, roundabouts)

optionally with a `lane_change` offset profile added on top (a double lane
change on a straight road). Routes with planner lane changes are rejected:
the planner models them as a jump to the neighbouring lane, which no
vehicle can follow.

The geometry helpers here are pure NumPy (tested without CARLA); `build_route`
needs a live `carla.Map`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_SCENARIO_FILE = "src/config/carla_scenarios.yaml"
CARLA_PYTHONAPI = r"C:/CARLA_0.9.15/WindowsNoEditor/PythonAPI/carla"


@dataclass
class Scenario:
    name: str
    town: str
    route: dict
    vx: float
    description: str = ""
    lane_change: dict | None = None
    friction_scale: float = 1.0
    planner: str = "model_1"
    extra: dict = field(default_factory=dict)


def load_scenarios(path: str = DEFAULT_SCENARIO_FILE) -> dict[str, Scenario]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    out = {}
    for name, d in raw["scenarios"].items():
        d = dict(d)
        out[name] = Scenario(name=name, town=d.pop("town"), route=d.pop("route"),
                             vx=float(d.pop("vx")), description=d.pop("description", ""),
                             lane_change=d.pop("lane_change", None),
                             friction_scale=float(d.pop("friction_scale", 1.0)),
                             planner=d.pop("planner", "model_1"), extra=d)
    return out


# ------------------------------------------------------------ pure geometry

def lane_change_offset(s: np.ndarray, offset: float, start: float, ramp: float,
                       hold: float) -> np.ndarray:
    """Lateral offset (left positive) of a double lane change along arc length s:
    0 -> `offset` over `ramp` metres (half-cosine), hold for `hold` metres, back
    to 0 over `ramp` metres. Continuous in value and slope."""
    if ramp <= 0:
        raise ValueError("ramp must be positive")
    s = np.asarray(s, dtype=float)
    o = np.zeros_like(s)
    up = (s >= start) & (s < start + ramp)
    o[up] = 0.5 * offset * (1 - np.cos(np.pi * (s[up] - start) / ramp))
    s_hold = start + ramp
    o[(s >= s_hold) & (s < s_hold + hold)] = offset
    s_down = s_hold + hold
    dn = (s >= s_down) & (s < s_down + ramp)
    o[dn] = 0.5 * offset * (1 + np.cos(np.pi * (s[dn] - s_down) / ramp))
    return o


def apply_lateral_offset(X: np.ndarray, Y: np.ndarray, psi: np.ndarray,
                         offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift a right-handed path sideways by offset(s) (left positive) and
    recompute the heading from the shifted geometry."""
    X2 = X - offset * np.sin(psi)
    Y2 = Y + offset * np.cos(psi)
    psi2 = np.arctan2(np.gradient(Y2), np.gradient(X2))
    return X2, Y2, np.unwrap(psi2)


def arc_length(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])


def check_route(X: np.ndarray, Y: np.ndarray, max_gap: float = 2.0) -> None:
    gaps = np.hypot(np.diff(X), np.diff(Y))
    if np.any(gaps > max_gap):
        i = int(np.argmax(gaps))
        raise ValueError(f"route has a {gaps[i]:.1f} m gap at point {i} (lane jump?)")


# ------------------------------------------------------------ CARLA routes

def _import_agents() -> None:
    if CARLA_PYTHONAPI not in sys.path and Path(CARLA_PYTHONAPI).exists():
        sys.path.insert(0, CARLA_PYTHONAPI)


def build_route(world_map: Any, sc: Scenario, spacing: float = 0.5):
    """Return (poses, start_transform). poses: CARLA (x, y, yaw_deg) list."""
    import carla  # noqa: F401  (only to fail early without the client)
    from .carla_plant import trace_route

    spawns = world_map.get_spawn_points()
    r = sc.route
    if r["type"] == "lane":
        poses, wp0 = trace_route(world_map, spawns[int(r["spawn"])], float(r["length"]), spacing)
        return poses, wp0.transform
    if r["type"] == "global":
        _import_agents()
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        from agents.navigation.local_planner import RoadOption

        grp = GlobalRoutePlanner(world_map, spacing)
        route = grp.trace_route(spawns[int(r["start"])].location, spawns[int(r["end"])].location)
        if any(opt in (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT) for _, opt in route):
            raise ValueError(f"{sc.name}: planner route contains a lane change")
        poses = [(wp.transform.location.x, wp.transform.location.y, wp.transform.rotation.yaw)
                 for wp, _ in route]
        return poses, route[0][0].transform
    raise ValueError(f"unknown route type {r['type']!r}")


def route_reference(world_map: Any, sc: Scenario, spacing: float = 0.5):
    """Right-handed reference arrays (X, Y, psi) and the start transform."""
    from .frames import route_arrays

    poses, start_tf = build_route(world_map, sc, spacing)
    X, Y, psi = route_arrays(poses)
    check_route(X, Y)
    if sc.lane_change:
        lc = sc.lane_change
        off = lane_change_offset(arc_length(X, Y), float(lc["offset"]), float(lc["start"]),
                                 float(lc["ramp"]), float(lc.get("hold", 0.0)))
        X, Y, psi = apply_lateral_offset(X, Y, psi, off)
    return X, Y, psi, start_tf
