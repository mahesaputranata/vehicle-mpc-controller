# src/controllers/baselines.py
"""
Non-MPC lateral controllers, for comparison with the MPC.

Both classes have the MPC's interface, so the same `Simulator`, plants
(own nonlinear model or CARLA), actuator limits, longitudinal controller and
KPIs are used for every controller:

    du, debug = ctrl.compute_control(x_lat, delta_prev, r_window, vx=...)

with x_lat = [e_y, vy, e_psi, r] and r_window the flattened (hz x 4)
yaw-rate reference preview (column 3). The simulator applies the same
steering-rate and steering-angle limits to every controller.

StanleyController   -- strong baseline. Stanley's lateral law (Hoffmann et
                       al. 2007) with yaw-rate damping, the same model-based
                       steady-state cornering feedforward the MPC uses, and
                       an integral on e_y with anti-windup. It is given the
                       same vehicle model and preview as the MPC, so the
                       comparison isolates what the optimisation adds.
CarlaPIDController  -- off-the-shelf baseline. A faithful port of CARLA
                       0.9.15's `VehiclePIDController` lateral loop as used
                       by `BasicAgent` / `LocalPlanner`: PID on the angle
                       between the heading and the direction to a waypoint
                       3 + 0.5*v m ahead, default gains (1.95, 0.05, 0.2),
                       steer change <= 0.1 per step, |steer| <= 0.8. It
                       needs the vehicle pose and the path, which the
                       simulator passes through `set_context`.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from src.controllers.mpc_controller import MODEL_MIN_VX, steady_state_cornering_gains


class StanleyController:
    """Stanley + yaw damping + model-based cornering feedforward + integral."""

    name = "stanley"

    def __init__(self, veh: Any, Ts: float, k_e: float = 2.0, k_psi: float = 1.0,
                 k_r: float = 0.1, k_i: float = 0.2, v_soft: float = 1.0,
                 ff_preview_s: float = 0.1, delta_max: float = 0.5236,
                 i_limit: float = 2.0, preview_steps: int = 25) -> None:
        if Ts <= 0:
            raise ValueError("Ts must be positive")
        self.veh, self.Ts = veh, float(Ts)
        self.k_e, self.k_psi, self.k_r, self.k_i = float(k_e), float(k_psi), float(k_r), float(k_i)
        self.v_soft = float(v_soft)
        self.ff_steps = int(round(float(ff_preview_s) / self.Ts))
        self.delta_max = float(delta_max)
        self.i_limit = float(i_limit)
        self.hz = max(int(preview_steps), self.ff_steps + 1)
        self.reset()

    def reset(self) -> None:
        self.i_ey = 0.0

    def _gains(self, vx: float) -> tuple[float, float, float]:
        return steady_state_cornering_gains(max(abs(vx), MODEL_MIN_VX), self.veh, self.Ts)

    def steering(self, x_lat: np.ndarray, r_window: np.ndarray, vx: float) -> tuple[float, dict]:
        e_y, _, e_psi, r = (float(v) for v in np.asarray(x_lat).reshape(4))
        r_ref = np.asarray(r_window, dtype=float).reshape(-1, 4)[:, 3]
        r_now, r_ff = float(r_ref[0]), float(r_ref[min(self.ff_steps, len(r_ref) - 1)])
        _, g_epsi, g_delta = self._gains(vx)

        delta_ff = g_delta * r_ff
        e_psi_t = e_psi - g_epsi * r_now            # heading error relative to steady sideslip
        delta_fb = (-self.k_psi * e_psi_t
                    - np.arctan2(self.k_e * e_y, abs(vx) + self.v_soft)
                    - self.k_r * (r - r_now)
                    - self.k_i * self.i_ey)
        delta = delta_ff + delta_fb
        return float(delta), {"delta_ff": delta_ff, "delta_fb": float(delta_fb), "i_ey": self.i_ey}

    def compute_control(self, x_lat, delta_prev, r_window, vx: float = 0.0):
        delta, dbg = self.steering(x_lat, r_window, vx)
        # integrate only while the steering is not saturated (anti-windup)
        if abs(delta) < 0.9 * self.delta_max:
            self.i_ey = float(np.clip(self.i_ey + float(np.asarray(x_lat)[0]) * self.Ts,
                                      -self.i_limit, self.i_limit))
        du = delta - float(np.asarray(delta_prev).reshape(-1)[0])
        return np.array([du]), dbg


class CarlaPIDController:
    """Port of CARLA 0.9.15 `PIDLateralController` + `VehiclePIDController` steering."""

    name = "carla_pid"

    def __init__(self, veh: Any, Ts: float, K_P: float = 1.95, K_I: float = 0.05,
                 K_D: float = 0.2, base_min_distance: float = 3.0, distance_ratio: float = 0.5,
                 sampling_radius: float = 2.0, max_steering: float = 0.8,
                 max_steer_deg: float = 70.0,
                 steering_curve: tuple = ((0.0, 1.0), (20.0, 0.9), (60.0, 0.8), (120.0, 0.7)),
                 preview_steps: int = 1) -> None:
        self.veh, self.Ts = veh, float(Ts)
        self.K_P, self.K_I, self.K_D = float(K_P), float(K_I), float(K_D)
        self.base_min_distance = float(base_min_distance)
        self.distance_ratio = float(distance_ratio)
        self.sampling_radius = float(sampling_radius)
        self.max_steering = float(max_steering)
        self.max_steer_rad = np.radians(float(max_steer_deg))
        self.curve = [tuple(map(float, p)) for p in steering_curve]
        self.hz = int(preview_steps)
        self._ctx = None
        self.reset()

    def reset(self) -> None:
        self._e_buffer: deque = deque(maxlen=10)
        self.past_steering = 0.0

    def set_context(self, state: np.ndarray, path: Any, proj: Any) -> None:
        self._ctx = (np.asarray(state, dtype=float), path, proj)

    def full_lock(self, v: float) -> float:
        """Road-wheel angle at steer = 1, CARLA's speed-dependent steering curve."""
        if not self.curve:
            return self.max_steer_rad
        kmh, f = zip(*self.curve)
        return self.max_steer_rad * float(np.interp(abs(v) * 3.6, kmh, f))

    def target_point(self, state: np.ndarray, path: Any, proj: Any) -> tuple[float, float]:
        """First route waypoint beyond min_distance. LocalPlanner pops waypoints
        (spaced sampling_radius) closer than 3 + 0.5*v, so the target is on
        average half a spacing beyond that distance."""
        v = abs(float(state[0]))
        look = self.base_min_distance + self.distance_ratio * v + 0.5 * self.sampling_radius
        s_t = proj.s + look
        if s_t <= path.length:
            return float(np.interp(s_t, path.s, path.X)), float(np.interp(s_t, path.s, path.Y))
        # past the end: continue straight along the final heading (zero curvature,
        # as the other controllers see it), instead of circling the last point
        extra = s_t - path.length
        psi_end = float(path.psi[-1])
        return float(path.X[-1] + extra * np.cos(psi_end)), float(path.Y[-1] + extra * np.sin(psi_end))

    def steering(self) -> tuple[float, dict]:
        if self._ctx is None:
            raise RuntimeError("CarlaPIDController needs set_context(state, path, proj) every step")
        state, path, proj = self._ctx
        vx, _, psi, _, Xw, Yw = state
        Xt, Yt = self.target_point(state, path, proj)
        # signed angle from heading to the target, positive = target to the left
        angle = float(np.arctan2(Yt - Yw, Xt - Xw) - psi)
        angle = float(np.arctan2(np.sin(angle), np.cos(angle)))
        self._e_buffer.append(angle)
        if len(self._e_buffer) >= 2:
            de = (self._e_buffer[-1] - self._e_buffer[-2]) / self.Ts
            ie = sum(self._e_buffer) * self.Ts
        else:
            de = ie = 0.0
        steer = float(np.clip(self.K_P * angle + self.K_D * de + self.K_I * ie, -1.0, 1.0))
        # VehiclePIDController: limited change per step, then magnitude limit
        steer = float(np.clip(steer, self.past_steering - 0.1, self.past_steering + 0.1))
        steer = float(np.clip(steer, -self.max_steering, self.max_steering))
        self.past_steering = steer
        # steer > 0 is a left turn in our frame (CARLA's sign is mirrored by the bridge)
        delta = steer * self.full_lock(vx)
        return delta, {"angle_to_target": angle, "steer": steer}

    def compute_control(self, x_lat, delta_prev, r_window, vx: float = 0.0):
        delta, dbg = self.steering()
        du = delta - float(np.asarray(delta_prev).reshape(-1)[0])
        return np.array([du]), dbg


def build_controller(kind: str, cfg: dict, veh: Any):
    """'mpc', 'stanley' or 'carla_pid', with parameters from cfg['baselines']."""
    from src.factories.controller_factories import build_mpc

    Ts = cfg["mpc"]["Ts"]
    params = dict(cfg.get("baselines", {}).get(kind, {}))
    if kind == "mpc":
        return build_mpc(cfg, veh)
    if kind == "stanley":
        params.setdefault("delta_max", cfg["mpc"]["delta_max"])
        return StanleyController(veh, Ts, **params)
    if kind == "carla_pid":
        return CarlaPIDController(veh, Ts, **params)
    raise ValueError(f"unknown controller {kind!r}")
