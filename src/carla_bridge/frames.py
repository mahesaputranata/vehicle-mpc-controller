# src/carla_bridge/frames.py
"""
Frame conventions and actuator mapping between CARLA and this project.

This module deliberately does not import `carla`, so it is unit-tested in CI
without a simulator.

CARLA (Unreal Engine) uses a LEFT-handed frame: x forward, y to the RIGHT,
z up, and yaw grows clockwise seen from above (degrees). This project uses the
usual RIGHT-handed vehicle-dynamics frame: X forward, Y to the LEFT, psi
counter-clockwise (radians). The mapping is a mirror about the x axis:

    X = x,   Y = -y,   psi = -radians(yaw),   r = -radians(omega_z)

Steering: a positive road-wheel angle delta turns LEFT in this project; in
CARLA a positive `steer` turns RIGHT, and `steer` is normalised by the wheel's
maximum steering angle, which CARLA additionally scales with speed through the
vehicle's `steering_curve`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------- pose / twist

def carla_pose_to_rh(x: float, y: float, yaw_deg: float) -> tuple[float, float, float]:
    """CARLA (x, y, yaw[deg]) -> right-handed (X, Y, psi[rad])."""
    return float(x), -float(y), -np.radians(float(yaw_deg))


def rh_pose_to_carla(X: float, Y: float, psi: float) -> tuple[float, float, float]:
    """Right-handed (X, Y, psi[rad]) -> CARLA (x, y, yaw[deg])."""
    return float(X), -float(Y), -np.degrees(float(psi))


def carla_velocity_to_body(vx_world: float, vy_world: float, psi: float) -> tuple[float, float]:
    """
    CARLA world velocity (left-handed, m/s) -> body-frame (vx, vy) in the
    right-handed convention (vy positive to the left). `psi` is the
    right-handed heading from `carla_pose_to_rh`.
    """
    Vx, Vy = float(vx_world), -float(vy_world)
    c, s = np.cos(psi), np.sin(psi)
    return c * Vx + s * Vy, -s * Vx + c * Vy


def carla_yaw_rate_to_rh(omega_z_deg: float) -> float:
    """CARLA angular velocity about z (deg/s, clockwise positive) -> r (rad/s, CCW positive)."""
    return -np.radians(float(omega_z_deg))


def state_from_carla(x: float, y: float, yaw_deg: float,
                     vx_world: float, vy_world: float, omega_z_deg: float) -> np.ndarray:
    """Build the plant state [vx, vy, psi, r, X, Y] used by `Simulator`."""
    X, Y, psi = carla_pose_to_rh(x, y, yaw_deg)
    vx, vy = carla_velocity_to_body(vx_world, vy_world, psi)
    r = carla_yaw_rate_to_rh(omega_z_deg)
    return np.array([vx, vy, psi, r, X, Y], dtype=float)


# ------------------------------------------------------------------ steering

def steering_curve_factor(curve: Sequence[tuple[float, float]], speed_mps: float) -> float:
    """
    Evaluate CARLA's `steering_curve` (pairs of [speed km/h, multiplier]) at the
    given speed with linear interpolation, clamped at both ends. An empty curve
    means no speed dependence.
    """
    if not curve:
        return 1.0
    pts = sorted((float(v), float(m)) for v, m in curve)
    v_kmh = abs(float(speed_mps)) * 3.6
    xs, ys = zip(*pts)
    return float(np.interp(v_kmh, xs, ys))


def steer_command(delta: float, max_steer_rad: float, curve_factor: float = 1.0) -> float:
    """
    Road-wheel angle delta [rad, left positive] -> CARLA `steer` in [-1, 1]
    (right positive). `max_steer_rad * curve_factor` is the wheel angle CARLA
    produces for |steer| = 1 at the current speed.
    """
    full_lock = float(max_steer_rad) * float(curve_factor)
    if full_lock <= 0.0:
        raise ValueError("max steering angle must be positive")
    return float(np.clip(-float(delta) / full_lock, -1.0, 1.0))


# -------------------------------------------------------------- longitudinal

@dataclass
class LongitudinalMapper:
    """
    Low-level acceleration tracking: a_cmd [m/s^2] -> (throttle, brake).

    The MPC/speed loop outputs a desired acceleration, as a real ADAS stack
    would hand to the powertrain ECU. CARLA only takes pedal positions, so this
    maps acceleration to pedals with a feed-forward gain plus an integrator on
    the acceleration error (which absorbs drag, rolling resistance, gearbox and
    slope). Gains are deliberately soft; they are not part of the MPC design.
    """

    throttle_per_mps2: float = 0.12   # feed-forward throttle per m/s^2
    brake_per_mps2: float = 0.11      # feed-forward brake per m/s^2 of deceleration
    ki: float = 0.08                  # integral gain on acceleration error [1/(m/s^2 s)]
    coast_band: float = 0.15          # |a_cmd| below this -> neither pedal
    i_limit: float = 0.5
    _integral: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._integral = 0.0

    def __call__(self, a_cmd: float, a_meas: float, Ts: float) -> tuple[float, float]:
        a_cmd = float(a_cmd)
        self._integral = float(np.clip(self._integral + self.ki * (a_cmd - float(a_meas)) * Ts,
                                       -self.i_limit, self.i_limit))
        u = self._integral
        if a_cmd > self.coast_band:
            u += self.throttle_per_mps2 * a_cmd
        elif a_cmd < -self.coast_band:
            u += self.brake_per_mps2 * a_cmd
        if u >= 0.0:
            return float(min(u, 1.0)), 0.0
        return 0.0, float(min(-u, 1.0))


# --------------------------------------------------------------------- route

def route_arrays(poses: Iterable[tuple[float, float, float]],
                 min_spacing: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    CARLA waypoint poses (x, y, yaw_deg) -> right-handed reference arrays
    (X_ref, Y_ref, psi_ref) with psi unwrapped and duplicate points removed.
    """
    pts = [carla_pose_to_rh(*p) for p in poses]
    if len(pts) < 2:
        raise ValueError("a route needs at least two poses")
    keep = [pts[0]]
    for p in pts[1:]:
        if np.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) > min_spacing:
            keep.append(p)
    arr = np.asarray(keep, dtype=float)
    return arr[:, 0], arr[:, 1], np.unwrap(arr[:, 2])


def total_heading_change(psi: np.ndarray) -> float:
    """Sum of |dpsi| along a route [rad]; used to pick a route with curves."""
    return float(np.sum(np.abs(np.diff(np.unwrap(np.asarray(psi, dtype=float))))))
