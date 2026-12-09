# src/analysis/sysid.py
"""
Identify the controller's bicycle-model parameters from driving data.

Model (the MPC's prediction model, body frame):

    vy' = (Caf*a_f + Car*a_r) / m - vx*r
    r'  = (lf*Caf*a_f - lr*Car*a_r) / Iz
    a_f = delta - (vy + lf*r)/vx,   a_r = -(vy - lr*r)/vx

m, lf and lr are taken as known (CARLA reports them); Caf, Car and Iz are
fitted. The fit is *output-error*: short windows of the log are simulated
from their measured initial state with the measured steering, and the
predicted vy and r at the end of each window are compared with the
measurement. This is what the delay predictor and the MPC need (prediction
over tens to hundreds of milliseconds), and unlike an equation-error fit it
does not differentiate noisy yaw-rate data. With uncertain lf / lr, Caf and
Car are not separable very well from closed-loop data; the motion prediction
still is, and that is what is validated (R^2 at the window end).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class SysIdResult:
    Caf: float
    Car: float
    Iz: float
    r2_vy: float
    r2_r: float
    windows: int


def _windows(logs, horizon, stride, min_vx):
    segs = []
    for x, delta in logs:
        x = np.asarray(x, float)
        delta = np.asarray(delta, float)
        for k0 in range(0, len(x) - horizon - 1, stride):
            if x[k0:k0 + horizon + 1, 0].min() > min_vx:
                segs.append((x[k0:k0 + horizon + 1], delta[k0:k0 + horizon]))
    return segs


def simulate_window(xs, ds, Caf, Car, Iz, m, lf, lr, Ts):
    """vy, r after len(ds) steps from xs[0] with steering ds and measured vx."""
    vy, r = float(xs[0, 1]), float(xs[0, 3])
    for k in range(len(ds)):
        vx = xs[k, 0]
        af = ds[k] - (vy + lf * r) / vx
        ar = -(vy - lr * r) / vx
        vy, r = (vy + Ts * ((Caf * af + Car * ar) / m - vx * r),
                 r + Ts * (lf * Caf * af - lr * Car * ar) / Iz)
    return vy, r


def fit_bicycle_output_error(logs, m: float, lf: float, lr: float, Ts: float,
                             horizon: int = 25, stride: int = 10, min_vx: float = 5.0,
                             init=(40000.0, 60000.0, 2000.0),
                             scale=(0.1, 0.05)) -> SysIdResult:
    """
    logs: list of (x, delta) with x the (N, 6) plant state [vx, vy, psi, r, X, Y]
    and delta the (>= N-1,) road-wheel angle actually applied at each step.
    scale: normalisation of the vy [m/s] and r [rad/s] errors.
    """
    segs = _windows(logs, horizon, stride, min_vx)
    if len(segs) < 10:
        raise ValueError(f"only {len(segs)} usable windows; need more data above {min_vx} m/s")
    sy, sr = scale

    def residuals(p):
        Caf, Car, Iz = np.exp(p)
        e = np.empty((len(segs), 2))
        for i, (xs, ds) in enumerate(segs):
            vy, r = simulate_window(xs, ds, Caf, Car, Iz, m, lf, lr, Ts)
            e[i] = ((vy - xs[-1, 1]) / sy, (r - xs[-1, 3]) / sr)
        return e

    def cost(p):
        return float(np.mean(residuals(p) ** 2))

    best = None
    for iz0 in (0.25, 0.5, 1.0, 2.0):          # a few starts: the cost is not convex in Iz
        p0 = np.log([init[0], init[1], init[2] * iz0])
        res = minimize(cost, p0, method="Nelder-Mead",
                       options={"maxiter": 800, "xatol": 1e-4, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    Caf, Car, Iz = np.exp(best.x)
    e = residuals(best.x)
    meas = np.array([(xs[-1, 1] / sy, xs[-1, 3] / sr) for xs, _ in segs])
    r2 = 1.0 - (e ** 2).sum(0) / ((meas - meas.mean(0)) ** 2).sum(0)
    return SysIdResult(float(Caf), float(Car), float(Iz), float(r2[0]), float(r2[1]), len(segs))
