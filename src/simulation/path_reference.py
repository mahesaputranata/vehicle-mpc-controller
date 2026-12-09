# src/simulation/path_reference.py
"""
Spatial (arc-length) reference for path tracking.

The reference trajectories are generated as time series at the nominal speed.
If the speed planner slows the vehicle down, a *time-indexed* reference point
runs ahead of the car, and at a corner that longitudinal lag is projected into
"lateral error". This class removes that coupling: at every step the vehicle
is projected onto the closest point of the path, and the curvature preview
for the MPC horizon is taken along arc length at the vehicle's own speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Projection:
    s: float            # arc length of the projected point [m]
    X: float            # projected point
    Y: float
    psi: float          # path heading at the projected point [rad]
    e_y: float          # signed lateral error (left of path positive) [m]
    on_path: bool       # False once the vehicle has passed the end of the path


class PathReference:
    def __init__(self, X_ref, Y_ref, psi_ref, v_ref=None,
                 search_back: float = 2.0, search_ahead: float = 25.0):
        X = np.asarray(X_ref, float).ravel()
        Y = np.asarray(Y_ref, float).ravel()
        psi = np.asarray(psi_ref, float).ravel()
        v = np.ones_like(X) if v_ref is None else np.asarray(v_ref, float).ravel()

        if not (len(X) == len(Y) == len(psi) == len(v)):
            raise ValueError("X_ref, Y_ref, psi_ref and v_ref must have equal length")

        # drop repeated points (e.g. trajectories clipped at their end)
        ds = np.hypot(np.diff(X), np.diff(Y))
        keep = np.concatenate([[True], ds > 1e-9])
        if keep.sum() < 2:
            raise ValueError("Reference path needs at least two distinct points")

        self.X, self.Y = X[keep], Y[keep]
        self.psi = np.unwrap(psi[keep])
        self.v = v[keep]
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.X), np.diff(self.Y)))])
        self.kappa = np.gradient(self.psi, self.s) if len(self.s) > 2 else np.zeros_like(self.s)
        self.length = float(self.s[-1])

        self.search_back = float(search_back)
        self.search_ahead = float(search_ahead)
        self._s_last = 0.0

    def reset(self, s0: float = 0.0) -> None:
        self._s_last = float(s0)

    def _project_segment(self, i, Xw, Yw, allow_extrapolate):
        dx, dy = self.X[i + 1] - self.X[i], self.Y[i + 1] - self.Y[i]
        L2 = dx * dx + dy * dy
        t = ((Xw - self.X[i]) * dx + (Yw - self.Y[i]) * dy) / L2
        t = max(t, 0.0) if allow_extrapolate else min(max(t, 0.0), 1.0)
        Xp, Yp = self.X[i] + t * dx, self.Y[i] + t * dy
        return t, Xp, Yp, np.hypot(Xw - Xp, Yw - Yp)

    def project(self, Xw: float, Yw: float, local: bool = True) -> Projection:
        """
        Closest point on the polyline. With local=True the search is limited
        to a window around the previous projection (monotone progress, avoids
        jumping to another branch of a self-intersecting path).
        """
        n_seg = len(self.s) - 1
        if local:
            lo = max(0, int(np.searchsorted(self.s, self._s_last - self.search_back)) - 1)
            hi = min(n_seg, int(np.searchsorted(self.s, self._s_last + self.search_ahead)) + 1)
        else:
            lo, hi = 0, n_seg
        lo = min(lo, n_seg - 1)   # vehicle far past the end: keep the last segment
        hi = max(hi, lo + 1)

        best = None
        for i in range(lo, hi):
            last = i == n_seg - 1
            t, Xp, Yp, d = self._project_segment(i, Xw, Yw, allow_extrapolate=last)
            if best is None or d < best[4]:
                best = (i, t, Xp, Yp, d)

        i, t, Xp, Yp, _ = best
        s = self.s[i] + t * (self.s[i + 1] - self.s[i])
        psi = float(np.interp(min(s, self.length), self.s, self.psi))
        e_y = -np.sin(psi) * (Xw - Xp) + np.cos(psi) * (Yw - Yp)

        self._s_last = s
        return Projection(s=s, X=Xp, Y=Yp, psi=psi, e_y=float(e_y),
                          on_path=bool(s < self.length - 1e-6))

    def curvature_at(self, s):
        """Path curvature at arc length(s); zero beyond the end of the path."""
        return np.interp(s, self.s, self.kappa, left=self.kappa[0], right=0.0)

    def speed_at(self, s):
        return np.interp(s, self.s, self.v)

    def yaw_rate_preview(self, s0: float, vx: float, Ts: float, hz: int) -> np.ndarray:
        """Reference yaw rate over the horizon: r_ref,i = vx * kappa(s0 + vx*Ts*i)."""
        vx = max(float(vx), 0.0)
        s_h = s0 + vx * Ts * np.arange(hz)
        return vx * self.curvature_at(s_h)
