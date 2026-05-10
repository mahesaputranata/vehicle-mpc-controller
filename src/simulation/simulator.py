# src/simulation/simulator.py

from __future__ import annotations

import logging
from typing import Any

import numpy as np


LOGGER = logging.getLogger(__name__)


def clamp(x: float, lo: float | None, hi: float | None) -> float:
    """
    Clamp a scalar value between optional lower and upper bounds.

    If either bound is None, that side is ignored.
    """
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def log_reference_debug(
    psi_ref: np.ndarray,
    psi_ref_dot: np.ndarray,
    ts: float,
) -> None:
    """Log reference yaw-rate information for debugging."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    LOGGER.debug("=== REFERENCE DEBUG ===")
    LOGGER.debug("psi_ref shape           : %s", psi_ref.shape)
    LOGGER.debug("psi_ref min/max         : [%.6f, %.6f]", np.min(psi_ref), np.max(psi_ref))
    LOGGER.debug("psi_ref_dot min/max     : [%.6f, %.6f]", np.min(psi_ref_dot), np.max(psi_ref_dot))
    LOGGER.debug("Ts                      : %.6f", ts)


def log_initial_mpc_debug(
    mpc: Any,
    r_window: np.ndarray,
) -> None:
    """Log MPC dimensions at the first simulation step."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    LOGGER.debug("=== INITIAL MPC DEBUG ===")
    LOGGER.debug("Q shape                 : %s", getattr(mpc.Q, "shape", None))
    LOGGER.debug("ny in MPC               : %s", getattr(mpc, "ny", None))
    LOGGER.debug("hz in MPC               : %s", getattr(mpc, "hz", None))
    LOGGER.debug("r_window length         : %d", len(r_window))
    LOGGER.debug(
        "expected r_window length: %d",
        int(mpc.ny) * int(mpc.hz),
    )


def log_turn_debug(
    k: int,
    u_prev: np.ndarray,
    x: np.ndarray,
    r_seq: np.ndarray,
    x_lat: np.ndarray,
) -> None:
    """Log lateral controller state occasionally after the vehicle has moved."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    LOGGER.debug("=== DEBUG AFTER TURN | k=%d ===", k)
    LOGGER.debug("delta_prev              : %.6f", u_prev[0])
    LOGGER.debug("state x                 : %s", np.array2string(x, precision=6))
    LOGGER.debug("ref first horizon       : %s", np.array2string(r_seq[0, :], precision=6))
    LOGGER.debug(
        "lateral error           : %s",
        np.array2string(x_lat - r_seq[0, :], precision=6),
    )


def log_analysis_debug(
    analysis: dict[str, float],
) -> None:
    """Log final simulation analysis metrics."""
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return

    LOGGER.debug("=== SIMULATION ANALYSIS ===")
    for key, value in analysis.items():
        LOGGER.debug("%-24s: %.6f", key, value)


class Simulator:
    """
    Closed-loop simulator for MPC vehicle trajectory tracking.
    """

    def __init__(
        self,
        mpc: Any,
        kp_long: float,
        Ts: float,
        plant: Any | None = None,
        dynamics_mode: str = "four_wheel_visual",
        render_mode: str = "four_wheel_visual",
        ddelta_min: float | None = None,
        ddelta_max: float | None = None,
        da_min: float | None = None,
        da_max: float | None = None,
        delta_min: float | None = None,
        delta_max: float | None = None,
        a_min: float | None = None,
        a_max: float | None = None,
        future_only_refs: bool = False,
    ) -> None:
        self.kp_long = float(kp_long)
        self.mpc = mpc
        self.plant = plant
        self.Ts = float(Ts)

        self.dynamics_mode = dynamics_mode
        self.render_mode = render_mode

        self.ddelta_min = ddelta_min
        self.ddelta_max = ddelta_max
        self.da_min = da_min
        self.da_max = da_max

        self.delta_min = delta_min
        self.delta_max = delta_max
        self.a_min = a_min
        self.a_max = a_max

        self.future_only_refs = future_only_refs

    def run(
        self,
        t: np.ndarray,
        x_dot_ref: np.ndarray,
        psi_ref: np.ndarray,
        X_ref: np.ndarray,
        Y_ref: np.ndarray,
        x0: np.ndarray,
        u0: tuple[float, float] = (0.0, 0.0),
        store_predictions: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, list[Any] | None, dict[str, Any]]:
        """
        Run the closed-loop MPC simulation.
        """
        if self.plant is None:
            raise ValueError("Simulator requires a plant instance, but plant=None was provided.")

        if hasattr(self.plant, "reset_debug_stats"):
            self.plant.reset_debug_stats()

        N = len(t)
        nx = 6
        hz = int(self.mpc.hz)

        X = np.zeros((N, nx), dtype=float)
        U = np.zeros((N, 2), dtype=float)

        X[0, :] = np.asarray(x0, dtype=float).reshape(-1)
        U[0, :] = np.asarray(u0, dtype=float).reshape(2)

        metrics = {
            "e_y": np.zeros(N),
            "e_psi": np.zeros(N),
            "vy": np.zeros(N),
            "yaw_rate": np.zeros(N),
            "delta": np.zeros(N),
            "acc": np.zeros(N),
        }

        Ypred_list = [] if store_predictions else None

        x = X[0, :].copy()
        u_prev = U[0, :].copy()

        psi_ref_dot = np.gradient(psi_ref, self.Ts)
        log_reference_debug(psi_ref, psi_ref_dot, self.Ts)

        LOGGER.info("Starting simulation with %d time steps", N)

        for k in range(N - 1):
            vx, vy, psi, r, Xw, Yw = x

            Xr = X_ref[k]
            Yr = Y_ref[k]
            psir = psi_ref[k]

            dx = Xw - Xr
            dy = Yw - Yr

            e_y = -np.sin(psir) * dx + np.cos(psir) * dy
            e_psi = np.arctan2(np.sin(psi - psir), np.cos(psi - psir))

            x_lat = np.array([e_y, vy, e_psi, r], dtype=float)

            r_seq = np.zeros((hz, 4), dtype=float)

            for i in range(hz):
                idx = min(k + i, len(psi_ref_dot) - 1)

                r_seq[i, 0] = 0.0
                r_seq[i, 1] = 0.0
                r_seq[i, 2] = 0.0
                r_seq[i, 3] = psi_ref_dot[idx]

            if X_ref[k] > 1.2 * X_ref[0] and k % 200 == 0:
                log_turn_debug(
                    k=k,
                    u_prev=u_prev,
                    x=x,
                    r_seq=r_seq,
                    x_lat=x_lat,
                )

            metrics["e_y"][k] = e_y
            metrics["e_psi"][k] = e_psi
            metrics["vy"][k] = vy
            metrics["yaw_rate"][k] = r

            r_window = r_seq.reshape(-1)

            if k == 0:
                log_initial_mpc_debug(self.mpc, r_window)

            delta_prev = np.array([u_prev[0]], dtype=float)

            du0, debug = self.mpc.compute_control(
                x_lat,
                delta_prev,
                r_window,
                vx=vx,
            )

            d_delta = float(du0[0])
            d_delta = clamp(d_delta, self.ddelta_min, self.ddelta_max)

            delta_cmd = u_prev[0] + d_delta
            delta_cmd = clamp(delta_cmd, self.delta_min, self.delta_max)

            vx_ref = x_dot_ref[k]
            vx_current = x[0]

            a_cmd = self.kp_long * (vx_ref - vx_current)
            a_cmd = clamp(a_cmd, self.a_min, self.a_max)

            u_cmd = np.array([delta_cmd, a_cmd], dtype=float)

            metrics["delta"][k] = u_cmd[0]
            metrics["acc"][k] = u_cmd[1]

            x, acc = self.plant.step(
                x,
                delta=u_cmd[0],
                a=u_cmd[1],
            )

            X[k + 1, :] = x
            U[k + 1, :] = u_cmd
            u_prev = u_cmd

            if store_predictions and Ypred_list is not None:
                Ypred_list.append(None)

        vx, vy, psi, r, Xw, Yw = x

        Xr = X_ref[-1]
        Yr = Y_ref[-1]
        psir = psi_ref[-1]

        dx = Xw - Xr
        dy = Yw - Yr

        metrics["e_y"][-1] = -np.sin(psir) * dx + np.cos(psir) * dy
        metrics["e_psi"][-1] = np.arctan2(np.sin(psi - psir), np.cos(psi - psir))
        metrics["vy"][-1] = vy
        metrics["yaw_rate"][-1] = r
        metrics["delta"][-1] = u_prev[0]
        metrics["acc"][-1] = u_prev[1]

        analysis = {
            "RMSE_e_y": float(np.sqrt(np.mean(metrics["e_y"] ** 2))),
            "RMSE_e_psi": float(np.sqrt(np.mean(metrics["e_psi"] ** 2))),
            "max_e_y": float(np.max(np.abs(metrics["e_y"]))),
            "max_e_psi": float(np.max(np.abs(metrics["e_psi"]))),
            "max_delta": float(np.max(np.abs(metrics["delta"]))),
            "max_yaw_rate": float(np.max(np.abs(metrics["yaw_rate"]))),
            "mean_delta": float(np.mean(np.abs(metrics["delta"]))),
            "mean_acc": float(np.mean(np.abs(metrics["acc"]))),
        }

        delta_rate = np.diff(metrics["delta"]) / self.Ts

        analysis["max_delta_rate"] = float(np.max(np.abs(delta_rate)))
        analysis["mean_delta_rate"] = float(np.mean(np.abs(delta_rate)))

        if self.delta_max is not None and self.delta_max != 0:
            analysis["delta_saturation_ratio"] = float(
                np.mean(np.abs(metrics["delta"]) >= 0.99 * abs(self.delta_max))
            )
        else:
            analysis["delta_saturation_ratio"] = 0.0

        log_analysis_debug(analysis)

        plant_debug_stats = {}

        if hasattr(self.plant, "get_debug_stats"):
            plant_debug_stats = self.plant.get_debug_stats()

        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug("=== PLANT DEBUG STATS ===")
            for key, value in plant_debug_stats.items():
                LOGGER.debug("%-28s: %d", key, value)

        meta = {
            "render_mode": self.render_mode,
            "dynamics_mode": self.dynamics_mode,
            "Ts": self.Ts,
            "wheel_len": 0.6,
            "analysis": analysis,
            "metrics": metrics,
            "plant_debug_stats": plant_debug_stats,
        }

        LOGGER.info("Simulation finished successfully")

        return X, U, Ypred_list, meta