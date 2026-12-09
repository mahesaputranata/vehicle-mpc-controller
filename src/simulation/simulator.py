# src/simulation/simulator.py

from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np

from src.controllers.delay_compensation import predict_through_delay
from src.simulation.path_reference import PathReference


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
        reference_mode: str = "path",
        measurement_noise: dict[str, float] | None = None,
        noise_seed: int | None = None,
        actuator_delay_steps: int = 0,
        delay_compensation_steps: int = 0,
    ) -> None:
        """
        reference_mode:
            "path" -> reference = closest point on the path; speed reference
                      and curvature preview indexed by arc length (default).
            "time" -> legacy behaviour: reference point k is the k-th sample of
                      the time-parameterised trajectory. Kept for comparison;
                      it couples longitudinal lag into lateral error whenever
                      the vehicle is slower than the nominal trajectory speed.
        measurement_noise:
            standard deviations of zero-mean Gaussian noise added to the state
            the controller sees, keys in {"X", "Y", "psi", "vx", "vy", "r"}
            (m, rad, m/s, rad/s). The plant and all KPIs use the true state.
        actuator_delay_steps:
            pure transport delay on the steering command, in control periods.
            The plant receives the command issued this many steps earlier.
        delay_compensation_steps:
            delay (in control periods) the controller *assumes* and compensates
            by predicting the state forward over its in-flight commands
            (see src/controllers/delay_compensation.py). 0 disables it. It need
            not equal actuator_delay_steps: a mismatch models an uncertain delay.
        """
        if reference_mode not in ("path", "time"):
            raise ValueError(f"reference_mode must be 'path' or 'time', got {reference_mode!r}")
        self.reference_mode = reference_mode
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

        self.measurement_noise = dict(measurement_noise or {})
        unknown = set(self.measurement_noise) - set(self._STATE_INDEX)
        if unknown:
            raise ValueError(f"Unknown measurement_noise keys: {sorted(unknown)}")
        self.noise_seed = noise_seed
        if int(actuator_delay_steps) < 0:
            raise ValueError("actuator_delay_steps must be >= 0")
        self.actuator_delay_steps = int(actuator_delay_steps)
        if int(delay_compensation_steps) < 0:
            raise ValueError("delay_compensation_steps must be >= 0")
        self.delay_compensation_steps = int(delay_compensation_steps)

    _STATE_INDEX = {"vx": 0, "vy": 1, "psi": 2, "r": 3, "X": 4, "Y": 5}

    def _measure(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.measurement_noise:
            return x
        x_meas = x.copy()
        for key, sigma in self.measurement_noise.items():
            if sigma > 0:
                x_meas[self._STATE_INDEX[key]] += rng.normal(0.0, sigma)
        return x_meas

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
            "path_dist": np.zeros(N),     # signed distance to closest path point
            "s": np.zeros(N),             # arc-length progress
            "on_path": np.zeros(N, dtype=bool),
            "x_dot_ref": np.zeros(N),
            "mpc_cost": np.full(N, np.nan),  # optimal MPC objective J*(x_k)
            "delta_applied": np.zeros(N),    # steering the plant actually received
            "e_y_meas": np.zeros(N),         # lateral error as seen by the controller
        }

        # truth projection (KPIs) and controller projection (noisy measurement)
        path = PathReference(X_ref, Y_ref, psi_ref, v_ref=x_dot_ref)
        path.reset(0.0)
        noisy = bool(self.measurement_noise)
        path_ctrl = PathReference(X_ref, Y_ref, psi_ref, v_ref=x_dot_ref) if noisy else path
        path_ctrl.reset(0.0)
        rng = np.random.default_rng(self.noise_seed)
        # steering commands in flight; the plant applies the oldest one
        steer_queue = deque([float(U[0, 0])] * self.actuator_delay_steps)
        # the controller's own record of its last commands (oldest first)
        dc = self.delay_compensation_steps
        cmd_history = deque([float(U[0, 0])] * dc, maxlen=max(dc, 1))
        if hasattr(self.mpc, "reset"):
            self.mpc.reset()

        Ypred_list = [] if store_predictions else None

        x = X[0, :].copy()
        u_prev = U[0, :].copy()

        psi_ref_dot = np.gradient(psi_ref, self.Ts)
        log_reference_debug(psi_ref, psi_ref_dot, self.Ts)

        LOGGER.info("Starting simulation with %d time steps", N)

        def errors(state, path_obj, k):
            """Lateral/heading error, path heading, projection for a given state."""
            _, _, psi_s, _, Xs, Ys = state
            proj_s = path_obj.project(Xs, Ys)
            if self.reference_mode == "path":
                psir_s, e_y_s = proj_s.psi, proj_s.e_y
            else:
                psir_s = psi_ref[k]
                e_y_s = -np.sin(psir_s) * (Xs - X_ref[k]) + np.cos(psir_s) * (Ys - Y_ref[k])
            e_psi_s = np.arctan2(np.sin(psi_s - psir_s), np.cos(psi_s - psir_s))
            return e_y_s, e_psi_s, proj_s

        for k in range(N - 1):
            vx, vy, psi, r, Xw, Yw = x

            # truth (for KPIs)
            e_y, e_psi, proj = errors(x, path, k)

            # what the controller sees
            if noisy:
                xm = self._measure(x, rng)
                e_y_m, e_psi_m, proj_m = errors(xm, path_ctrl, k)
            else:
                xm, e_y_m, e_psi_m, proj_m = x, e_y, e_psi, proj
            vx_m = xm[0]

            # yaw-rate reference over [delay window | MPC horizon]
            r_seq = np.zeros((hz, 4), dtype=float)
            if self.reference_mode == "path":
                r_all = path_ctrl.yaw_rate_preview(proj_m.s, vx_m, self.Ts, hz + dc)
                vx_ref = float(path_ctrl.speed_at(proj_m.s))
            else:
                idx = np.minimum(k + np.arange(hz + dc), len(psi_ref_dot) - 1)
                r_all = psi_ref_dot[idx]
                vx_ref = x_dot_ref[k]
            r_seq[:, 3] = r_all[dc:]

            x_lat = np.array([e_y_m, xm[1], e_psi_m, xm[3]], dtype=float)
            metrics["e_y_meas"][k] = e_y_m
            if dc > 0:
                x_lat = predict_through_delay(
                    x_lat, list(cmd_history), r_all[:dc],
                    self.mpc.model_speed(vx_m) if hasattr(self.mpc, "model_speed") else vx_m,
                    self.mpc.veh, self.Ts,
                )

            metrics["path_dist"][k] = proj.e_y
            metrics["s"][k] = proj.s
            metrics["on_path"][k] = proj.on_path
            metrics["x_dot_ref"][k] = vx_ref

            if k % 200 == 0 and X_ref[min(k, len(X_ref) - 1)] > 1.2 * X_ref[0]:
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

            if k == 0 and hasattr(self.mpc, "ny"):
                log_initial_mpc_debug(self.mpc, r_window)

            # controllers that steer from the pose and the path geometry
            # (e.g. CARLA's waypoint PID) get them here, as measured
            if hasattr(self.mpc, "set_context"):
                self.mpc.set_context(xm, path_ctrl, proj_m)

            delta_prev = np.array([u_prev[0]], dtype=float)

            du0, debug = self.mpc.compute_control(
                x_lat,
                delta_prev,
                r_window,
                vx=vx_m,
            )

            metrics["mpc_cost"][k] = float(getattr(self.mpc, "last_cost", np.nan))

            d_delta = float(du0[0])
            d_delta = clamp(d_delta, self.ddelta_min, self.ddelta_max)

            delta_cmd = u_prev[0] + d_delta
            delta_cmd = clamp(delta_cmd, self.delta_min, self.delta_max)

            vx_current = vx_m

            a_cmd = self.kp_long * (vx_ref - vx_current)
            a_cmd = clamp(a_cmd, self.a_min, self.a_max)

            u_cmd = np.array([delta_cmd, a_cmd], dtype=float)

            metrics["delta"][k] = u_cmd[0]
            metrics["acc"][k] = u_cmd[1]

            if dc > 0:
                cmd_history.append(delta_cmd)
            if self.actuator_delay_steps > 0:
                steer_queue.append(delta_cmd)
                delta_applied = steer_queue.popleft()
            else:
                delta_applied = delta_cmd
            metrics["delta_applied"][k] = delta_applied

            x, acc = self.plant.step(
                x,
                delta=delta_applied,
                a=u_cmd[1],
            )

            X[k + 1, :] = x
            U[k + 1, :] = u_cmd
            u_prev = u_cmd

            if store_predictions and Ypred_list is not None:
                Ypred_list.append(None)

        vx, vy, psi, r, Xw, Yw = x

        proj = path.project(Xw, Yw)
        if self.reference_mode == "path":
            psir, e_y_last = proj.psi, proj.e_y
        else:
            psir = psi_ref[-1]
            e_y_last = -np.sin(psir) * (Xw - X_ref[-1]) + np.cos(psir) * (Yw - Y_ref[-1])

        metrics["e_y"][-1] = e_y_last
        metrics["e_psi"][-1] = np.arctan2(np.sin(psi - psir), np.cos(psi - psir))
        metrics["path_dist"][-1] = proj.e_y
        metrics["s"][-1] = proj.s
        metrics["on_path"][-1] = proj.on_path
        metrics["x_dot_ref"][-1] = metrics["x_dot_ref"][-2] if N > 1 else x_dot_ref[-1]
        metrics["vy"][-1] = vy
        metrics["yaw_rate"][-1] = r
        metrics["delta"][-1] = u_prev[0]
        metrics["delta_applied"][-1] = metrics["delta_applied"][-2] if N > 1 else u_prev[0]
        metrics["e_y_meas"][-1] = metrics["e_y"][-1]
        metrics["acc"][-1] = u_prev[1]

        # KPIs are evaluated only while the vehicle is still on the path:
        # time spent driving past the end of a short path would otherwise
        # dilute every RMSE value.
        mask = metrics["on_path"] if np.any(metrics["on_path"]) else np.ones(N, dtype=bool)

        def rms(v):
            return float(np.sqrt(np.mean(v[mask] ** 2)))

        def amax(v):
            return float(np.max(np.abs(v[mask])))

        analysis = {
            "RMSE_e_y": rms(metrics["e_y"]),
            "RMSE_path_dist": rms(metrics["path_dist"]),
            "RMSE_e_psi": rms(metrics["e_psi"]),
            "max_e_y": amax(metrics["e_y"]),
            "max_path_dist": amax(metrics["path_dist"]),
            "max_e_psi": amax(metrics["e_psi"]),
            "max_delta": amax(metrics["delta"]),
            "max_yaw_rate": amax(metrics["yaw_rate"]),
            "mean_delta": float(np.mean(np.abs(metrics["delta"][mask]))),
            "mean_acc": float(np.mean(np.abs(metrics["acc"][mask]))),
            "on_path_fraction": float(np.mean(mask)),
            "path_completed": float(not metrics["on_path"][-1]),
        }

        delta_rate = np.diff(metrics["delta"]) / self.Ts
        rate_mask = mask[:-1]
        analysis["max_delta_rate"] = float(np.max(np.abs(delta_rate[rate_mask])))
        analysis["mean_delta_rate"] = float(np.mean(np.abs(delta_rate[rate_mask])))

        if self.delta_max is not None and self.delta_max != 0:
            analysis["delta_saturation_ratio"] = float(
                np.mean(np.abs(metrics["delta"][mask]) >= 0.99 * abs(self.delta_max))
            )
        else:
            analysis["delta_saturation_ratio"] = 0.0

        analysis["qp_fail_count"] = float(getattr(self.mpc, "qp_fail_count", 0))

        log_analysis_debug(analysis)

        plant_debug_stats = {}

        if hasattr(self.plant, "get_debug_stats"):
            plant_debug_stats = self.plant.get_debug_stats()

        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug("=== PLANT DEBUG STATS ===")
            for key, value in plant_debug_stats.items():
                LOGGER.debug("%-28s: %d", key, value)

        meta = {
            "reference_mode": self.reference_mode,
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