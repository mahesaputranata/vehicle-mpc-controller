# src/analysis/stability.py
"""
Stability analysis of the lateral MPC.

Three levels of evidence, from rigorous-but-local to empirical-but-nonlinear:

1. Linear certificate (per speed)
   With no active constraint the MPC is a linear state feedback
   Δδ = -K x_aug. For each speed we compute the closed-loop matrix
   A_cl = A_aug - B_aug K, its spectral radius, and a quadratic Lyapunov
   function V(x) = x' P x from  A_cl' P A_cl - P = -W  (W > 0).
   P > 0 with this equation is a proof of exponential stability of the
   nominal linear closed loop. We repeat the eigenvalue check with
   cornering stiffness mismatched by ±30% (same K) as a robustness check.

2. Lyapunov decrease on the nonlinear plant (regulation)
   With a DARE terminal cost, V(x) = x' P_dare x is the optimal cost-to-go of
   the unconstrained problem and decreases by exactly the stage cost
   l(x, Δu) = x'Q_aug x + Δu'RΔu on the nominal model. On the real
   nonlinear plant (tyre saturation, trig coupling, constraints) we log V
   along closed-loop trajectories that start off the path and check the
   decrease condition V(k+1) - V(k) < 0 step by step.

3. Empirical region of attraction
   A grid of initial lateral / heading errors is simulated on the nonlinear
   plant and classified as converged-with-monotone-V, converged, or failed.

Levels 2 and 3 are simulation evidence, not proofs: they say where the
certificate from level 1 survives the nonlinearities and constraints.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.linalg as sla

from src.controllers.mpc_controller import (
    augment,
    dare_terminal_cost,
    lateral_error_model_discrete,
)
from src.factories.controller_factories import build_mpc
from src.models.nonlinear_plant import NonlinearPlant
from src.simulation.simulator import Simulator


LOGGER = logging.getLogger(__name__)

# Lyapunov decrease is only checked while the candidate is above this fraction
# of its initial value. Below it, changes are dominated by QP solver tolerance
# (practical stability: the error has already decayed by 4 orders of magnitude).
NOISE_FLOOR = 1e-4

# status codes for the region-of-attraction grid. ROA_FAILED means "not settled
# within the simulated horizon" (|e_y| < 0.05 m, |e_psi| < 0.01 rad over the
# last second); divergence is reported separately via V_end / V0.
ROA_FAILED, ROA_CONVERGED, ROA_MONOTONE = 0, 1, 2


# --------------------------------------------------------------------------- #
# 1. Linear certificate
# --------------------------------------------------------------------------- #
@dataclass
class LinearStabilityResult:
    vx: float
    spectral_radius: float
    eigenvalues: np.ndarray
    P_min_eig: float
    lyapunov_residual: float
    K: np.ndarray
    gain_diff_to_lqr: float
    rho_stiffness_low: float
    rho_stiffness_high: float

    @property
    def stable(self) -> bool:
        return self.spectral_radius < 1.0 and self.P_min_eig > 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "vx": self.vx,
            "spectral_radius": self.spectral_radius,
            "stable": self.stable,
            "P_min_eig": self.P_min_eig,
            "lyapunov_residual": self.lyapunov_residual,
            "K": self.K.ravel().tolist(),
            "gain_diff_to_lqr": self.gain_diff_to_lqr,
            "rho_stiffness_-30%": self.rho_stiffness_low,
            "rho_stiffness_+30%": self.rho_stiffness_high,
            "eigenvalues_real": self.eigenvalues.real.tolist(),
            "eigenvalues_imag": self.eigenvalues.imag.tolist(),
        }


def _scaled_vehicle(veh, stiffness_scale):
    v = copy.copy(veh)
    v.Caf = veh.Caf * stiffness_scale
    v.Car = veh.Car * stiffness_scale
    return v


def linear_stability(mpc, vx: float, mismatch: float = 0.3) -> LinearStabilityResult:
    K, A_aug, B_aug = mpc.unconstrained_gain(vx)
    A_cl = A_aug - B_aug @ K
    eig = np.linalg.eigvals(A_cl)
    rho = float(np.max(np.abs(eig)))

    C_aug = np.hstack([np.eye(4), np.zeros((4, 1))])
    W = C_aug.T @ mpc.Q @ C_aug + K.T @ mpc.R @ K + 1e-9 * np.eye(A_cl.shape[0])
    # solve_discrete_lyapunov(a, q) solves a X a' - X + q = 0  ->  a = A_cl'
    P = sla.solve_discrete_lyapunov(A_cl.T, W)
    P = 0.5 * (P + P.T)
    residual = float(np.max(np.abs(A_cl.T @ P @ A_cl - P + W)) / max(np.max(np.abs(W)), 1e-12))

    vx_m = mpc.model_speed(vx)
    Ad, Bd = lateral_error_model_discrete(vx_m, mpc.veh, mpc.Ts)
    P_lqr = dare_terminal_cost(Ad, Bd, np.eye(4), mpc.Q, mpc.R)
    K_lqr = np.linalg.solve(mpc.R + B_aug.T @ P_lqr @ B_aug, B_aug.T @ P_lqr @ A_aug)
    gain_diff = float(np.linalg.norm(K - K_lqr) / max(np.linalg.norm(K_lqr), 1e-12))

    def rho_mismatch(scale):
        Ad_p, Bd_p = lateral_error_model_discrete(vx_m, _scaled_vehicle(mpc.veh, scale), mpc.Ts)
        A_p, B_p, _ = augment(Ad_p, Bd_p, np.eye(4))
        return float(np.max(np.abs(np.linalg.eigvals(A_p - B_p @ K))))

    return LinearStabilityResult(
        vx=float(vx), spectral_radius=rho, eigenvalues=eig,
        P_min_eig=float(np.linalg.eigvalsh(P).min()), lyapunov_residual=residual,
        K=K, gain_diff_to_lqr=gain_diff,
        rho_stiffness_low=rho_mismatch(1.0 - mismatch),
        rho_stiffness_high=rho_mismatch(1.0 + mismatch),
    )


def linear_stability_sweep(mpc, speeds) -> list[LinearStabilityResult]:
    return [linear_stability(mpc, vx) for vx in speeds]


# --------------------------------------------------------------------------- #
# 2. Lyapunov decrease on the nonlinear plant
# --------------------------------------------------------------------------- #
@dataclass
class RegulationResult:
    vx: float
    e_y0: float
    e_psi0: float
    t: np.ndarray
    V: np.ndarray
    dV: np.ndarray
    stage_cost: np.ndarray
    e_y: np.ndarray
    e_psi: np.ndarray
    J: np.ndarray                 # MPC value function J*(x_k) along the run
    J_decrease_fraction: float    # share of steps (above noise floor) with J*(k+1) < J*(k)
    J_max_relative_increase: float
    converged: bool
    decrease_fraction: float      # share of steps (above noise floor) with V(k+1) < V(k)
    decrease_ratio_median: float  # median of -dV / l  (1.0 = nominal LQR decrease)
    max_relative_increase: float  # worst V(k+1)/V(k) - 1
    delta_saturation_ratio: float
    slip_clips_front: int
    extra: dict = field(default_factory=dict)

    @property
    def status(self) -> int:
        if not self.converged:
            return ROA_FAILED
        return ROA_MONOTONE if self.J_decrease_fraction >= 0.99 else ROA_CONVERGED

    def summary(self) -> dict[str, Any]:
        return {
            "vx": self.vx, "e_y0": self.e_y0, "e_psi0": self.e_psi0,
            "converged": self.converged, "status": int(self.status),
            "J_decrease_fraction": self.J_decrease_fraction,
            "J_max_relative_increase": self.J_max_relative_increase,
            "decrease_fraction": self.decrease_fraction,
            "decrease_ratio_median": self.decrease_ratio_median,
            "max_relative_increase": self.max_relative_increase,
            "V0": float(self.V[0]), "V_end": float(self.V[-1]),
            "delta_saturation_ratio": self.delta_saturation_ratio,
            "slip_clips_front": self.slip_clips_front,
        }


class _LyapunovMatrices:
    """DARE matrices P(vx) on the same speed grid the MPC uses."""

    def __init__(self, mpc):
        self.mpc = mpc
        self._P: dict[float, np.ndarray] = {}

    def __call__(self, vx):
        vx_m = self.mpc.model_speed(vx)
        if vx_m not in self._P:
            Ad, Bd = lateral_error_model_discrete(vx_m, self.mpc.veh, self.mpc.Ts)
            self._P[vx_m] = dare_terminal_cost(Ad, Bd, np.eye(4), self.mpc.Q, self.mpc.R)
        return self._P[vx_m]


def regulation_run(cfg, veh, vx: float, e_y0: float, e_psi0: float,
                   T: float = 6.0, mpc=None, lyap=None) -> RegulationResult:
    """
    Straight road, vehicle starts with lateral offset e_y0 and heading error
    e_psi0. The equilibrium is the origin of the error state, so a Lyapunov
    function must decay to zero along the trajectory.
    """
    Ts = float(cfg["mpc"]["Ts"])
    m = cfg["mpc"]
    mpc = mpc if mpc is not None else build_mpc(cfg, veh)
    lyap = lyap if lyap is not None else _LyapunovMatrices(mpc)
    mpc.reset()

    t = np.arange(0.0, T + Ts, Ts)
    L = vx * T + 100.0
    n_path = max(int(L / 0.25), 10)
    X_ref = np.linspace(0.0, L, n_path)
    Y_ref = np.zeros(n_path)
    psi_ref = np.zeros(n_path)
    v_ref = np.full(n_path, float(vx))

    sim = Simulator(
        mpc, kp_long=cfg["sim"]["kp_long"], Ts=Ts, plant=NonlinearPlant(veh, Ts),
        ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
        delta_min=m["delta_min"], delta_max=m["delta_max"],
        a_min=m["a_min"], a_max=m["a_max"], reference_mode="path",
    )
    x0 = np.array([vx, 0.0, e_psi0, 0.0, 0.0, e_y0])
    X, U, _, meta = sim.run(t, v_ref, psi_ref, X_ref, Y_ref, x0=x0, store_predictions=False)
    met = meta["metrics"]

    delta_prev = np.concatenate([[0.0], met["delta"][:-1]])
    x_aug = np.column_stack([met["e_y"], met["vy"], met["e_psi"], met["yaw_rate"], delta_prev])
    V = np.array([xa @ lyap(vx_k) @ xa for xa, vx_k in zip(x_aug, X[:, 0])])

    C_aug = np.hstack([np.eye(4), np.zeros((4, 1))])
    Q_aug = C_aug.T @ mpc.Q @ C_aug
    du = np.diff(np.concatenate([delta_prev, [met["delta"][-1]]]))
    stage = np.einsum("ij,jk,ik->i", x_aug, Q_aug, x_aug) + float(mpc.R[0, 0]) * du**2

    dV = np.diff(V)
    floor = max(NOISE_FLOOR * V[0], 1e-9)
    active = V[:-1] > floor
    if np.any(active):
        decrease_fraction = float(np.mean(dV[active] < 0.0))
        ratio = -dV[active] / np.maximum(stage[:-1][active], 1e-12)
        decrease_ratio_median = float(np.median(ratio))
        max_rel_inc = float(np.max(dV[active] / V[:-1][active]))
    else:
        decrease_fraction, decrease_ratio_median, max_rel_inc = 1.0, 1.0, 0.0

    J = met["mpc_cost"][:-1]          # last sample has no MPC solve
    dJ = np.diff(J)
    J_active = J[:-1] > max(NOISE_FLOOR * J[0], 1e-9)
    if np.any(J_active):
        J_dec = float(np.mean(dJ[J_active] < 0.0))
        J_inc = float(np.max(dJ[J_active] / J[:-1][J_active]))
    else:
        J_dec, J_inc = 1.0, 0.0

    tail = t >= t[-1] - 1.0
    finite = np.all(np.isfinite(X))
    converged = bool(finite and np.max(np.abs(met["e_y"][tail])) < 0.05
                     and np.max(np.abs(met["e_psi"][tail])) < 0.01)

    return RegulationResult(
        vx=float(vx), e_y0=float(e_y0), e_psi0=float(e_psi0), t=t, V=V, dV=dV,
        stage_cost=stage, e_y=met["e_y"], e_psi=met["e_psi"],
        J=J, J_decrease_fraction=J_dec, J_max_relative_increase=J_inc, converged=converged,
        decrease_fraction=decrease_fraction, decrease_ratio_median=decrease_ratio_median,
        max_relative_increase=max_rel_inc,
        delta_saturation_ratio=float(meta["analysis"]["delta_saturation_ratio"]),
        slip_clips_front=int(meta["plant_debug_stats"].get("slip_clip_count_front", 0)),
    )


# --------------------------------------------------------------------------- #
# 3. Empirical region of attraction
# --------------------------------------------------------------------------- #
def region_of_attraction(cfg, veh, vx, e_y_grid, e_psi_grid, T: float = 6.0):
    """Returns (status grid [len(e_psi), len(e_y)], list of run summaries)."""
    mpc = build_mpc(cfg, veh)
    lyap = _LyapunovMatrices(mpc)
    status = np.zeros((len(e_psi_grid), len(e_y_grid)), dtype=int)
    runs = []
    for i, ep in enumerate(e_psi_grid):
        for j, ey in enumerate(e_y_grid):
            res = regulation_run(cfg, veh, vx, ey, ep, T=T, mpc=mpc, lyap=lyap)
            status[i, j] = res.status
            runs.append(res.summary())
    return status, runs
