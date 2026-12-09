# src/controllers/mpc_controller.py

from __future__ import annotations

import logging

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from qpsolvers import available_solvers, solve_qp


LOGGER = logging.getLogger(__name__)

# The forward-Euler prediction model loses accuracy at low speed (1/vx terms),
# so the model is evaluated at no less than this speed.
MODEL_MIN_VX = 6.0

# OSQP's defaults (eps 1e-3) are too loose for this problem: the resulting
# suboptimal inputs make the MPC value function J* non-monotone even on the
# nominal linear model. 1e-5 restores strict decrease at ~6 ms per solve.
DEFAULT_OSQP_OPTIONS = {"eps_abs": 1e-5, "eps_rel": 1e-5, "max_iter": 20000,
                        "polish": False, "verbose": False}


def lateral_error_model_discrete(vx, veh, Ts):
    vx = max(abs(vx), MODEL_MIN_VX)
    m, Iz = veh.m, veh.Iz
    lf, lr = veh.lf, veh.lr
    Cf, Cr = veh.Caf, veh.Car

    A = np.zeros((4, 4))
    B = np.zeros((4, 1))

    A[0, 1] = 1.0
    A[0, 2] = vx
    A[2, 3] = 1.0
    A[1, 1] = -(Cf + Cr) / (m * vx)
    A[1, 3] = -(vx + (Cf * lf - Cr * lr) / (m * vx))
    B[1, 0] = Cf / m
    A[3, 1] = -(Cf * lf - Cr * lr) / (Iz * vx)
    A[3, 3] = -(Cf * lf**2 + Cr * lr**2) / (Iz * vx)
    B[3, 0] = Cf * lf / Iz

    Ad = np.eye(4) + Ts * A
    Bd = Ts * B
    return Ad, Bd


def steady_state_cornering_gains(vx, veh, Ts):
    """
    Steady-state cornering of the prediction model, per unit yaw rate.

    For a constant reference yaw rate r = vx * kappa, the model has a unique
    equilibrium with zero lateral error:
        vy_ss    = g_vy * r          (body sideslip velocity)
        delta_ss = g_delta * r       (steering needed to hold the curve)
        e_psi_ss = -vy_ss / vx       (heading error = -sideslip angle,
                                      from  e_y_dot = vy + vx * e_psi = 0)
    It is found from the vy- and r-rows of the model (Euler-discretised, so
    the discrete and continuous equilibria coincide). Returns
    (g_vy, g_epsi, g_delta).
    """
    vx = max(abs(vx), MODEL_MIN_VX)
    Ad, Bd = lateral_error_model_discrete(vx, veh, Ts)
    A, B = (Ad - np.eye(4)) / Ts, Bd / Ts
    # [a11 b1; a31 b3] [vy; delta] = -[a13; a33] r
    M = np.array([[A[1, 1], B[1, 0]], [A[3, 1], B[3, 0]]])
    g_vy, g_delta = np.linalg.solve(M, -np.array([A[1, 3], A[3, 3]]))
    return float(g_vy), float(-g_vy / vx), float(g_delta)


def steady_state_disturbance_map(vx, veh, Ts):
    """
    How a constant additive disturbance d = [d_vy, d_r] (per step, on the vy-
    and r-rows of the discrete model) shifts the steady state:
        [vy_ss; delta_ss] += H @ d,   H = -M^-1 / Ts   (2 x 2)
    """
    vx = max(abs(vx), MODEL_MIN_VX)
    Ad, Bd = lateral_error_model_discrete(vx, veh, Ts)
    A, B = (Ad - np.eye(4)) / Ts, Bd / Ts
    M = np.array([[A[1, 1], B[1, 0]], [A[3, 1], B[3, 0]]])
    return -np.linalg.inv(M) / Ts


def augment(Ad, Bd, Cd):
    """Δu-augmented system: x_aug = [x; u_prev], input Δu."""
    nx, nu = Ad.shape[0], Bd.shape[1]
    A_aug = np.block([[Ad, Bd], [np.zeros((nu, nx)), np.eye(nu)]])
    B_aug = np.vstack([Bd, np.eye(nu)])
    C_aug = np.hstack([Cd, np.zeros((Cd.shape[0], nu))])
    return A_aug, B_aug, C_aug


def dare_terminal_cost(Ad, Bd, Cd, Q, R):
    """
    Infinite-horizon LQR cost-to-go P (5x5) of the augmented system.

    Using P as the MPC terminal cost makes the unconstrained MPC identical to
    the LQR, and makes V(x) = x' P x a Lyapunov function of the nominal
    (linear, unconstrained) closed loop.
    """
    A_aug, B_aug, C_aug = augment(Ad, Bd, Cd)
    Q_aug = C_aug.T @ Q @ C_aug
    P = sla.solve_discrete_are(A_aug, B_aug, Q_aug, R)
    return 0.5 * (P + P.T)


class MPCController:
    # Observer anti-windup: the disturbance estimate is only updated near the
    # linear operating region. During large transients the steering saturates
    # and the tyres leave their linear range; the resulting model error is not
    # a slowly varying disturbance and would wind the estimate up.
    OBS_GATE_SAT = 0.9       # |delta| below this fraction of delta_max
    OBS_GATE_EY = 0.3        # |e_y| [m]
    OBS_GATE_EPSI = 0.05     # |e_psi - e_psi_ss| [rad]

    def __init__(self, veh, Ts, hz, Q, S, R,
                 ddelta_min=None, ddelta_max=None, da_min=None, da_max=None,
                 delta_min=None, delta_max=None,
                 solver=None, terminal_cost="output", vx_cache_resolution=0.0,
                 solver_options=None, cornering_feedforward=False,
                 disturbance_observer_gain=0.0):
        """
        terminal_cost:
            "output" -> terminal weight S on the 4 tracked outputs (original design)
            "dare"   -> terminal weight = DARE solution of the augmented model
                        (stabilising terminal cost; see dare_terminal_cost)
        vx_cache_resolution:
            > 0 -> the speed used by the prediction model is rounded to this
                   resolution [m/s] and the condensed QP matrices are cached.
                   This removes the per-step O(hz^2) rebuild and makes the
                   controller real-time capable. 0 disables caching.
        cornering_feedforward:
            False -> original design: the prediction model uses e_psi_dot = r
                     and the references are e_y = vy = e_psi = 0, r = r_ref.
                     These are mutually inconsistent in a curve, so the
                     optimum keeps a steady lateral offset.
            True  -> (a) the prediction includes the path curvature,
                     e_psi_dot = r - r_ref, as a known disturbance, and
                     (b) vy, e_psi and delta are referenced to the model's
                     steady-state cornering values for r_ref
                     (see steady_state_cornering_gains). The reference is then
                     an equilibrium of the model, so tracking is offset-free
                     on the nominal model.
        disturbance_observer_gain:
            0     -> off (nominal MPC; the Lyapunov analysis uses this).
            (0,1] -> offset-free MPC. A constant disturbance d on the vy- and
                     r-rows of the model is estimated from the one-step
                     prediction error, d <- d + L * (x_meas - x_pred), and is
                     added to the prediction and to the steady-state target.
                     It absorbs plant/model mismatch (tyres, mass, bias), so
                     the lateral offset goes to zero on the real plant too.
                     Requires cornering_feedforward=True.
        """
        self.veh = veh
        self.Ts = float(Ts)
        self.hz = int(hz)
        self.Q = np.asarray(Q, float)
        self.S = np.asarray(S, float)
        self.R = np.asarray(R, float)
        self.nu = 1
        self.nx = 4
        self.ny = 4

        self.ddelta_min = ddelta_min
        self.ddelta_max = ddelta_max
        self.delta_min = delta_min
        self.delta_max = delta_max
        self.da_min = da_min
        self.da_max = da_max

        if terminal_cost not in ("output", "dare"):
            raise ValueError(f"terminal_cost must be 'output' or 'dare', got {terminal_cost!r}")
        self.terminal_cost = terminal_cost
        self.vx_cache_resolution = float(vx_cache_resolution)
        self.cornering_feedforward = bool(cornering_feedforward)
        self.disturbance_observer_gain = float(disturbance_observer_gain)
        if not 0.0 <= self.disturbance_observer_gain <= 1.0:
            raise ValueError("disturbance_observer_gain must be in [0, 1]")
        if self.disturbance_observer_gain > 0 and not self.cornering_feedforward:
            raise ValueError("the disturbance observer requires cornering_feedforward=True")
        self.d_hat = np.zeros(2)
        self._obs_prev = None

        if solver is None:
            if "osqp" in available_solvers:
                self.solver = "osqp"
            elif len(available_solvers) > 0:
                self.solver = available_solvers[0]
            else:
                raise RuntimeError("No QP solver available. Install osqp or another backend.")
        else:
            self.solver = solver

        if solver_options is None:
            solver_options = dict(DEFAULT_OSQP_OPTIONS) if self.solver == "osqp" else {}
        self.solver_options = dict(solver_options)

        self.du_prev = None
        self.qp_fail_count = 0
        self.last_cost = float("nan")
        self._cache: dict[float, dict] = {}
        self._logged_first_hdb_lam_min = False

    def reset(self):
        self.d_hat = np.zeros(2)
        self._obs_prev = None
        self.du_prev = None
        self.qp_fail_count = 0
        self.last_cost = float("nan")
        self._logged_first_hdb_lam_min = False

    # ------------------------------------------------------------------ #
    # QP construction
    # ------------------------------------------------------------------ #
    def project_hessian_to_psd(self, Hdb: np.ndarray) -> np.ndarray:
        """
        Ensure the Hessian is positive semi-definite for the QP solver.
        Logs raw and projected minimum eigenvalues on the first MPC call.
        """
        Hdb = 0.5 * (Hdb + Hdb.T)
        w, V = np.linalg.eigh(Hdb)

        should_log = LOGGER.isEnabledFor(logging.DEBUG) and not self._logged_first_hdb_lam_min
        if should_log:
            LOGGER.debug("=== FIRST MPC Hdb DEBUG ===")
            LOGGER.debug("Hdb shape              : %s", Hdb.shape)
            LOGGER.debug("Hdb raw lam_min        : %.9e", float(w.min()))
            LOGGER.debug("Hdb raw max abs        : %.9e", np.max(np.abs(Hdb)))
            self._logged_first_hdb_lam_min = True

        if w.min() >= 1e-6:
            return Hdb  # already positive definite: nothing to project

        w = np.maximum(w, 1e-6)
        Hdb = (V * w) @ V.T
        return 0.5 * (Hdb + Hdb.T)

    def augmented_matrices(self, Ad, Bd, Cd, Dd):
        A_aug, B_aug, C_aug = augment(np.asarray(Ad, float), np.asarray(Bd, float),
                                      np.asarray(Cd, float))
        return A_aug, B_aug, C_aug, np.asarray(Dd, float)

    def terminal_weight(self, Ad, Bd, Cd):
        """Terminal weight on the augmented state (n_aug x n_aug)."""
        A_aug, B_aug, C_aug = augment(Ad, Bd, Cd)
        if self.terminal_cost == "dare":
            return dare_terminal_cost(Ad, Bd, Cd, self.Q, self.R)
        return C_aug.T @ self.S @ C_aug

    def _condense(self, Ad, Bd, Cd, hz):
        """
        Build the state-independent parts of the condensed QP.

        Cost per stage i (outputs y = C x_aug, reference r_i, 4-dim):
            (y_i - r_i)' Q (y_i - r_i)  for i < hz-1,
            terminal: (x_N - [r_N; 0])' P (x_N - [r_N; 0]),
        where P = C'SC ("output") or the DARE solution ("dare").
        """
        hz = int(hz)
        nu, ny = self.nu, self.ny
        A_aug, B_aug, C_aug = augment(Ad, Bd, Cd)
        n_aug = A_aug.shape[0]

        if C_aug.shape[0] != ny:
            raise ValueError(f"Cd/C_aug output dim mismatch: C_aug has {C_aug.shape[0]} rows but self.ny={ny}")

        P_term = self.terminal_weight(Ad, Bd, Cd)
        CQC = C_aug.T @ self.Q @ C_aug
        QC = self.Q @ C_aug
        # cross term with the 4-dim reference: r' (rows 0..ny of P_term) x.
        # For the "output" case this equals S @ C_aug, i.e. the original design.
        PC = P_term[:ny, :]

        Qdb = np.zeros((n_aug * hz, n_aug * hz))
        Tdb = np.zeros((ny * hz, n_aug * hz))
        Rdb = np.kron(np.eye(hz), self.R)

        for i in range(hz):
            blk = slice(i * n_aug, (i + 1) * n_aug)
            if i == hz - 1:
                Qdb[blk, blk] = P_term
                Tdb[i * ny:(i + 1) * ny, blk] = PC
            else:
                Qdb[blk, blk] = CQC
                Tdb[i * ny:(i + 1) * ny, blk] = QC

        A_powers = [np.eye(n_aug)]
        for _ in range(hz):
            A_powers.append(A_aug @ A_powers[-1])

        Adc = np.vstack([A_powers[i + 1] for i in range(hz)])
        AB = [Ap @ B_aug for Ap in A_powers]
        Cdb = np.zeros((n_aug * hz, nu * hz))
        for i in range(hz):
            for j in range(i + 1):
                Cdb[i * n_aug:(i + 1) * n_aug, j * nu:(j + 1) * nu] = AB[i - j]

        # response of the predicted states to a disturbance on e_psi
        # (column j: unit disturbance at step j), same structure as Cdb
        e_psi = np.zeros((n_aug, 1))
        e_psi[2, 0] = 1.0
        AE = [Ap @ e_psi for Ap in A_powers]
        Ddb = np.zeros((n_aug * hz, hz))
        for i in range(hz):
            for j in range(i + 1):
                Ddb[i * n_aug:(i + 1) * n_aug, j:j + 1] = AE[i - j]

        # response to a constant disturbance on the vy- and r-rows (2 columns)
        E = np.zeros((n_aug, 2))
        E[1, 0] = 1.0
        E[3, 1] = 1.0
        Dconst = np.zeros((n_aug * hz, 2))
        acc = np.zeros((n_aug, 2))
        for i in range(hz):
            acc = A_aug @ acc + E
            Dconst[i * n_aug:(i + 1) * n_aug, :] = acc

        Hdb = Cdb.T @ Qdb @ Cdb + Rdb
        Hdb = 0.5 * (Hdb + Hdb.T)
        if not np.all(np.isfinite(Hdb)):
            raise ValueError("Hdb has NaN/Inf (before PSD projection).")
        if np.max(np.abs(Hdb)) > 1e18:
            raise ValueError(f"Hdb magnitude exploded: max|Hdb|={np.max(np.abs(Hdb))}")
        Hdb = self.project_hessian_to_psd(Hdb)

        Fdbt = np.vstack([Adc.T @ Qdb @ Cdb, -Tdb @ Cdb])

        # steering angle δ_i = last augmented component of x_{i+1}
        Su = np.zeros((1, n_aug))
        Su[0, -1] = 1.0
        S_delta = np.kron(np.eye(hz), Su)
        delta_state_map = S_delta @ Adc   # δ affine part:  delta_state_map @ x_aug
        delta_map = S_delta @ Cdb         # δ sensitivity to ΔU

        big = 1e9
        ddmin = self.ddelta_min if self.ddelta_min is not None else -big
        ddmax = self.ddelta_max if self.ddelta_max is not None else big
        G = np.vstack([np.eye(nu * hz), -np.eye(nu * hz), delta_map, -delta_map])
        h_rate = np.hstack([ddmax * np.ones(nu * hz), -ddmin * np.ones(nu * hz)])

        return {
            "Hdb": Hdb, "Fdbt": Fdbt, "Cdb": Cdb, "Adc": Adc,
            "G": G, "h_rate": h_rate, "delta_state_map": delta_state_map,
            "P_term": P_term, "A_aug": A_aug, "B_aug": B_aug, "Qdb": Qdb,
            "Ddb": Ddb, "QCdb": Qdb @ Cdb, "Dconst": Dconst,
        }

    def _constraint_rhs(self, qp, x_aug_t):
        big = 1e9
        dmin = self.delta_min if self.delta_min is not None else -big
        dmax = self.delta_max if self.delta_max is not None else big
        delta_affine = (qp["delta_state_map"] @ x_aug_t).ravel()
        N = delta_affine.size
        return np.hstack([qp["h_rate"], dmax * np.ones(N) - delta_affine,
                          delta_affine - dmin * np.ones(N)])

    def mpc_simplification(self, Ad, Bd, Cd, Dd, hz, x_aug_t, du_warm):
        """Kept for backwards compatibility with the original API and tests."""
        qp = self._condense(np.asarray(Ad, float), np.asarray(Bd, float), np.asarray(Cd, float), hz)
        ht = self._constraint_rhs(qp, np.asarray(x_aug_t, float).reshape(-1, 1))
        return qp["Hdb"], qp["Fdbt"], qp["Cdb"], qp["Adc"], qp["G"], ht

    def model_speed(self, vx):
        vx = max(abs(float(vx)), MODEL_MIN_VX)
        if self.vx_cache_resolution > 0:
            vx = round(vx / self.vx_cache_resolution) * self.vx_cache_resolution
        return vx

    def qp_matrices(self, vx):
        """Condensed QP for the prediction model at speed vx (cached if enabled)."""
        vx_m = self.model_speed(vx)
        if self.vx_cache_resolution > 0 and vx_m in self._cache:
            return self._cache[vx_m]
        Ad, Bd = lateral_error_model_discrete(vx_m, self.veh, self.Ts)
        qp = self._condense(Ad, Bd, np.eye(4), self.hz)
        qp["vx_model"] = vx_m
        qp["ss_gains"] = steady_state_cornering_gains(vx_m, self.veh, self.Ts)
        qp["ss_dist"] = steady_state_disturbance_map(vx_m, self.veh, self.Ts)
        qp["Ad"], qp["Bd"] = Ad, Bd
        qp["H_sparse"] = sp.csc_matrix(qp["Hdb"])
        qp["G_sparse"] = sp.csc_matrix(qp["G"])
        if self.vx_cache_resolution > 0:
            self._cache[vx_m] = qp
        return qp

    # ------------------------------------------------------------------ #
    # Analysis helpers (used by src/analysis/stability.py)
    # ------------------------------------------------------------------ #
    def unconstrained_gain(self, vx):
        """
        Linear feedback law of the MPC when no constraint is active and the
        reference is zero:  Δδ_0 = -K x_aug.  Returns K (1 x 5), A_aug, B_aug.
        """
        qp = self.qp_matrices(vx)
        n_aug = qp["A_aug"].shape[0]
        Kfull = np.linalg.solve(qp["Hdb"], qp["Fdbt"][:n_aug, :].T)
        return Kfull[:self.nu, :], qp["A_aug"], qp["B_aug"]

    def cornering_reference(self, qp, r_window):
        """
        Full augmented reference X_ref (hz x 5) and e_psi disturbance w (hz,)
        for the cornering feed-forward. r_window column 3 is the yaw-rate
        reference; columns 0-2 are added on top of the steady-state values.
        """
        hz, ny = self.hz, self.ny
        ref = np.asarray(r_window, float).reshape(hz, ny)
        r = ref[:, 3]
        g_vy, g_epsi, g_delta = qp["ss_gains"]
        X_ref = np.zeros((hz, ny + self.nu))
        X_ref[:, :ny] = ref
        X_ref[:, 1] += g_vy * r
        X_ref[:, 2] += g_epsi * r
        X_ref[:, 4] = g_delta * r
        if np.any(self.d_hat):
            dvy, ddelta = qp["ss_dist"] @ self.d_hat
            X_ref[:, 1] += dvy
            X_ref[:, 2] += -dvy / qp["vx_model"]
            X_ref[:, 4] += ddelta
        w = -self.Ts * r
        return X_ref, w

    def _free_response(self, qp, x_aug_t, w):
        """Predicted states for zero input change: initial state + curvature + d_hat."""
        free = (qp["Adc"] @ x_aug_t).ravel() + qp["Ddb"] @ w
        if np.any(self.d_hat):
            free = free + qp["Dconst"] @ self.d_hat
        return free

    def _update_observer(self, x_now, u_prev):
        """d_hat <- d_hat + L * (measured - predicted) on the vy and r rows."""
        L = self.disturbance_observer_gain
        if L <= 0.0:
            return
        if self._obs_prev is not None:
            x_prev, Ad, Bd, r0, epsi_ss = self._obs_prev
            dmax = abs(self.delta_max) if self.delta_max else np.inf
            if (abs(float(u_prev[0])) >= self.OBS_GATE_SAT * dmax
                    or abs(x_now[0]) >= self.OBS_GATE_EY
                    or abs(x_now[2] - epsi_ss) >= self.OBS_GATE_EPSI):
                return
            x_pred = Ad @ x_prev + Bd[:, 0] * float(u_prev[0])
            x_pred[2] -= self.Ts * r0
            x_pred[[1, 3]] += self.d_hat
            innov = x_now[[1, 3]] - x_pred[[1, 3]]
            # bounded: at most 8 m/s^2 lateral / 8 rad/s^2 yaw acceleration
            lim = 8.0 * self.Ts
            self.d_hat = np.clip(self.d_hat + L * innov, -lim, lim)

    def predicted_cost(self, qp, x_aug_t, du, r_window):
        """
        Full MPC objective J(x, ΔU) = Σ (x_i - r_i)' Qbar_i (x_i - r_i) + ΔU' Rbar ΔU
        over the predicted trajectory. At the QP optimum this is the MPC value
        function J*(x), the standard Lyapunov candidate for constrained MPC.
        """
        hz, ny = self.hz, self.ny
        n_aug = qp["A_aug"].shape[0]
        if self.cornering_feedforward:
            ref, w = self.cornering_reference(qp, r_window)
            x_pred = self._free_response(qp, x_aug_t, w).reshape(-1, 1) + qp["Cdb"] @ du
        else:
            x_pred = qp["Adc"] @ x_aug_t + qp["Cdb"] @ du
            ref = np.zeros((hz, n_aug))
            ref[:, :ny] = np.asarray(r_window, float).reshape(hz, ny)
        x_pred = x_pred.reshape(hz, n_aug)
        err = (x_pred - ref).ravel()
        du = du.ravel()
        return float(err @ qp["Qdb"] @ err + du @ np.kron(np.eye(hz), self.R) @ du)

    # ------------------------------------------------------------------ #
    # Online control
    # ------------------------------------------------------------------ #
    def compute_control(self, states, u_prev, r_window, vx):
        hz = self.hz

        states = np.asarray(states, float).ravel()
        u_prev = np.asarray(u_prev, float).ravel()
        r_window = np.asarray(r_window, float).ravel()

        if states.size != 4:
            raise ValueError(f"states must have length 4, got {states.size}")
        if u_prev.size != 1:
            raise ValueError(f"u_prev must have length 1, got {u_prev.size}")
        if r_window.size != self.ny * hz:
            raise ValueError(f"r_window must have length {self.ny*hz}, got {r_window.size}")

        if self.du_prev is None:
            self.du_prev = np.zeros((self.nu * hz, 1))

        qp = self.qp_matrices(vx)
        x_aug_t = np.concatenate([states, u_prev]).reshape(-1, 1)
        ht = self._constraint_rhs(qp, x_aug_t)

        if self.cornering_feedforward:
            # f = Cdb' Qdb (free response - X_ref), free response including
            # the curvature disturbance on e_psi
            self._update_observer(states, u_prev)
            X_ref, w = self.cornering_reference(qp, r_window)
            free = self._free_response(qp, x_aug_t, w)
            ft = np.asarray((free - X_ref.ravel()) @ qp["QCdb"]).ravel()
            if self.disturbance_observer_gain > 0:
                self._obs_prev = (states.copy(), qp["Ad"], qp["Bd"],
                                  float(w[0] / -self.Ts), float(X_ref[0, 2]))
        else:
            xr = np.concatenate([x_aug_t.ravel(), r_window])
            ft = np.asarray(xr @ qp["Fdbt"]).ravel()

        du = solve_qp(qp["H_sparse"], ft, qp["G_sparse"], ht, solver=self.solver,
                      **self.solver_options)
        qp_ok = du is not None and np.all(np.isfinite(du))

        if qp_ok:
            du = np.asarray(du, float).reshape(-1, 1)
        else:
            # Fallback: shift the previous optimal sequence (standard
            # receding-horizon warm start) instead of crashing the loop.
            self.qp_fail_count += 1
            LOGGER.warning("QP failed with solver %s (failure #%d); using shifted previous solution",
                           self.solver, self.qp_fail_count)
            du = np.vstack([self.du_prev[self.nu:], np.zeros((self.nu, 1))])

        self.du_prev = du
        self.last_cost = self.predicted_cost(qp, x_aug_t, du, r_window)
        du0 = du[0:1, 0]
        debug = {"H": qp["H_sparse"], "f": ft, "G": qp["G_sparse"], "h": ht, "qp_ok": qp_ok}
        return du0, debug
