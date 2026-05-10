# src/controllers/mpc_controller.py

import numpy as np
import logging
from qpsolvers import solve_qp, available_solvers
import scipy.sparse as sp


LOGGER = logging.getLogger(__name__)

def lateral_error_model_discrete(vx, veh, Ts):
    vx = max(abs(vx), 6.0)
    m, Iz = veh.m, veh.Iz
    lf, lr = veh.lf, veh.lr
    Cf, Cr = veh.Caf, veh.Car

    A = np.zeros((4,4))
    B = np.zeros((4,1))

    A[0,1] = 1.0
    A[0,2] = vx
    A[2,3] = 1.0
    A[1,1] = -(Cf + Cr)/(m*vx)
    A[1,3] = -(vx + (Cf*lf - Cr*lr)/(m*vx))
    B[1,0] = Cf/m
    A[3,1] = -(Cf*lf - Cr*lr)/(Iz*vx)
    A[3,3] = -(Cf*lf**2 + Cr*lr**2)/(Iz*vx)
    B[3,0] = Cf*lf/Iz

    Ad = np.eye(4) + Ts*A
    Bd = Ts*B
    return Ad, Bd


class MPCController:
    def __init__(self, veh, Ts, hz, Q, S, R,
                 ddelta_min=None, ddelta_max=None, da_min=None, da_max=None, delta_min=None, delta_max=None,
                 solver=None):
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

        if solver is None:
            if "osqp" in available_solvers:
                self.solver = "osqp"
            elif len(available_solvers) > 0:
                self.solver = available_solvers[0]
            else:
                raise RuntimeError("No QP solver available. Install osqp or another backend.")
        else:
            self.solver = solver

        self.du_prev = None
        self._logged_first_hdb_lam_min = False  

    def reset(self):
        self.du_prev = None
        self._logged_first_hdb_lam_min = False

    def project_hessian_to_psd(self, Hdb: np.ndarray) -> np.ndarray:
        """
        Ensure the Hessian is positive semi-definite for the QP solver.
        Logs raw and projected minimum eigenvalues on the first MPC call.
        """
        Hdb = 0.5 * (Hdb + Hdb.T)

        lam_min_raw = float(np.linalg.eigvalsh(Hdb).min())

        should_log = (
            LOGGER.isEnabledFor(logging.DEBUG)
            and not self._logged_first_hdb_lam_min
        )

        if should_log:
            LOGGER.debug("=== FIRST MPC Hdb DEBUG ===")
            LOGGER.debug("Hdb shape              : %s", Hdb.shape)
            LOGGER.debug("Hdb raw lam_min        : %.9e", lam_min_raw)
            LOGGER.debug("Hdb raw max abs        : %.9e", np.max(np.abs(Hdb)))

        w, V = np.linalg.eigh(Hdb)
        w = np.maximum(w, 1e-6)
        Hdb = (V * w) @ V.T
        Hdb = 0.5 * (Hdb + Hdb.T)

        if should_log:
            lam_min_projected = float(np.linalg.eigvalsh(Hdb).min())
            LOGGER.debug("Hdb projected lam_min  : %.9e", lam_min_projected)
            self._logged_first_hdb_lam_min = True

        return Hdb
    
    def augmented_matrices(self, Ad, Bd, Cd, Dd):
 
        Ad = np.asarray(Ad, float)
        Bd = np.asarray(Bd, float)
        Cd = np.asarray(Cd, float)
        Dd = np.asarray(Dd, float)

        nx = Ad.shape[0]
        nu = Bd.shape[1]

        A_aug = np.block([
            [Ad, Bd],
            [np.zeros((nu, nx)), np.eye(nu)]
        ])
        B_aug = np.vstack([Bd, np.eye(nu)])
        C_aug = np.hstack([Cd, np.zeros((Cd.shape[0], nu))])
        D_aug = Dd
        return A_aug, B_aug, C_aug, D_aug


    def mpc_simplification(self, Ad, Bd, Cd, Dd, hz, x_aug_t, du_warm):

        hz = int(hz)
        nu = self.nu

        A_aug, B_aug, C_aug, _ = self.augmented_matrices(Ad, Bd, Cd, Dd)

        n_aug = A_aug.shape[0]   

        ny = self.ny
        if C_aug.shape[0] != ny:
            raise ValueError(f"Cd/C_aug output dim mismatch: C_aug has {C_aug.shape[0]} rows but self.ny={ny}")


        Q = self.Q
        S = self.S
        R = self.R

        CQC = C_aug.T @ Q @ C_aug
        CSC = C_aug.T @ S @ C_aug

        QC  = Q @ C_aug
        SC  = S @ C_aug

        Qdb = np.zeros((n_aug*hz, n_aug*hz))
        Tdb = np.zeros((ny*hz,  n_aug*hz))   
        Rdb = np.zeros((nu*hz,  nu*hz))

        for i in range(hz):
            if i == hz - 1:
                Qdb[i*n_aug:(i+1)*n_aug, i*n_aug:(i+1)*n_aug] = CSC
                Tdb[i*ny:(i+1)*ny,       i*n_aug:(i+1)*n_aug] = SC
            else:
                Qdb[i*n_aug:(i+1)*n_aug, i*n_aug:(i+1)*n_aug] = CQC
                Tdb[i*ny:(i+1)*ny,       i*n_aug:(i+1)*n_aug] = QC

            Rdb[i*nu:(i+1)*nu, i*nu:(i+1)*nu] = R

        Adc = np.zeros((n_aug*hz, n_aug))
        Cdb = np.zeros((n_aug*hz, nu*hz))

        A_powers = [np.eye(n_aug)]
        for i in range(1, hz+1):
            A_powers.append(A_aug @ A_powers[-1])  

        for i in range(hz):
            Adc[i*n_aug:(i+1)*n_aug, :] = A_powers[i+1]

        for i in range(hz):
            for j in range(i+1):
                Aij = A_powers[i-j] 
                Cdb[i*n_aug:(i+1)*n_aug, j*nu:(j+1)*nu] = Aij @ B_aug

        N = hz
        Su = np.zeros((1, n_aug))
        Su[0,-1] = 1.0
        S_delta = np.kron(np.eye(N), Su)

        delta_affine = S_delta @ (Adc @ x_aug_t)
        delta_map = S_delta @ Cdb

        big = 1e9

        delta_min = self.delta_min if self.delta_min is not None else -big
        delta_max = self.delta_max if self.delta_max is not None else big

        ub_delta = delta_max * np.ones(N) - delta_affine.ravel()
        lb_delta = delta_affine.ravel() - delta_min * np.ones(N)

        G_delta  = np.vstack([ delta_map, -delta_map ])
        h_delta  = np.hstack([ ub_delta,  lb_delta ])

        Hdb = Cdb.T @ Qdb @ Cdb + Rdb
        Hdb = 0.5 * (Hdb + Hdb.T)

        if not np.all(np.isfinite(Hdb)):
            raise ValueError("Hdb has NaN/Inf (before PSD projection).")

        if np.max(np.abs(Hdb)) > 1e18:
            raise ValueError(f"Hdb magnitude exploded: max|Hdb|={np.max(np.abs(Hdb))}")


        Hdb = self.project_hessian_to_psd(Hdb)

        temp  = Adc.T @ Qdb @ Cdb              
        temp2 = -Tdb @ Cdb                     
        Fdbt  = np.vstack([temp, temp2])       

        ub = np.zeros(nu*hz)
        lb = np.zeros(nu*hz)

        big = 1e9
        ddelta_min = self.ddelta_min if self.ddelta_min is not None else -big
        ddelta_max = self.ddelta_max if self.ddelta_max is not None else  big
        da_min     = self.da_min     if self.da_min     is not None else -big
        da_max     = self.da_max     if self.da_max     is not None else  big

        for i in range(hz):
            ub[i] = ddelta_max
            lb[i] = ddelta_min


        G_rate = np.vstack([np.eye(nu*hz), -np.eye(nu*hz)])
        h_rate = np.hstack([ub,-lb])

        G = np.vstack([G_rate, G_delta])
        ht = np.hstack([h_rate, h_delta])

        return Hdb, Fdbt, Cdb, Adc, G, ht
    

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
            self.du_prev = np.zeros((self.nu*hz, 1))

        delta_prev = float(u_prev[0])

        Ad, Bd = lateral_error_model_discrete(vx, self.veh, self.Ts)

        Cd = np.eye(4)
        Dd = np.zeros((4,1))

        x_aug_t = np.concatenate([states, u_prev]).reshape(-1,1)

        Hdb, Fdbt, Cdb, Adc, G, ht = self.mpc_simplification(
            Ad, Bd, Cd, Dd, hz, x_aug_t, self.du_prev
        )

        xr = np.concatenate([x_aug_t.ravel(), r_window], axis=0)
        ft = xr @ Fdbt
        ft = np.asarray(ft).ravel()

        Hdb = sp.csc_matrix(Hdb)
        G = sp.csc_matrix(G)

        du = solve_qp(Hdb, ft, G, ht, solver=self.solver)
        if du is None:
            raise RuntimeError(f"QP failed with solver {self.solver}")

        du = np.asarray(du, float).reshape(-1, 1)
        self.du_prev = du

        du0 = du[0:1, 0]
        debug = {"H": Hdb, "f": ft, "G": G, "h": ht}
        return du0, debug


    
