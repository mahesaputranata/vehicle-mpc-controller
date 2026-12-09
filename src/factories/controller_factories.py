from src.controllers.mpc_controller import MPCController
import numpy as np

def build_mpc(cfg, veh):
    mpc_cfg = cfg["mpc"]

    Q = np.diag([
        mpc_cfg["Qey"],       
        mpc_cfg["Qy_dot"],
        mpc_cfg["Qe_psi"],   
        mpc_cfg["Qpsi_dot"],
    ])

    S = Q.copy()
    R = np.array([[mpc_cfg["Rdelta"]]])

    return MPCController(
        veh=veh,
        Ts=mpc_cfg["Ts"],
        hz=mpc_cfg["hz"],
        Q=Q, S=S, R=R,
        ddelta_min=mpc_cfg["ddelta_min"],
        ddelta_max=mpc_cfg["ddelta_max"],
        da_min=mpc_cfg["da_min"],
        da_max=mpc_cfg["da_max"],
        delta_min=mpc_cfg["delta_min"],
        delta_max=mpc_cfg["delta_max"],
        solver=mpc_cfg.get("solver", None),
        terminal_cost=mpc_cfg.get("terminal_cost", "output"),
        vx_cache_resolution=mpc_cfg.get("vx_cache_resolution", 0.0),
        solver_options=mpc_cfg.get("solver_options", None),
        cornering_feedforward=mpc_cfg.get("cornering_feedforward", False),
        disturbance_observer_gain=mpc_cfg.get("disturbance_observer_gain", 0.0),
    )  