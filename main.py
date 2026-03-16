# src/main.py
import numpy as np
from src.utils.config_loader import load_config

## Model
# dynamic bicycle model
from src.models.dynamic_bicycle_model import LinearBicycleModel

# non-linear model
from src.models.nonlinear_plant import NonlinearPlant

# vehicle parameter
from src.factories.vehicle_factories import build_vehicle

## Controller
# mpc
from src.factories.controller_factories import build_mpc

# speed planner
from src.controllers.speed_planner.speed_planner_mark1 import generate_speed_profile_mark_1
from src.controllers.speed_planner.speed_planner_mark2 import generate_speed_profile_mark_2
from src.controllers.speed_planner.speed_planner_mark3 import generate_speed_profile_mark_3

## Trejectories
from src.trajectories.trajectory_selector import select_trajectory

## Simulation
from src.simulation.simulator import Simulator

## Visualization
# animation
from src.visualization.animate import animate_results

# analysis plots
from src.visualization.analysis_plots import plot_mpc_analysis

## Utils
# json logger
from src.utils.json_logger import save_run_json

# reporting summary
from src.utils.reporting import print_analysis_summary

def main():
    # 1) load configs
    cfg = load_config("src/config/mini_cooper_s_mark2.yaml")

    # 2) Vehicle + model + plant
    veh = build_vehicle(cfg)
    model = LinearBicycleModel(veh, Ts=cfg["mpc"]["Ts"])
    plant = NonlinearPlant(veh, Ts=cfg["mpc"]["Ts"])

    # 3) Build MPC
    mpc = build_mpc(cfg, veh)

    # 4) Trajectory 
    t, psi_ref, X_ref, Y_ref = select_trajectory(
        cfg,
        cfg["sim"]["T_end"],
        cfg["mpc"]["Ts"],
        cfg["sim"]["vx"]
    )

    # (debug)
    # DEBUG 1: trajectory generation
    print("\n=== DEBUG: TRAJECTORY GENERATION ===")
    print(f"trajectory type        : {cfg['sim']['trajectory']}")
    print(f"vx config              : {cfg['sim']['vx']}")
    print(f"T_end                  : {cfg['sim']['T_end']}")
    print(f"Ts                     : {cfg['mpc']['Ts']}")
    print(f"expected vx*T_end      : {cfg['sim']['vx'] * cfg['sim']['T_end']:.3f}")

    print(f"t range                : [{t[0]:.3f}, {t[-1]:.3f}]")
    print(f"len(t)                 : {len(t)}")

    print(f"X_ref min/max          : [{np.min(X_ref):.3f}, {np.max(X_ref):.3f}]")
    print(f"Y_ref min/max          : [{np.min(Y_ref):.3f}, {np.max(Y_ref):.3f}]")
    print(f"psi_ref min/max        : [{np.min(psi_ref):.3f}, {np.max(psi_ref):.3f}]")

    dx_ref = np.diff(X_ref)
    print(f"sum(diff(X_ref))       : {np.sum(dx_ref):.3f}")

    # 5) Breaking logic
    speed_planner_mode = cfg["speed_planner"]["model"]

    if speed_planner_mode == "model_1":
        # Speed planner mark 1
        vx_profile_preview = generate_speed_profile_mark_1(
            psi_ref,
            X_ref,
            Y_ref,
            v_nominal=cfg["sim"]["vx"],
            a_lat_max=6.0,          
            smoothing_alpha=0.3
        )
    elif speed_planner_mode == "model_2":
        # Speed planner mark 2
        vx_profile_preview = generate_speed_profile_mark_2(
            psi_ref,
            X_ref,
            Y_ref,
            v_nominal=cfg["sim"]["vx"],
            a_lat_max=6.0,
            preview_distance=70.0,   
            smoothing_alpha=0.1
        )
    elif speed_planner_mode == "model_3":
        # Speed planner mark 3
        vx_profile_preview = generate_speed_profile_mark_3(
        psi_ref,
        X_ref,
        Y_ref,
        v_nominal=cfg["sim"]["vx"],
        a_lat_max=4.0,
        preview_distance=70.0,
        smoothing_alpha=0.25,
        wheelbase=veh.lf + veh.lr,
        delta_max=cfg["mpc"]["delta_max"],
        a_brake_max=6.0,
        a_acc_max=2.0,
    )

    x_dot_ref = vx_profile_preview 
    x_dot_ref = np.maximum(x_dot_ref, 1.0) 

    # (debug)
    # DEBUG 2: speed profile
    print("\n=== DEBUG: SPEED PROFILE ===")
    print(f"x_dot_ref min/max      : [{np.min(x_dot_ref):.3f}, {np.max(x_dot_ref):.3f}]")
    print(f"x_dot_ref mean         : {np.mean(x_dot_ref):.3f}")
    print(f"approx distance by int : {np.sum(x_dot_ref) * cfg['mpc']['Ts']:.3f}")

    # 6) Simulator_2
    sim = Simulator(
        model, mpc, Ts=cfg["mpc"]["Ts"], plant=plant,
        ddelta_min=cfg["mpc"]["ddelta_min"], ddelta_max=cfg["mpc"]["ddelta_max"],
        da_min=cfg["mpc"]["da_min"],         da_max=cfg["mpc"]["da_max"],
        delta_min=cfg["mpc"]["delta_min"],   delta_max=cfg["mpc"]["delta_max"],
        a_min=cfg["mpc"]["a_min"], a_max=cfg["mpc"]["a_max"],
    )

    # 7) Initial state for Mark-2
    x0 = np.array(
        [x_dot_ref[0], 0.0, psi_ref[0], 0.0, X_ref[0], Y_ref[0]],
        dtype=float
    )

    X, U, Ypred_list, meta = sim.run(
        t, x_dot_ref, psi_ref, X_ref, Y_ref,
        x0=x0, u0=(0.0, 0.0)
    )

    # (debug)
    # DEBUG 3: simulator output
    print("\n=== DEBUG: SIMULATION OUTPUT ===")
    print(f"X shape                : {X.shape}")
    print(f"U shape                : {U.shape}")

    if X.shape[1] >= 6:
        print(f"X_actual min/max       : [{np.min(X[:,4]):.3f}, {np.max(X[:,4]):.3f}]")
        print(f"Y_actual min/max       : [{np.min(X[:,5]):.3f}, {np.max(X[:,5]):.3f}]")
        print(f"psi_actual min/max     : [{np.min(X[:,2]):.3f}, {np.max(X[:,2]):.3f}]")
        print(f"x_dot_actual min/max   : [{np.min(X[:,0]):.3f}, {np.max(X[:,0]):.3f}]")
        print(f"approx actual distance : {X[-1,4] - X[0,4]:.3f}")

    # 8) Summary Performance Logs
    print_analysis_summary(meta)

    plot_mpc_analysis(
        t,
        X,
        U,
        X_ref,
        Y_ref,
        psi_ref,
        meta,
        x_dot_ref=x_dot_ref
    )

    # (debug)
    # DEBUG 4: what animation receives
    print("\n=== DEBUG: ANIMATION INPUT ===")
    print(f"meta keys              : {list(meta.keys())}")
    print(f"meta vx                : {meta.get('vx', None)}")
    print(f"meta Ts                : {meta.get('Ts', None)}")
    print(f"X_ref max for plot     : {np.max(X_ref):.3f}")
    print(f"X actual max for plot  : {np.max(X[:,4]):.3f}")

    # 9) Animation
    animate_results(
        t,
        X,
        U,                      
        Ypred_list,
        meta,
        X_ref=X_ref,
        Y_ref=Y_ref,
        psi_ref=psi_ref,
        show_telemetry=True
    )

    # 10) Save Logs
    refs = {
        "psi_ref": psi_ref.tolist(),
        "X_ref": X_ref.tolist(),
        "Y_ref": Y_ref.tolist(),
        "x_dot_ref": x_dot_ref.tolist(),
    }
    save_run_json(
        "runs/mini_baseline/run_log.json",
        t, X, U,
        refs=refs,
        meta=meta,
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
