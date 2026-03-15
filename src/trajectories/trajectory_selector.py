import numpy as np
from src.trajectories.trajectory_generator import sine_lane_change, constant_zero, wavy_circle, wavy_oval, long_wavy_highway, track_3_time, smooth_long_turn, smooth_near_right_turn, right_angle_junction, square_track

def select_trajectory(cfg, T_end, Ts, vx):
    t = np.arange(0, T_end + Ts, Ts)
    sim_cfg = cfg["sim"]
    traj = sim_cfg["trajectory"]

    if traj == "sine_lane_change":
        psi_ref, X_ref, Y_ref = sine_lane_change(
            t,
            amp=sim_cfg.get("traj_amp", 3.0),
            period=sim_cfg.get("traj_period", 6.0),
            X_speed=vx
        )
    elif traj == "track_3_time":
        L = sim_cfg.get("traj_length", 250.0)
        psi_ref, X_ref, Y_ref = track_3_time(t, vx, L=L)
    elif traj == "constant_zero":
        psi_ref, X_ref, Y_ref = constant_zero(t, X_speed=vx)
    elif traj == "wavy_circle":
        psi_ref, X_ref, Y_ref = wavy_circle(
            t,
            R=sim_cfg.get("wc_radius", 30.0),
            wave_amp=sim_cfg.get("wc_amp", 3.0),
            harmonics=sim_cfg.get("wc_harmonics", 5),
            laps=sim_cfg.get("wc_laps", 1),
            center=tuple(sim_cfg.get("wc_center", (0.0, 0.0))),
            clockwise=bool(sim_cfg.get("wc_clockwise", False)),
        )
    elif traj == "wavy_oval":
        psi_ref, X_ref, Y_ref = wavy_oval(
            t,
            a=sim_cfg.get("wo_a", 120.0),
            b=sim_cfg.get("wo_b", 60.0),
            amp=sim_cfg.get("wo_amp", 6.0),
            harmonics=sim_cfg.get("wo_harmonics", 3),
            laps=sim_cfg.get("wo_laps", 1),
            center=tuple(sim_cfg.get("wo_center", (0.0, 0.0))),
            clockwise=bool(sim_cfg.get("wo_clockwise", False)),
        )
    elif traj == "long_wavy_highway":
        psi_ref, X_ref, Y_ref = long_wavy_highway(
            t,
            total_length=sim_cfg.get("lwh_total_length", None),
            base_speed=sim_cfg.get("lwh_base_speed", vx),
            A1=sim_cfg.get("lwh_A1", 3.0),
            L1=sim_cfg.get("lwh_L1", 60.0),
            A2=sim_cfg.get("lwh_A2", 1.5),
            L2=sim_cfg.get("lwh_L2", 25.0),
            A3=sim_cfg.get("lwh_A3", 0.7),
            L3=sim_cfg.get("lwh_L3", 12.0),
            phi2=sim_cfg.get("lwh_phi2", 0.6),
            phi3=sim_cfg.get("lwh_phi3", 1.7),
        )
    elif traj == "smooth_long_turn":
        psi_ref, X_ref, Y_ref = smooth_long_turn(
            t,
            X_speed=sim_cfg.get("slt_speed", vx),
            L_turn=sim_cfg.get("slt_length", 40.0),
            y_final=sim_cfg.get("slt_y_final", 8.0),
            y0=sim_cfg.get("slt_y0", 0.0),
            hold_after=bool(sim_cfg.get("slt_hold_after", True)),
        )
    elif traj == "smooth_near_right_turn":
        psi_ref, X_ref, Y_ref = smooth_near_right_turn(
            t,
            vx=vx,
            theta_deg=sim_cfg.get("snrt_theta_deg", 10.0),
            L_pre=sim_cfg.get("snrt_L_pre", 80.0),
            L_turn=sim_cfg.get("snrt_L_turn", 80.0),
            L_post=sim_cfg.get("snrt_L_post", 80.0),
            clockwise=bool(sim_cfg.get("snrt_clockwise", False)),
        )
    elif traj == "junction_90":
        psi_ref, X_ref, Y_ref = right_angle_junction(
            t,
            vx=sim_cfg.get("vx", 10.0),
            L_pre=sim_cfg.get("j90_L_pre", 25.0),
            R=sim_cfg.get("j90_R", 8.0),
            L_post=sim_cfg.get("j90_L_post", 25.0),
            clockwise=bool(sim_cfg.get("j90_clockwise", False)),
        )
    elif traj == "square_track":
        psi_ref, X_ref, Y_ref = square_track(
            t,
            vx=sim_cfg.get("vx", vx),
            L_straight=sim_cfg.get("sq_L_straight", 40.0),
            R=sim_cfg.get("sq_R", 8.0),
            laps=sim_cfg.get("sq_laps", 1),
            clockwise=bool(sim_cfg.get("sq_clockwise", False)),
        )

    else:
        raise ValueError(f"Unknown trajectory: {traj}")

    return t, psi_ref, X_ref, Y_ref