# src/visualization/animate.py

import numpy as np
import matplotlib as mpl
mpl.rcParams['path.simplify'] = True
mpl.rcParams['agg.path.chunksize'] = 20000
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon
import itertools


# Helpers

def _nice_ylim(arr, pad_frac=0.10):
    arr = np.asarray(arr, dtype=float)
    mn = float(np.min(arr)); mx = float(np.max(arr))
    if not np.isfinite(mn) or not np.isfinite(mx):
        return (-1.0, 1.0)
    if abs(mx - mn) < 1e-12:
        pad = 1.0 if abs(mx) < 1e-6 else abs(mx) * pad_frac
        return (mx - pad, mx + pad)
    pad = (mx - mn) * pad_frac
    return (mn - pad, mx + pad)

def _wheel_segment(cx, cy, theta, L_m):
    c, s = np.cos(theta), np.sin(theta)
    x1 = cx - 0.5*L_m*c; y1 = cy - 0.5*L_m*s
    x2 = cx + 0.5*L_m*c; y2 = cy + 0.5*L_m*s
    return [x1, x2], [y1, y2]

def _rotate_translate(points_xy, yaw, tx, ty):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s,  c]])
    return (points_xy @ R.T) + np.array([tx, ty])

def _clip(v, lo, hi):
    return max(lo, min(hi, v))

def plan_dynamic_layout(xmin, xmax, ymin, ymax,
                        zoom_in=3.8,         
                        tel_row_in=1.25,     
                        tel_rows=3,
                        spacer_in=0.35,
                        MAIN_W_PER_100M=2.3, MAIN_H_PER_100M=1.9,
                        MAIN_W_CLAMP=(8.5, 20.0),
                        MAIN_H_CLAMP=(6.5, 13.0)):
    
    W = float(xmax - xmin + 1e-6)
    H = float(ymax - ymin + 1e-6)
    main_w_in = _clip((W/100.0)*MAIN_W_PER_100M + 8.0, *MAIN_W_CLAMP)
    main_h_in = _clip((H/100.0)*MAIN_H_PER_100M + 6.0, *MAIN_H_CLAMP)
    right_w_in = max(zoom_in, 4.2)
    right_h_in = max(zoom_in, tel_rows*tel_row_in)
    fig_h_in = max(main_h_in, right_h_in)
    fig_w_in = main_w_in + spacer_in + right_w_in
    width_ratios  = [main_w_in, spacer_in, right_w_in]
    height_ratios = [0.5*fig_h_in, 0.5*fig_h_in]  
    return fig_w_in, fig_h_in, width_ratios, height_ratios, right_w_in, main_h_in

def ackermann_front_angles(delta, L, track_f):
    if abs(np.tan(delta)) < 1e-9:
        return delta, delta
    s = np.sign(delta) if delta != 0 else 1.0
    R = L / abs(np.tan(delta))  
    d_in  = np.arctan(L / max(1e-9, R - track_f/2.0))
    d_out = np.arctan(L / (R + track_f/2.0))
    if s > 0:
        return s*d_in, s*d_out
    else:
        return s*d_out, s*d_in

# Main Animation

def animate_results(
    t, X, U, Ypred_list, meta,
    X_ref=None, Y_ref=None, save_path=None,
    zoom_half_window=8.0, equal_overview=True,
    show_telemetry=True, psi_ref=None
):
    vx   = float(meta.get("vx", 5.0))
    Ts   = float(meta.get("Ts", (t[1]-t[0]) if len(t) > 1 else 0.05))
    lf   = float(meta.get("lf", 1.40))
    lr   = float(meta.get("lr", 1.17))
    track_f = float(meta.get("track_f", 1.55))
    track_r = float(meta.get("track_r", 1.53))
    wheel_len = float(meta.get("wheel_len", 0.6))
    render_mode = meta.get("render_mode", "bicycle")
    FOUR = (render_mode == "four_wheel_visual")

    # Body
    front_ov = float(meta.get("front_overhang", 0.0))
    rear_ov  = float(meta.get("rear_overhang", 0.0))
    body_wid = float(meta.get("body_width", max(track_f, track_r)))
    x_front =  lf + front_ov
    x_rear  = -lr - rear_ov
    half_W  = 0.5 * body_wid
    body_local = np.array([[ x_front, +half_W],
                           [ x_front, -half_W],
                           [ x_rear,  -half_W],
                           [ x_rear,  +half_W]])

    X = np.asarray(X, dtype=float)
    N = len(t)
    if X.shape[0] != N:
        raise ValueError(f"X first dimension must match len(t). Got X.shape={X.shape}, len(t)={N}")

    nx = X.shape[1]
    psi_idx = 2
    Y_idx   = 5 
    Xworld = X[:, 4]

    psi  = X[:, psi_idx]
    Ypos = X[:, Y_idx]

    x_dot_arr   = X[:, 0] if nx == 6 else None
    y_dot_arr   = X[:, 1] if nx == 6 else None
    psi_dot_arr = X[:, 3] if nx == 6 else None

    a_lat_arr = None
    if nx == 6:
        a_lat_arr = x_dot_arr * psi_dot_arr  

    U_arr = np.asarray(U, dtype=float)

    a_arr = None
    if U_arr.ndim == 2 and U_arr.shape[1] == 2:
        delta_arr = U_arr[:, 0] 
        a_arr     = U_arr[:, 1] 
    elif U_arr.ndim == 2 and U_arr.shape[1] == 1:
        delta_arr = U_arr[:, 0]
    else:
        delta_arr = U_arr.squeeze()
        if delta_arr.ndim != 1:
            raise ValueError(f"U must be (N,), (N,1), or (N,2). Got shape={U_arr.shape}")

    x_min, x_max = float(np.min(Xworld)), float(np.max(Xworld))
    if Y_ref is not None:
        y_min, y_max = float(np.min(Y_ref)), float(np.max(Y_ref))
    else:
        y_min, y_max = float(np.min(Ypos)), float(np.max(Ypos))

    fig_w_in, fig_h_in, width_ratios, height_ratios, _, _ = plan_dynamic_layout(
        x_min, x_max, y_min, y_max,
        zoom_in=3.8, tel_row_in=1.25, tel_rows=6, spacer_in=0.35,
        MAIN_W_PER_100M=2.3, MAIN_H_PER_100M=1.9,
        MAIN_W_CLAMP=(8.5, 20.0), MAIN_H_CLAMP=(6.5, 13.0)
    )

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    
    fig_car = plt.figure(figsize=(6, 6))
    try: fig_car.canvas.manager.set_window_title("Car (Local Zoom)")
    except Exception: pass

    ax_car = fig_car.add_subplot(111)
    ax_car.set_xlabel("x_local [m]")
    ax_car.set_ylabel("y_local [m]")
    ax_car.set_aspect("equal", adjustable="box")
    ax_car.grid(True)

    a = float(zoom_half_window)
    ax_car.set_xlim([-a, a])
    ax_car.set_ylim([-a, a])

    try: fig.canvas.manager.set_window_title("MPC Simulation")
    except Exception: pass

    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[3.8, 0.3, 1.9],
        wspace=0.30
    )

    ax_traj = fig.add_subplot(gs[0, 0])
    ax_traj.set_xlabel("X [m]")
    ax_traj.set_ylabel("Y [m]")
    ax_traj.grid(True)

    right_gs = gs[0, 2].subgridspec(8, 1, hspace=0.30)

    ax_zoom = fig.add_subplot(right_gs[0:2, 0])
    ax_zoom.set_xlabel("x_local [m]")
    ax_zoom.set_ylabel("y_local [m]")
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.grid(True)

    a = float(zoom_half_window)
    ax_zoom.set_xlim([-a, a])
    ax_zoom.set_ylim([-a, a])

    if show_telemetry:
        ax_u     = fig.add_subplot(right_gs[2, 0])
        ax_a     = fig.add_subplot(right_gs[3, 0], sharex=ax_u)
        ax_psi   = fig.add_subplot(right_gs[4, 0], sharex=ax_u)
        ax_psid  = fig.add_subplot(right_gs[5, 0], sharex=ax_u)
        ax_ydot  = fig.add_subplot(right_gs[6, 0], sharex=ax_u)
        ax_alat  = fig.add_subplot(right_gs[7, 0], sharex=ax_u)

        ax_u.set_ylabel("δ [rad]"); ax_u.grid(True)
        ax_a.set_ylabel("a [m/s²]"); ax_a.grid(True)
        ax_psi.set_ylabel("ψ [rad]"); ax_psi.grid(True)
        ax_psid.set_ylabel("ψ̇ [rad/s]"); ax_psid.grid(True)
        ax_ydot.set_ylabel("ẏ [m/s]"); ax_ydot.grid(True)
        ax_alat.set_ylabel("a_lat [m/s²]"); ax_alat.set_xlabel("time [s]"); ax_alat.grid(True)

    main_zoom_factor = float(meta.get("main_zoom_factor", 1.0))
    xc = 0.5*(x_min+x_max); yc = 0.5*(y_min+y_max)
    Wx = (x_max-x_min); Hy = (y_max-y_min)
    if main_zoom_factor > 1.0:
        ax_traj.set_xlim([xc - 0.5*Wx/main_zoom_factor, xc + 0.5*Wx/main_zoom_factor])
        ax_traj.set_ylim([yc - 0.5*Hy/main_zoom_factor, yc + 0.5*Hy/main_zoom_factor])
    else:
        ax_traj.set_xlim([x_min, x_max]); ax_traj.set_ylim([y_min - 2.0, y_max + 2.0])
    if equal_overview: ax_traj.set_aspect('equal', adjustable='box')

    if X_ref is not None and Y_ref is not None:
        Xr, Yr = np.asarray(X_ref), np.asarray(Y_ref)
        if len(Xr) > 5000:
            step = max(1, len(Xr)//5000); Xr, Yr = Xr[::step], Yr[::step]
        ax_traj.plot(Xr, Yr, "--", lw=1.0, alpha=0.9, zorder=0, label="Reference")
        ax_traj.legend(loc="best", fontsize="x-small")

    body_poly_traj = Polygon(
        np.zeros((4, 2)),
        closed=True,
        fill=False,
        lw=2.5,
        edgecolor="#444444",
        animated=True
    )
    ax_traj.add_patch(body_poly_traj)

    body_poly_zoom = Polygon(
        np.zeros((4, 2)),
        closed=True,
        fill=False,
        lw=2.5,
        edgecolor="#444444",
        animated=True
    )
    ax_zoom.add_patch(body_poly_zoom)

    sim_path_line, = ax_traj.plot([], [], lw=1.6, alpha=0.9, animated=True, zorder=1)
    pred_traj,     = ax_traj.plot([], [], lw=1, animated=True)

    if FOUR:
        rearL_traj,  = ax_traj.plot([], [], lw=3, color="black", animated=True)
        rearR_traj,  = ax_traj.plot([], [], lw=3, color="black", animated=True)
        frontL_traj, = ax_traj.plot([], [], lw=3, color="black", animated=True)
        frontR_traj, = ax_traj.plot([], [], lw=3, color="black", animated=True)

        rearL_zoom,  = ax_zoom.plot([], [], lw=3, color="black", animated=True)
        rearR_zoom,  = ax_zoom.plot([], [], lw=3, color="black", animated=True)
        frontL_zoom, = ax_zoom.plot([], [], lw=3, color="black", animated=True)
        frontR_zoom, = ax_zoom.plot([], [], lw=3, color="black", animated=True)

        fspan_traj, = ax_traj.plot([], [], lw=2, color="black", animated=True)
        rspan_traj, = ax_traj.plot([], [], lw=2, color="black", animated=True)
        fspan_zoom, = ax_zoom.plot([], [], lw=2, color="black", animated=True)
        rspan_zoom, = ax_zoom.plot([], [], lw=2, color="black", animated=True)
    else:
        rear_traj,  = ax_traj.plot([], [], lw=3, animated=True)
        front_traj, = ax_traj.plot([], [], lw=3, animated=True)
        rear_zoom,  = ax_zoom.plot([], [], lw=3, animated=True)
        front_zoom, = ax_zoom.plot([], [], lw=3, animated=True)
        fspan_traj = rspan_traj = fspan_zoom = rspan_zoom = None

    aa_lines = [pred_traj]
    if FOUR:
        aa_lines += [rearL_traj, rearR_traj, frontL_traj, frontR_traj,
                     rearL_zoom, rearR_zoom, frontL_zoom, frontR_zoom]
    else:
        aa_lines += [rear_traj, front_traj, rear_zoom, front_zoom]
    for ln in aa_lines: ln.set_antialiased(False)

    artists_all = [body_poly_traj, body_poly_zoom, pred_traj, sim_path_line]
    if FOUR:
        artists_all += [rearL_traj, rearR_traj, frontL_traj, frontR_traj,
                        rearL_zoom, rearR_zoom, frontL_zoom, frontR_zoom,
                        fspan_traj, rspan_traj, fspan_zoom, rspan_zoom]
    else:
        artists_all += [rear_traj, front_traj, rear_zoom, front_zoom]

    # Telemetry line objects 
    line_u = line_a = line_psi = line_psid = line_ydot = line_alat = None
    line_psi_ref = None

    if show_telemetry:
        line_u, = ax_u.plot([], [], lw=1.8, animated=True, label="δ")

        if a_arr is not None:
            line_a, = ax_a.plot([], [], lw=1.6, animated=True, label="a")

        line_psi, = ax_psi.plot([], [], lw=1.6, animated=True, label="ψ")

        if psi_dot_arr is not None:
            line_psid, = ax_psid.plot([], [], lw=1.6, animated=True, label="ψ̇")

        if y_dot_arr is not None:
            line_ydot, = ax_ydot.plot([], [], lw=1.6, animated=True, label="ẏ")

        if a_lat_arr is not None:
            line_alat, = ax_alat.plot([], [], lw=1.6, animated=True, label="a_lat")

        if psi_ref is not None:
            line_psi_ref, = ax_psi.plot([], [], "--", lw=1.2, animated=True, label="ψ_ref")

        # legends
        ax_u.legend(loc="upper right", fontsize="x-small")
        if line_a is not None: ax_a.legend(loc="upper right", fontsize="x-small")
        ax_psi.legend(loc="upper right", fontsize="x-small")
        if line_psid is not None: ax_psid.legend(loc="upper right", fontsize="x-small")
        if line_ydot is not None: ax_ydot.legend(loc="upper right", fontsize="x-small")
        if line_alat is not None: ax_alat.legend(loc="upper right", fontsize="x-small")

        # x limits
        for ax in [ax_u, ax_a, ax_psi, ax_psid, ax_ydot, ax_alat]:
            if ax is not None:
                ax.set_xlim([t[0], t[-1]])
        
        # y limits (stable)
        ax_u.set_ylim(_nice_ylim(delta_arr))
        if ax_a is not None and a_arr is not None: ax_a.set_ylim(_nice_ylim(a_arr))
        ax_psi.set_ylim(_nice_ylim(psi))
        if ax_psid is not None and psi_dot_arr is not None: ax_psid.set_ylim(_nice_ylim(psi_dot_arr))
        if ax_ydot is not None and y_dot_arr is not None: ax_ydot.set_ylim(_nice_ylim(y_dot_arr))
        if ax_alat is not None and a_lat_arr is not None: ax_alat.set_ylim(_nice_ylim(a_lat_arr))

        artists_all += [
            ln for ln in [
                line_u, line_a, line_psi,
                line_psid, line_ydot,
                line_alat, line_psi_ref
            ] if ln is not None
        ]

    def init():
        body_poly_traj.set_xy(np.zeros((4, 2)))
        body_poly_zoom.set_xy(np.zeros((4, 2)))
        pred_traj.set_data([], []); sim_path_line.set_data([], [])
        if FOUR:
            for ln in (rearL_traj, rearR_traj, frontL_traj, frontR_traj,
                       rearL_zoom, rearR_zoom, frontL_zoom, frontR_zoom,
                       fspan_traj, rspan_traj, fspan_zoom, rspan_zoom):
                ln.set_data([], [])
        else:
            for ln in (rear_traj, front_traj, rear_zoom, front_zoom):
                ln.set_data([], [])
        if show_telemetry:
            for ln in [line_u, line_a, line_psi, line_psid, line_ydot, line_alat, line_psi_ref]:
                if ln is not None:
                    ln.set_data([], [])

        return artists_all

    def update(frame_idx):
        k = frame_idx % N
        x_c = Xworld[k]; y_c = Ypos[k]; yaw = psi[k]; delta = float(delta_arr[k])
        L = lf + lr

        x_f = x_c + lf*np.cos(yaw); y_f = y_c + lf*np.sin(yaw)
        x_r = x_c - lr*np.cos(yaw); y_r = y_c - lr*np.sin(yaw)

        latx, laty = np.sin(yaw), -np.cos(yaw)

        body_poly_traj.set_xy(_rotate_translate(body_local, yaw, x_c, y_c))
        body_poly_zoom.set_xy(_rotate_translate(body_local, yaw, 0.0, 0.0))

        if (Ypred_list is not None) and (k < len(Ypred_list)) and (Ypred_list[k] is not None):
            Ypk = np.asarray(Ypred_list[k])

            if Ypk.ndim == 2 and Ypk.shape[1] >= 2:
                Yp = Ypk[:, -1]  
            else:
                Yp = None

            if Yp is not None:
                if X_ref is not None:
                    start = min(k+1, len(X_ref)); end = min(start + len(Yp), len(X_ref))
                    Xp = X_ref[start:end]; Yp = Yp[:len(Xp)]
                else:
                    X0 = Xworld[k]; Xp = X0 + np.arange(1, len(Yp)+1)*vx*Ts
                pred_traj.set_data(Xp, Yp)
            else:
                pred_traj.set_data([], [])
        else:
            pred_traj.set_data([], [])

        win = int(meta.get("breadcrumb_window", 3000))
        k0 = max(0, k+1-win)
        sim_path_line.set_data(Xworld[k0:k+1], Ypos[k0:k+1])

        if FOUR:
            fLx, fLy = x_f + 0.5*track_f*latx, y_f + 0.5*track_f*laty
            fRx, fRy = x_f - 0.5*track_f*latx, y_f - 0.5*track_f*laty
            rLx, rLy = x_r + 0.5*track_r*latx, y_r + 0.5*track_r*laty
            rRx, rRy = x_r - 0.5*track_r*latx, y_r - 0.5*track_r*laty

            # Ackermann
            dFL, dFR = ackermann_front_angles(delta, L=L, track_f=track_f)

            # Wheels (trajectory view)
            rearL_traj.set_data(*_wheel_segment(rLx, rLy, yaw,      wheel_len))
            rearR_traj.set_data(*_wheel_segment(rRx, rRy, yaw,      wheel_len))
            frontL_traj.set_data(*_wheel_segment(fLx, fLy, yaw+dFL, wheel_len))
            frontR_traj.set_data(*_wheel_segment(fRx, fRy, yaw+dFR, wheel_len))

            # Axle spans
            fspan_traj.set_data([fLx, fRx], [fLy, fRy])
            rspan_traj.set_data([rLx, rRx], [rLy, rRy])

            # Zoom (local)
            fLx_l, fLy_l = fLx - x_c, fLy - y_c
            fRx_l, fRy_l = fRx - x_c, fRy - y_c
            rLx_l, rLy_l = rLx - x_c, rLy - y_c
            rRx_l, rRy_l = rRx - x_c, rRy - y_c

            rearL_zoom.set_data(*_wheel_segment(rLx_l, rLy_l, yaw,      wheel_len))
            rearR_zoom.set_data(*_wheel_segment(rRx_l, rRy_l, yaw,      wheel_len))
            frontL_zoom.set_data(*_wheel_segment(fLx_l, fLy_l, yaw+dFL, wheel_len))
            frontR_zoom.set_data(*_wheel_segment(fRx_l, fRy_l, yaw+dFR, wheel_len))
        else:
            # Bicycle viz: single front/rear
            rx_w, ry_w = _wheel_segment(x_r, y_r, yaw,       wheel_len)
            fx_w, fy_w = _wheel_segment(x_f, y_f, yaw+delta, wheel_len)
            rear_traj.set_data(rx_w, ry_w)
            front_traj.set_data(fx_w, fy_w)

            # Zoom (locals)
            xr_loc, yr_loc = x_r - x_c, y_r - y_c
            xf_loc, yf_loc = x_f - x_c, y_f - y_c
            rear_zoom.set_data(*_wheel_segment(xr_loc, yr_loc, yaw,       wheel_len))
            front_zoom.set_data(*_wheel_segment(xf_loc, yf_loc, yaw+delta, wheel_len))

        # Telemetry
        if show_telemetry:
            window = 1500
            k0t = max(0, k+1-window)
            t_k = t[k0t:k+1]

            line_u.set_data(t_k, delta_arr[k0t:k+1])

            if a_arr is not None and line_a is not None:
                line_a.set_data(t_k, a_arr[k0t:k+1])

            line_psi.set_data(t_k, psi[k0t:k+1])
            if line_psi_ref is not None and psi_ref is not None:
                line_psi_ref.set_data(t_k, psi_ref[k0t:k+1])

            if line_psid is not None and psi_dot_arr is not None:
                line_psid.set_data(t_k, psi_dot_arr[k0t:k+1])
            if line_ydot is not None and y_dot_arr is not None:
                line_ydot.set_data(t_k, y_dot_arr[k0t:k+1])
            if line_alat is not None and a_lat_arr is not None:
                line_alat.set_data(t_k, a_lat_arr[k0t:k+1])

        return artists_all

    ani = animation.FuncAnimation(
        fig, update, init_func=init, frames=itertools.count(),
        interval=40, blit=True, repeat=False
    )

    if save_path:
        ani.save(save_path, fps=30, dpi=140)
    else:
        plt.show()
