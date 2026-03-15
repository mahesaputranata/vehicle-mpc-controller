# src/controllers/speed_planner/speed_planner_mark3.py

import numpy as np

def compute_curvature(psi_ref, X_ref, Y_ref):
    psi_ref = np.asarray(psi_ref, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    Y_ref = np.asarray(Y_ref, dtype=float)

    dpsi = np.gradient(psi_ref)
    dX = np.gradient(X_ref)
    dY = np.gradient(Y_ref)

    ds = np.sqrt(dX**2 + dY**2)
    ds = np.maximum(ds, 1e-6)

    kappa = dpsi / ds
    return kappa, ds


def compute_safe_speed_preview(
    psi_ref,
    X_ref,
    Y_ref,
    v_nominal=20.0,
    a_lat_max=6.0,
    preview_distance=30.0,
    wheelbase=2.5,
    delta_max=0.5236,
):


    kappa, ds = compute_curvature(psi_ref, X_ref, Y_ref)

    s_path = np.cumsum(ds)
    n = len(kappa)

    v_profile = np.zeros(n)
    kappa_steer_max = np.tan(delta_max) / max(wheelbase, 1e-6)

    for k in range(n):
        s_current = s_path[k]
        s_limit = s_current + preview_distance

        window_indices = np.where((s_path >= s_current) & (s_path <= s_limit))[0]

        if len(window_indices) == 0:
            kappa_max = np.abs(kappa[k])
        else:
            kappa_max = np.max(np.abs(kappa[window_indices]))

        v_lat = np.sqrt(a_lat_max / (kappa_max + 1e-6))
        if len(window_indices) == 0:
            kappa_max = np.abs(kappa[k])
        else:
            kappa_max = np.percentile(np.abs(kappa[window_indices]), 95)

        v_curve = np.sqrt(a_lat_max / (kappa_max + 1e-6))

        v_profile[k] = max(1.0, min(v_nominal, v_curve))

    return v_profile, kappa, ds


def apply_braking_accel_limits(v_profile, ds, a_brake_max=4.0, a_acc_max=2.0):


    v_profile = np.asarray(v_profile, dtype=float).copy()
    n = len(v_profile)

    for k in range(n - 2, -1, -1):
        v_allowed = np.sqrt(max(v_profile[k + 1]**2 + 2.0 * a_brake_max * ds[k], 0.0))
        v_profile[k] = min(v_profile[k], v_allowed)

    for k in range(n - 1):
        v_allowed = np.sqrt(max(v_profile[k]**2 + 2.0 * a_acc_max * ds[k], 0.0))
        v_profile[k + 1] = min(v_profile[k + 1], v_allowed)

    return v_profile


def smooth_speed_profile(v_profile, alpha=0.1):
    v_profile = np.asarray(v_profile, dtype=float)
    v_smooth = np.copy(v_profile)

    for i in range(1, len(v_profile)):
        v_smooth[i] = alpha * v_profile[i] + (1.0 - alpha) * v_smooth[i - 1]

    return v_smooth


def generate_speed_profile_mark_3(
    psi_ref,
    X_ref,
    Y_ref,
    v_nominal=20.0,
    a_lat_max=6.0,
    preview_distance=70.0,
    smoothing_alpha=0.3,
    wheelbase=2.5,
    delta_max=0.5236,
    a_brake_max=4.0,
    a_acc_max=2.0,
):

    v_raw, kappa, ds = compute_safe_speed_preview(
        psi_ref,
        X_ref,
        Y_ref,
        v_nominal=v_nominal,
        a_lat_max=a_lat_max,
        preview_distance=preview_distance,
        wheelbase=wheelbase,
        delta_max=delta_max,
    )

    v_feasible = apply_braking_accel_limits(
        v_raw,
        ds,
        a_brake_max=a_brake_max,
        a_acc_max=a_acc_max,
    )

    v_smooth = smooth_speed_profile(v_feasible, alpha=smoothing_alpha)

    return v_smooth