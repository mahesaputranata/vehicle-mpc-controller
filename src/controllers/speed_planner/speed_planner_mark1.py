# src/controllers/speed_planner/speed_planner_mark1.py

import numpy as np


# 1) Curvature Computation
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
    return kappa


# 2) Safe Speed from Lateral Acceleration Limit
def compute_safe_speed(kappa, v_nominal=20.0, a_lat_max=6.0):
    kappa = np.asarray(kappa, dtype=float)

    v_safe = np.sqrt(a_lat_max / (np.abs(kappa) + 1e-6))
    v_profile = np.minimum(v_nominal, v_safe)

    return v_profile

def compute_safe_speed_preview(kappa, v_nominal, a_lat_max, preview_steps=50):

    n = len(kappa)
    v_profile = np.zeros(n)

    for k in range(n):
        end = min(n, k + preview_steps)
        kappa_window = np.abs(kappa[k:end])
        kappa_max = np.max(kappa_window)

        v_curve = np.sqrt(a_lat_max / (kappa_max + 1e-6))
        v_profile[k] = min(v_nominal, v_curve)

    return v_profile



# 3) Smooth Speed Profile (Low-pass filter)
def smooth_speed_profile(v_profile, alpha=0.1):
    v_profile = np.asarray(v_profile, dtype=float)

    v_smooth = np.copy(v_profile)
    for i in range(1, len(v_profile)):
        v_smooth[i] = alpha * v_profile[i] + (1.0 - alpha) * v_smooth[i-1]

    return v_smooth


# 4) Full Speed Planner Pipeline
def generate_speed_profile_mark_1(
    psi_ref,
    X_ref,
    Y_ref,
    v_nominal=20.0,
    a_lat_max=6.0,
    smoothing_alpha=0.3
):
    

    kappa = compute_curvature(psi_ref, X_ref, Y_ref)

    v_raw = compute_safe_speed_preview(
        kappa,
        v_nominal=v_nominal,
        a_lat_max=a_lat_max,
        preview_steps=50
    )


    v_smooth = smooth_speed_profile(
        v_raw,
        alpha=smoothing_alpha
    )

    return v_smooth
