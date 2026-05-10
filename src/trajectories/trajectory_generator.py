# src/trajectories/trajectories.py

import numpy as np

## Baseline
# 1. Constant Zerp
def constant_zero(t, X_speed=5.0):
    return (0*t, X_speed*t, 0*t)

# 2. Sine Lane Change
def sine_lane_change(t, amp=3.0, period=6.0, X_speed=5.0):
    Y_ref = amp * np.sin(2*np.pi*t/period)
    X_ref = X_speed * t

    dX = np.gradient(X_ref)
    dY = np.gradient(Y_ref)

    psi_ref = np.arctan2(dY, dX)

    return psi_ref, X_ref, Y_ref


# 3. Long Wavy Highway
def long_wavy_highway(t, total_length=None, base_speed=12.0,
                      A1=3.0, L1=60.0, A2=1.5, L2=25.0, A3=0.7, L3=12.0, phi2=0.6, phi3=1.7):

    t = np.asarray(t)
    if total_length is None:
        total_length = base_speed * (t[-1] - t[0])
    X_ref = np.linspace(0.0, total_length, num=len(t))

    Y_ref = (
        A1 * np.sin(2*np.pi * X_ref / L1) +
        A2 * np.sin(2*np.pi * X_ref / L2 + phi2) +
        A3 * np.sin(2*np.pi * X_ref / L3 + phi3)
    )

    dYdx = (
        (A1 * (2*np.pi/L1) * np.cos(2*np.pi * X_ref / L1)) +
        (A2 * (2*np.pi/L2) * np.cos(2*np.pi * X_ref / L2 + phi2)) +
        (A3 * (2*np.pi/L3) * np.cos(2*np.pi * X_ref / L3 + phi3))
    )
    psi_ref = np.arctan2(dYdx, np.ones_like(dYdx))
    return psi_ref, X_ref, Y_ref


# 4. Right Angle Junction
def right_angle_junction(
    t,
    vx=10.0,          
    L_pre=25.0,      
    R=8.0,            
    L_post=25.0,     
    clockwise=False,  
    x0=0.0,
    y0=0.0,
    psi0=0.0
):

    t = np.asarray(t, dtype=float)
    s = vx * (t - t[0])  
    theta = 0.5 * np.pi 
    L_arc = R * theta
    L_total = L_pre + L_arc + L_post

    s = np.clip(s, 0.0, L_total)

    X = np.zeros_like(s)
    Y = np.zeros_like(s)
    psi = np.zeros_like(s)

    mask1 = s <= L_pre
    X[mask1] = x0 + s[mask1]
    Y[mask1] = y0
    psi[mask1] = psi0

    Xc = x0 + L_pre
    Yc = y0

    mask2 = (s > L_pre) & (s <= L_pre + L_arc)
    sa = s[mask2] - L_pre               
    phi = sa / max(R, 1e-9)            

    if not clockwise:
        X[mask2] = Xc + R * np.sin(phi)
        Y[mask2] = Yc + R * (1.0 - np.cos(phi))
        psi[mask2] = psi0 + phi
    else:
        X[mask2] = Xc + R * np.sin(phi)
        Y[mask2] = Yc - R * (1.0 - np.cos(phi))
        psi[mask2] = psi0 - phi

    X_end = Xc + R
    Y_end = (Yc + R) if not clockwise else (Yc - R)

    mask3 = s > (L_pre + L_arc)
    sp = s[mask3] - (L_pre + L_arc)

    X[mask3] = X_end
    Y[mask3] = Y_end + (sp if not clockwise else -sp)
    psi[mask3] = psi0 + (theta if not clockwise else -theta)

    psi = np.unwrap(psi)
    return psi, X, Y
