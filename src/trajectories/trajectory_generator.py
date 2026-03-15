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

## Smooth Curvature Tracking
# 3. Smooth Long Turn
def smooth_long_turn(
    t,
    X_speed=12.0,    
    L_turn=180.0,     
    y_final=6.0,      
    y0=0.0,          
    hold_after=True   
):
    t = np.asarray(t)
    X_ref = X_speed * (t - t[0])

    s = np.clip(X_ref / L_turn, 0.0, 1.0)
    h = 6*s**5 - 15*s**4 + 10*s**3
    Y_ref = y0 + y_final * h

    if not hold_after:
        pass

    dh_ds = 30*s**4 - 60*s**3 + 30*s**2
    dYdX = y_final * dh_ds / L_turn

    psi_ref = np.arctan2(dYdX, np.ones_like(dYdX))
    return psi_ref, X_ref, Y_ref

# 4. Long Wavy Highway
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

## Moderate Complexity
# 5. Track 3 Time
def track_3_by_length(L=250.0, n=1001,
                      a=None, b=None,
                      A=8.0, f=0.01, x_shift=7-100):

    x = np.linspace(0.0, L, n)

    if a is None:
        a = -28.0 / (100.0**2) / 1.1
    if b is None:
        b = 14.0 if a < 0 else -14.0
    y1 = a * (x + x_shift)**2 + b
    y2 = A * np.sin(2.0 * np.pi * f * x)

    y = 0.5 * (y1 + y2)

    dy_dx = np.gradient(y, x)          
    psi = np.arctan2(dy_dx, 1.0)       

    return psi, x, y

def track_3_time(t, vx, L=250.0, n_path=4001, **kwargs):

    psi_path, X_path, Y_path = track_3_by_length(L=L, n= n_path, **kwargs)

    s = np.clip(vx * np.asarray(t), 0.0, L)

    X_ref  = s
    Y_ref  = np.interp(s, X_path, Y_path)
    psi_ref = np.interp(s, X_path, psi_path)

    return psi_ref, X_ref, Y_ref

# 6. Wavy Circle
def wavy_circle(t, R=30.0, wave_amp=3.0, harmonics=5, laps=1, center=(0.0, 0.0), clockwise=False):
    t = np.asarray(t)
    cx, cy = center
    sgn = -1.0 if clockwise else 1.0
    theta = sgn * (2*np.pi * laps) * (t - t[0]) / (t[-1] - t[0])
    r = R + wave_amp * np.sin(harmonics * theta)
    X_ref = cx + r * np.cos(theta)
    Y_ref = cy + r * np.sin(theta)
    r_dot = wave_amp * harmonics * np.cos(harmonics * theta)
    dX_dtheta = r_dot * np.cos(theta) - r * np.sin(theta)
    dY_dtheta = r_dot * np.sin(theta) + r * np.cos(theta)
    psi_ref = np.unwrap(np.arctan2(dY_dtheta, dX_dtheta))
    return psi_ref, X_ref, Y_ref

# 7. Wavy Oval
def wavy_oval(t, a=120.0, b=60.0, amp=6.0, harmonics=3, laps=1, center=(0.0,0.0), clockwise=False):
    t = np.asarray(t)
    cx, cy = center
    sgn = -1.0 if clockwise else 1.0
    theta = sgn * (2*np.pi * laps) * (t - t[0]) / (t[-1] - t[0])

    m = harmonics
    mod = 1.0 + (amp / max(a, b)) * np.sin(m * theta)  
    a_t = a * mod
    b_t = b * mod

    X_ref = cx + a_t * np.cos(theta)
    Y_ref = cy + b_t * np.sin(theta)

    da = (amp / max(a, b)) * a * m * np.cos(m * theta)
    db = (amp / max(a, b)) * b * m * np.cos(m * theta)
    dX_dtheta = -a_t * np.sin(theta) + da * np.cos(theta)
    dY_dtheta =  b_t * np.cos(theta) + db * np.sin(theta)
    psi_ref = np.unwrap(np.arctan2(dY_dtheta, dX_dtheta))
    return psi_ref, X_ref, Y_ref



## High Curvature Challenge
# 8. Smooth Near Right Turn
def smooth_near_right_turn(
    t,
    vx=10.0,               
    theta_deg=85.0,        
    L_pre=30.0,           
    L_turn=25.0,           
    L_post=30.0,           
    clockwise=False
):

    t = np.asarray(t)
    s = vx * (t - t[0])  

    theta = np.deg2rad(theta_deg) * (-1.0 if clockwise else 1.0)
    L_total = L_pre + L_turn + L_post

    s_clip = np.clip(s, 0.0, L_total)

    psi = np.zeros_like(s_clip)

    u = (s_clip - L_pre) / max(L_turn, 1e-9)
    u = np.clip(u, 0.0, 1.0)

    h = 6*u**5 - 15*u**4 + 10*u**3
    psi = theta * h

    ds = np.gradient(s_clip)
    X = np.cumsum(np.cos(psi) * ds)
    Y = np.cumsum(np.sin(psi) * ds)

    psi = np.unwrap(psi)

    return psi, X, Y

# 9. Right Angle Junction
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


## Stress Test
# 10. Square Track
def square_track(
    t,
    vx=10.0,
    L_straight=40.0,   
    R=8.0,             
    laps=1,
    clockwise=False
):

    t = np.asarray(t, dtype=float)
    s = vx * (t - t[0])

    theta = 0.5 * np.pi
    L_arc = R * theta
    L_segment = L_straight + L_arc
    L_loop = 4 * L_segment
    L_total = laps * L_loop

    s = np.mod(s, L_loop)  

    X = np.zeros_like(s)
    Y = np.zeros_like(s)
    psi = np.zeros_like(s)

    x0, y0 = 0.0, 0.0
    direction = -1.0 if clockwise else 1.0

    seg_id = (s // L_segment).astype(int)
    s_local = s - seg_id * L_segment

    for k in range(4):

        mask = seg_id == k

        angle_offset = direction * k * theta

        mask_straight = mask & (s_local <= L_straight)
        mask_arc = mask & (s_local > L_straight)

        ss = s_local[mask_straight]
        X[mask_straight] = x0 + ss * np.cos(angle_offset)
        Y[mask_straight] = y0 + ss * np.sin(angle_offset)
        psi[mask_straight] = angle_offset

        sa = s_local[mask_arc] - L_straight
        phi = sa / R

        Xc = x0 + L_straight * np.cos(angle_offset)
        Yc = y0 + L_straight * np.sin(angle_offset)

        if not clockwise:
            X[mask_arc] = (
                Xc
                + R * (np.sin(angle_offset + phi) - np.sin(angle_offset))
            )
            Y[mask_arc] = (
                Yc
                - R * (np.cos(angle_offset + phi) - np.cos(angle_offset))
            )
            psi[mask_arc] = angle_offset + phi
        else:
            X[mask_arc] = (
                Xc
                + R * (np.sin(angle_offset - phi) - np.sin(angle_offset))
            )
            Y[mask_arc] = (
                Yc
                + R * (np.cos(angle_offset - phi) - np.cos(angle_offset))
            )
            psi[mask_arc] = angle_offset - phi

        x0 = x0 + L_segment * np.cos(angle_offset)
        y0 = y0 + L_segment * np.sin(angle_offset)

    psi = np.unwrap(psi)
    return psi, X, Y