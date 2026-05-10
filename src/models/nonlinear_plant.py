# core/plant_2.py
from __future__ import annotations

import numpy as np
import logging
import numpy as np


LOGGER = logging.getLogger(__name__)

class NonlinearPlant:
    def __init__(self, veh, Ts: float):
        self.veh = veh
        self.Ts = float(Ts)

        self.reset_debug_stats()

    def reset_debug_stats(self) -> None:
        self.debug_stats = {
            "slip_clip_count_front": 0,
            "slip_clip_count_rear": 0,
            "acc_clip_count_x": 0,
            "acc_clip_count_y": 0,
            "acc_clip_count_yaw": 0,
        }

    def get_debug_stats(self) -> dict[str, int]:
        return dict(self.debug_stats)

    def step(self, states, delta, a, sub_loop=30):
        g = self.veh.g
        m = self.veh.m
        Iz = self.veh.Iz
        Cf = self.veh.Caf
        Cr = self.veh.Car
        lf = self.veh.lf
        lr = self.veh.lr
        mju = self.veh.mju
        Ts = self.Ts

        x_dot, y_dot, psi, psi_dot, X, Y = [float(s) for s in states]

        x_dot = float(np.clip(x_dot, 1.0, 40.0))

        for _ in range(sub_loop):
            alpha_f_raw = delta - y_dot / x_dot - lf * psi_dot / x_dot
            alpha_r_raw = -y_dot / x_dot + lr * psi_dot / x_dot

            alpha_f = float(np.clip(alpha_f_raw, -0.35, 0.35)) 
            alpha_r = float(np.clip(alpha_r_raw, -0.35, 0.35))

            if alpha_f != alpha_f_raw:
                self.debug_stats["slip_clip_count_front"] += 1

            if alpha_r != alpha_r_raw:
                self.debug_stats["slip_clip_count_rear"] += 1

            Fyf = Cf * alpha_f
            Fyr = Cr * alpha_r

            x_dot_dot_raw = a + (-Fyf*np.sin(delta) - mju*m*g)/m + psi_dot*y_dot
            y_dot_dot_raw = (Fyf*np.cos(delta) + Fyr)/m - psi_dot*x_dot
            psi_dot_dot_raw = (Fyf*lf*np.cos(delta) - Fyr*lr)/Iz
            
            x_dot_dot   = float(np.clip(x_dot_dot_raw,   -10.0,  10.0))
            y_dot_dot   = float(np.clip(y_dot_dot_raw,   -15.0,  15.0))
            psi_dot_dot = float(np.clip(psi_dot_dot_raw, -10.0,  10.0))

            if x_dot_dot != x_dot_dot_raw:
                self.debug_stats["acc_clip_count_x"] += 1

            if y_dot_dot != y_dot_dot_raw:
                self.debug_stats["acc_clip_count_y"] += 1

            if psi_dot_dot != psi_dot_dot_raw:
                self.debug_stats["acc_clip_count_yaw"] += 1
                

            X_dot = x_dot*np.cos(psi) - y_dot*np.sin(psi)
            Y_dot = x_dot*np.sin(psi) + y_dot*np.cos(psi)

            x_dot += x_dot_dot * Ts/sub_loop
            y_dot += y_dot_dot * Ts/sub_loop
            psi   += psi_dot * Ts/sub_loop
            psi_dot += psi_dot_dot * Ts/sub_loop
            X += X_dot * Ts/sub_loop
            Y += Y_dot * Ts/sub_loop

        new_states = np.array([x_dot, y_dot, psi, psi_dot, X, Y], dtype=float)
        acc = np.array([x_dot_dot, y_dot_dot, psi_dot_dot], dtype=float)
        return new_states, acc
