# sim/simulator_2.py
import numpy as np

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class Simulator:
    def __init__(self, model, mpc, Ts, plant=None,
                 dynamics_mode="four_wheel_visual", render_mode="four_wheel_visual",
                 ddelta_min=None, ddelta_max=None, da_min=None, da_max=None,
                 delta_min=None, delta_max=None, a_min=None, a_max=None,
                 future_only_refs=False):
        self.model = model
        self.mpc = mpc
        self.plant = plant  
        self.Ts = float(Ts)
        self.dynamics_mode = dynamics_mode
        self.render_mode = render_mode

        self.ddelta_min = ddelta_min
        self.ddelta_max = ddelta_max
        self.da_min = da_min
        self.da_max = da_max

        self.delta_min = delta_min
        self.delta_max = delta_max
        self.a_min = a_min
        self.a_max = a_max

        self.future_only_refs = future_only_refs

    def run(self, t, x_dot_ref, psi_ref, X_ref, Y_ref, x0, u0=(0.0, 0.0), store_predictions=True):
        N  = len(t)
        nx = 6  
        hz = int(self.mpc.hz)

        X = np.zeros((N, nx), dtype=float)
        U = np.zeros((N, 2), dtype=float)  

        X[0, :] = np.asarray(x0, dtype=float).reshape(-1)
        U[0, :] = np.asarray(u0, dtype=float).reshape(2)

        metrics = {
            "e_y": np.zeros(N),
            "e_psi": np.zeros(N),
            "vy": np.zeros(N),
            "yaw_rate": np.zeros(N),
            "delta": np.zeros(N),
            "acc": np.zeros(N),
        }

        Ypred_list = [] if store_predictions else None

        x = X[0, :].copy()
        u_prev = U[0, :].copy()

        print("[DBG] inside psi_ref: ", psi_ref)
        psi_ref_dot = np.gradient(psi_ref, self.Ts)
        print("[DBG] psi_ref_dot min: ", np.min(psi_ref_dot))
        print("[DBG] psi_ref_dot max: ", np.max(psi_ref_dot))

        for k in range(N - 1):
            vx, vy, psi, r, Xw, Yw = x

            Xr   = X_ref[k]
            Yr   = Y_ref[k]
            psir = psi_ref[k]

            dx = Xw - Xr
            dy = Yw - Yr

            e_y = -np.sin(psir) * dx + np.cos(psir) * dy
            e_psi = np.arctan2(np.sin(psi - psir), np.cos(psi - psir))

            x_lat = np.array([e_y, vy, e_psi, r], dtype=float)

            r_seq = np.zeros((hz, 4))
            for i in range(hz):
                idx = min(k+i, len(psi_ref_dot)-1)

                r_seq[i,0] = 0.0
                r_seq[i,1] = 0.0
                r_seq[i,2] = 0.0
                r_seq[i,3] = psi_ref_dot[idx]

            if X_ref[k] > 1.2 * X_ref[0] and k % 200 == 0:
                print("\n--- DEBUG AFTER TURN ---")
                print("delta_prev:", u_prev[0])
                print("state x:", x)
                print("ref first horizon:", r_seq[0, :])
                print("error (lateral):", x_lat - r_seq[0, :])

            metrics["e_y"][k] = e_y
            metrics["e_psi"][k] = e_psi
            metrics["vy"][k] = vy
            metrics["yaw_rate"][k] = r

            r_window = r_seq.reshape(-1)

            if k == 0:
                print("Cd shape:", self.model.C.shape)
                print("Q shape:", self.mpc.Q.shape)
                print("ny in mpc:", self.mpc.ny)
                print("r_window len:", len(r_window), "expected:", self.mpc.ny * self.mpc.hz)

            delta_prev = np.array([u_prev[0]], dtype=float)
            du0, debug = self.mpc.compute_control(self.model, x_lat, delta_prev, r_window, vx=vx)

            d_delta = float(du0[0])
            if self.ddelta_min is not None and self.ddelta_max is not None:
                d_delta = clamp(d_delta, self.ddelta_min, self.ddelta_max)

            delta_cmd = u_prev[0] + d_delta
            delta_cmd = clamp(delta_cmd, self.delta_min, self.delta_max)

            vx_ref = x_dot_ref[k]
            vx_current = x[0]

            a_cmd = (vx_ref - vx_current) / self.Ts
            a_cmd = clamp(a_cmd, self.a_min, self.a_max)

            u_cmd = np.array([delta_cmd, a_cmd])

            if self.delta_min is not None and self.delta_max is not None:
                u_cmd[0] = clamp(u_cmd[0], self.delta_min, self.delta_max)
            if self.a_min is not None and self.a_max is not None:
                u_cmd[1] = clamp(u_cmd[1], self.a_min, self.a_max)

            metrics["delta"][k] = u_cmd[0]
            metrics["acc"][k] = u_cmd[1]

            if self.plant is not None:
                x, acc = self.plant.step(x, delta=u_cmd[0], a=u_cmd[1])
            else:
                x = self.model.step_open_loop(x, u_cmd)

            X[k + 1, :] = x
            U[k + 1, :] = u_cmd
            u_prev = u_cmd

            if store_predictions:
                Ypred_list.append(None)

        vx, vy, psi, r, Xw, Yw = x
        Xr = X_ref[-1]
        Yr = Y_ref[-1]
        psir = psi_ref[-1]

        dx = Xw - Xr
        dy = Yw - Yr
        metrics["e_y"][-1] = -np.sin(psir) * dx + np.cos(psir) * dy
        metrics["e_psi"][-1] = np.arctan2(np.sin(psi - psir), np.cos(psi - psir))
        metrics["vy"][-1] = vy
        metrics["yaw_rate"][-1] = r
        metrics["delta"][-1] = u_prev[0]
        metrics["acc"][-1] = u_prev[1]

        analysis = {}
        analysis["RMSE_e_y"] = np.sqrt(np.mean(metrics["e_y"]**2))
        analysis["RMSE_e_psi"] = np.sqrt(np.mean(metrics["e_psi"]**2))
        analysis["max_e_y"] = np.max(np.abs(metrics["e_y"]))
        analysis["max_e_psi"] = np.max(np.abs(metrics["e_psi"]))
        analysis["max_delta"] = np.max(np.abs(metrics["delta"]))
        analysis["max_yaw_rate"] = np.max(np.abs(metrics["yaw_rate"]))
        analysis["mean_delta"] = np.mean(np.abs(metrics["delta"]))
        analysis["mean_acc"] = np.mean(np.abs(metrics["acc"]))

        delta_rate = np.diff(metrics["delta"]) / self.Ts
        analysis["max_delta_rate"] = np.max(np.abs(delta_rate))
        analysis["mean_delta_rate"] = np.mean(np.abs(delta_rate))

        analysis["delta_saturation_ratio"] = np.mean(
            np.abs(metrics["delta"]) >= 0.99 * self.delta_max
        )

        meta = {
            "render_mode": self.render_mode,
            "dynamics_mode": self.dynamics_mode,
            "Ts": self.Ts,
            "lf": getattr(self.model.veh, "lf", 2.0),
            "lr": getattr(self.model.veh, "lr", 3.0),
            "track_f": getattr(self.model.veh, "track_f", 1.55),
            "track_r": getattr(self.model.veh, "track_r", 1.53),
            "wheel_len": 0.6,
            "analysis": analysis,
            "metrics": metrics,
        }

        return X, U, Ypred_list, meta



