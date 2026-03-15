import numpy as np
from scipy.linalg import expm

class LinearBicycleModel:

    def __init__(self, veh, Ts=0.02):
        self.veh = veh
        self.Ts = float(Ts)
        self.C = np.eye(6, dtype=float)         
        self.D = np.zeros((6, 2), dtype=float)  


    def set_Ts(self, Ts):
        self.Ts = float(Ts)

    def linearize_continuous(self, states, delta, a):
        g = self.veh.g
        m = self.veh.m
        Iz = self.veh.Iz
        Cf = self.veh.Caf
        Cr = self.veh.Car
        lf = self.veh.lf
        lr = self.veh.lr
        mju = self.veh.mju

        x_dot, y_dot, psi, psi_dot = map(float, states[:4])
        x_dot_safe = max(x_dot, 1.0)  

        delta = float(delta)

        x_dot_safe = max(float(x_dot), 1.0)

        A11 = -mju * g / x_dot_safe
        A12 = Cf*np.sin(delta)/(m*x_dot_safe) + psi_dot        
        A14 = Cf*lf*np.sin(delta)/(m*x_dot_safe) + y_dot         

        A22 = -(Cr + Cf*np.cos(delta))/(m*x_dot_safe)
        A21 = -psi_dot                                           
        A24 = -(Cf*lf*np.cos(delta) - Cr*lr)/(m*x_dot_safe) - x_dot_safe 


        A34 = 1.0

        A42 = -(Cf * lf * np.cos(delta) - lr * Cr) / (Iz * x_dot_safe)
        A44 = -(Cf * lf**2 * np.cos(delta) + lr**2 * Cr) / (Iz * x_dot_safe)

        A51 = np.cos(psi)
        A52 = -np.sin(psi) 
        A61 = np.sin(psi)
        A62 = np.cos(psi)

        A = np.array([
            [A11, A12, 0,   A14, 0, 0],
            [0,   A22, 0,   A24, 0, 0],
            [0,   0,   0,   A34, 0, 0],
            [0,   A42, 0,   A44, 0, 0],
            [A51, A52, 0,   0,   0, 0],
            [A61, A62, 0,   0,   0, 0],
        ], dtype=float)

        B11 = -(Cf / m) * np.sin(delta)
        B12 = 1.0
        B21 = (Cf / m) * np.cos(delta)
        B41 = (Cf * lf / Iz) * np.cos(delta)

        B = np.array([
            [B11, B12],
            [B21, 0.0],
            [0.0, 0.0],
            [B41, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ], dtype=float)

        return A, B, self.C, self.D

    def linearize_discrete(self, states, delta, a):
        A, B, C, D = self.linearize_continuous(states, delta, a)

        nx = A.shape[0]
        nu = B.shape[1]

        M = np.zeros((nx + nu, nx + nu))
        M[:nx, :nx] = A
        M[:nx, nx:] = B

        Md = expm(M * self.Ts)

        Ad = Md[:nx, :nx]
        Bd = Md[:nx, nx:]

        return Ad, Bd, C, D

    def step_open_loop(self, x, u):

        delta, a = float(u[0]), float(u[1])
        Ad, Bd, _, _ = self.linearize_discrete(x, delta, a)
        x = np.asarray(x, dtype=float).reshape(-1)
        u = np.asarray([delta, a], dtype=float).reshape(2)
        return Ad @ x + Bd @ u
