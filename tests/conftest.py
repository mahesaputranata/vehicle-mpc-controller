# tests/conftest.py
"""
Shared fixtures for the vehicle-mpc-controller test suite.
"""

import numpy as np
import pytest


class VehicleParams:
    """Minimal vehicle parameter object matching Mini Cooper S (F56)."""
    m    = 1367.0
    Iz   = 3000.0
    lf   = 1.1
    lr   = 1.4
    Caf  = 19000.0
    Car  = 33000.0
    track_f = 1.55
    track_r = 1.53
    mju  = 0.02


@pytest.fixture
def mini_cooper():
    """Returns a Mini Cooper S vehicle parameter object."""
    return VehicleParams()


@pytest.fixture
def default_mpc(mini_cooper):
    """Returns a ready-to-use MPCController with default parameters."""
    from src.controllers.mpc_controller import MPCController
    Q = np.diag([2000.0, 20.0, 5000.0, 50.0])
    S = Q.copy()
    R = np.array([[1000.0]])
    return MPCController(
        veh=mini_cooper, Ts=0.02, hz=20,
        Q=Q, S=S, R=R,
        ddelta_min=-0.05, ddelta_max=0.05,
        da_min=-0.1,      da_max=0.1,
        delta_min=-0.5236, delta_max=0.5236,
    )


@pytest.fixture
def straight_trajectory():
    """Returns a simple straight-line reference trajectory."""
    N = 100
    return {
        "t":       np.linspace(0, 2.0, N),
        "X_ref":   np.linspace(0, 20.0, N),
        "Y_ref":   np.zeros(N),
        "psi_ref": np.zeros(N),
        "vx_ref":  np.full(N, 5.0),
    }


@pytest.fixture
def sine_trajectory():
    """Returns a sinusoidal lane-change reference trajectory."""
    N = 200
    X_ref = np.linspace(0, 40.0, N)
    Y_ref = 1.5 * np.sin(2 * np.pi * X_ref / 20.0)
    psi_ref = np.arctan(1.5 * 2 * np.pi / 20.0 * np.cos(2 * np.pi * X_ref / 20.0))
    return {
        "t":       np.linspace(0, 8.0, N),
        "X_ref":   X_ref,
        "Y_ref":   Y_ref,
        "psi_ref": psi_ref,
        "vx_ref":  np.full(N, 5.0),
    }