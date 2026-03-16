# tests/test_mpc_controller.py
"""
Tests for the MPCController class.
Validates QP formulation, constraint enforcement,
Hessian properties, and control output behaviour.
"""

import numpy as np
import pytest
from src.controllers.mpc_controller import MPCController


class TestMPCControllerInit:

    def test_solver_selected(self):
        """A valid QP solver must be auto-selected on init."""
        mpc = _make_mpc()
        assert mpc.solver is not None
        assert isinstance(mpc.solver, str)

    def test_Q_shape(self):
        """Q matrix must be 4x4."""
        mpc = _make_mpc()
        assert mpc.Q.shape == (4, 4)

    def test_R_shape(self):
        """R matrix must be 1x1 (single steering input)."""
        mpc = _make_mpc()
        assert mpc.R.shape == (1, 1)

    def test_horizon_stored(self):
        """Horizon length must be stored correctly."""
        mpc = _make_mpc(hz=20)
        assert mpc.hz == 20


class TestMPCHessian:

    def test_hessian_is_symmetric(self):
        """Hdb must be symmetric after PSD projection."""
        mpc = _make_mpc()
        Ad, Bd = _make_Ad_Bd()
        Cd, Dd = np.eye(4), np.zeros((4, 1))
        x_aug = np.zeros((5, 1))
        du_warm = np.zeros((mpc.hz, 1))
        Hdb, *_ = mpc.mpc_simplification(Ad, Bd, Cd, Dd, mpc.hz, x_aug, du_warm)
        assert np.allclose(Hdb, Hdb.T, atol=1e-8), "Hdb must be symmetric"

    def test_hessian_is_PSD(self):
        """All eigenvalues of Hdb must be non-negative (PSD guarantee)."""
        mpc = _make_mpc()
        Ad, Bd = _make_Ad_Bd()
        Cd, Dd = np.eye(4), np.zeros((4, 1))
        x_aug = np.zeros((5, 1))
        du_warm = np.zeros((mpc.hz, 1))
        Hdb, *_ = mpc.mpc_simplification(Ad, Bd, Cd, Dd, mpc.hz, x_aug, du_warm)
        eigvals = np.linalg.eigvalsh(Hdb)
        assert np.all(eigvals >= -1e-6), \
            f"Hdb has negative eigenvalue: min={eigvals.min():.6f}"

    def test_hessian_is_finite(self):
        """Hdb must contain no NaN or Inf."""
        mpc = _make_mpc()
        Ad, Bd = _make_Ad_Bd()
        Cd, Dd = np.eye(4), np.zeros((4, 1))
        x_aug = np.zeros((5, 1))
        du_warm = np.zeros((mpc.hz, 1))
        Hdb, *_ = mpc.mpc_simplification(Ad, Bd, Cd, Dd, mpc.hz, x_aug, du_warm)
        assert np.all(np.isfinite(Hdb)), "Hdb contains NaN or Inf"


class TestMPCComputeControl:

    def test_output_shape(self):
        """compute_control must return a (1,) array."""
        mpc = _make_mpc()
        states = np.zeros(4)
        u_prev = np.zeros(1)
        r_window = np.zeros(4 * mpc.hz)
        du0, _ = mpc.compute_control(None, states, u_prev, r_window, vx=10.0)
        assert du0.shape == (1,), f"Expected shape (1,), got {du0.shape}"

    def test_output_is_finite(self):
        """Steering increment must be a finite number."""
        mpc = _make_mpc()
        states = np.zeros(4)
        u_prev = np.zeros(1)
        r_window = np.zeros(4 * mpc.hz)
        du0, _ = mpc.compute_control(None, states, u_prev, r_window, vx=10.0)
        assert np.all(np.isfinite(du0)), "Control output must be finite"

    def test_steering_rate_constraint_respected(self):
        """Returned Δδ must lie within [ddelta_min, ddelta_max]."""
        ddelta_min, ddelta_max = -0.05, 0.05
        mpc = _make_mpc(ddelta_min=ddelta_min, ddelta_max=ddelta_max)
        states = np.array([1.0, 0.2, 0.1, 0.05])  # non-zero lateral error
        u_prev = np.zeros(1)
        r_window = np.zeros(4 * mpc.hz)
        du0, _ = mpc.compute_control(None, states, u_prev, r_window, vx=10.0)
        assert du0[0] >= ddelta_min - 1e-4, \
            f"Δδ={du0[0]:.4f} violates lower bound {ddelta_min}"
        assert du0[0] <= ddelta_max + 1e-4, \
            f"Δδ={du0[0]:.4f} violates upper bound {ddelta_max}"

    def test_zero_error_produces_small_output(self):
        """With zero lateral error and zero reference, output should be near zero."""
        mpc = _make_mpc()
        states = np.zeros(4)
        u_prev = np.zeros(1)
        r_window = np.zeros(4 * mpc.hz)
        du0, _ = mpc.compute_control(None, states, u_prev, r_window, vx=10.0)
        assert abs(du0[0]) < 0.01, \
            f"Expected near-zero output for zero error, got {du0[0]:.4f}"

    def test_reset_clears_du_prev(self):
        """After reset(), du_prev must be None."""
        mpc = _make_mpc()
        states = np.zeros(4)
        u_prev = np.zeros(1)
        r_window = np.zeros(4 * mpc.hz)
        mpc.compute_control(None, states, u_prev, r_window, vx=10.0)
        assert mpc.du_prev is not None
        mpc.reset()
        assert mpc.du_prev is None

    @pytest.mark.parametrize("vx", [3.0, 5.0, 10.0])
    def test_control_finite_across_speeds(self, vx):
        """Control output must be finite across typical operating speeds."""
        mpc = _make_mpc()
        states = np.array([0.5, 0.1, 0.05, 0.02])
        u_prev = np.zeros(1)
        r_window = np.zeros(4 * mpc.hz)
        du0, _ = mpc.compute_control(None, states, u_prev, r_window, vx=vx)
        assert np.all(np.isfinite(du0)), f"Output not finite at vx={vx}"

    def test_wrong_state_size_raises(self):
        """Passing wrong state vector size must raise ValueError."""
        mpc = _make_mpc()
        with pytest.raises(ValueError, match="states must have length 4"):
            mpc.compute_control(None, np.zeros(3), np.zeros(1),
                                np.zeros(4 * mpc.hz), vx=10.0)

    def test_wrong_r_window_size_raises(self):
        """Passing wrong reference window size must raise ValueError."""
        mpc = _make_mpc()
        with pytest.raises(ValueError, match="r_window must have length"):
            mpc.compute_control(None, np.zeros(4), np.zeros(1),
                                np.zeros(10), vx=10.0)


# ── Helpers ───────────────────────────────────────────────────────────────────

class _Veh:
    def __init__(self):
        self.m = 1367.0; self.Iz = 3000.0
        self.lf = 1.1;   self.lr = 1.4
        self.Caf = 19000.0; self.Car = 33000.0

def _make_mpc(hz=20, ddelta_min=-0.05, ddelta_max=0.05):
    veh = _Veh()
    Q = np.diag([2000.0, 20.0, 5000.0, 50.0])
    S = Q.copy()
    R = np.array([[1000.0]])
    return MPCController(
        veh=veh, Ts=0.02, hz=hz, Q=Q, S=S, R=R,
        ddelta_min=ddelta_min, ddelta_max=ddelta_max,
        da_min=-0.1, da_max=0.1,
        delta_min=-0.5236, delta_max=0.5236,
    )

def _make_Ad_Bd(vx=10.0):
    from src.controllers.mpc_controller import lateral_error_model_discrete
    return lateral_error_model_discrete(vx=vx, veh=_Veh(), Ts=0.02)