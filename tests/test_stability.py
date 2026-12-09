# tests/test_stability.py
"""Tests for the DARE terminal cost, Lyapunov certificate and closed-loop behaviour."""

import copy

import numpy as np
import pytest

from src.analysis.stability import ROA_MONOTONE, linear_stability, regulation_run
from src.controllers import mpc_controller as mpc_mod
from src.controllers.mpc_controller import MPCController
from src.factories.controller_factories import build_mpc
from src.factories.vehicle_factories import build_vehicle
from src.models.nonlinear_plant import NonlinearPlant
from src.simulation.simulator import Simulator
from src.utils.config_loader import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("src/config/mini_cooper_s.yaml")


@pytest.fixture(scope="module")
def veh(cfg):
    return build_vehicle(cfg)


def _mpc(veh, terminal_cost="dare", hz=20, cache=0.1):
    Q = np.diag([2000.0, 20.0, 5000.0, 50.0])
    return MPCController(veh=veh, Ts=0.02, hz=hz, Q=Q, S=Q.copy(), R=np.array([[1000.0]]),
                         ddelta_min=-0.05, ddelta_max=0.05, delta_min=-0.5236, delta_max=0.5236,
                         terminal_cost=terminal_cost, vx_cache_resolution=cache)


class TestTerminalCost:

    @pytest.mark.parametrize("vx", [6.0, 12.0, 30.0])
    def test_dare_terminal_cost_reproduces_lqr_gain(self, veh, vx):
        """With the DARE terminal cost the unconstrained MPC equals the LQR for any horizon."""
        res = linear_stability(_mpc(veh, "dare", hz=10), vx)
        assert res.gain_diff_to_lqr < 1e-6

    def test_output_terminal_cost_differs_from_lqr(self, veh):
        res = linear_stability(_mpc(veh, "output", hz=10), 12.0)
        assert res.gain_diff_to_lqr > 1e-3

    def test_invalid_terminal_cost_raises(self, veh):
        with pytest.raises(ValueError):
            _mpc(veh, terminal_cost="bogus")


class TestLinearCertificate:

    @pytest.mark.parametrize("vx", [6.0, 10.0, 20.0, 40.0])
    def test_closed_loop_stable_with_lyapunov_matrix(self, veh, vx):
        res = linear_stability(_mpc(veh), vx)
        assert res.spectral_radius < 1.0
        assert res.P_min_eig > 0.0
        assert res.lyapunov_residual < 1e-8

    def test_robust_to_cornering_stiffness_mismatch(self, veh):
        res = linear_stability(_mpc(veh), 20.0)
        assert res.rho_stiffness_low < 1.0
        assert res.rho_stiffness_high < 1.0


class TestControllerRobustness:

    def test_speed_cache_reuses_matrices(self, veh):
        mpc = _mpc(veh, cache=0.1)
        assert mpc.qp_matrices(12.01) is mpc.qp_matrices(11.99)
        assert mpc.model_speed(2.0) == pytest.approx(mpc_mod.MODEL_MIN_VX)

    def test_qp_failure_falls_back_instead_of_crashing(self, veh, monkeypatch):
        mpc = _mpc(veh)
        mpc.compute_control(np.zeros(4), np.zeros(1), np.zeros(4 * mpc.hz), vx=10.0)
        monkeypatch.setattr(mpc_mod, "solve_qp", lambda *a, **k: None)
        du0, dbg = mpc.compute_control(np.array([1.0, 0, 0, 0]), np.zeros(1),
                                       np.zeros(4 * mpc.hz), vx=10.0)
        assert not dbg["qp_ok"]
        assert mpc.qp_fail_count == 1
        assert np.all(np.isfinite(du0))

    def test_value_function_logged(self, veh):
        mpc = _mpc(veh)
        mpc.compute_control(np.array([1.0, 0, 0.1, 0]), np.zeros(1), np.zeros(4 * mpc.hz), vx=10.0)
        assert np.isfinite(mpc.last_cost) and mpc.last_cost > 0.0


class TestNonlinearRegulation:

    @pytest.mark.parametrize("e_y0, e_psi0", [(0.5, 0.0), (1.0, 0.1), (3.0, -0.4)])
    def test_converges_with_decreasing_value_function(self, cfg, veh, e_y0, e_psi0):
        """J* must decrease strictly on the nonlinear plant (incl. tyre saturation)."""
        res = regulation_run(cfg, veh, vx=12.0, e_y0=e_y0, e_psi0=e_psi0, T=5.0)
        assert res.converged
        assert res.status == ROA_MONOTONE
        assert res.J[-1] < 1e-4 * res.J[0]

    def test_loose_solver_tolerance_breaks_monotonicity(self, cfg, veh):
        """Documents why the solver tolerance is tightened (OSQP default eps = 1e-3)."""
        c = copy.deepcopy(cfg)
        c["mpc"]["solver_options"] = {"eps_abs": 1e-3, "eps_rel": 1e-3, "verbose": False}
        res = regulation_run(c, veh, vx=12.0, e_y0=0.5, e_psi0=0.0, T=5.0)
        assert res.J_decrease_fraction < 0.99


class TestReferenceIndexing:

    def test_path_reference_tracks_junction_when_planner_slows_down(self, cfg, veh):
        """
        Regression test for the time-indexed reference: with a speed profile
        slower than the trajectory's nominal speed, path mode must still track
        the corner closely, while time mode reports a large artificial error.
        """
        from src.controllers.speed_planner.speed_planner_mark2 import generate_speed_profile_mark_2
        from src.trajectories.trajectory_selector import select_trajectory

        c = copy.deepcopy(cfg)
        c["trajectory"].update(type="junction_90", preset="default")
        c["sim"]["T_end"] = 8.0
        t, psi, X, Y = select_trajectory(c, c["sim"]["T_end"], 0.02, 12.0)
        v = np.maximum(generate_speed_profile_mark_2(psi, X, Y, v_nominal=12.0, a_lat_max=4.0,
                                                     preview_distance=70.0, smoothing_alpha=0.1), 1.0)
        m = c["mpc"]
        out = {}
        for mode in ("path", "time"):
            sim = Simulator(build_mpc(c, veh), kp_long=2.0, Ts=0.02, plant=NonlinearPlant(veh, 0.02),
                            ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
                            delta_min=m["delta_min"], delta_max=m["delta_max"],
                            a_min=m["a_min"], a_max=m["a_max"], reference_mode=mode)
            x0 = np.array([v[0], 0, psi[0], 0, X[0], Y[0]])
            _, _, _, meta = sim.run(t, v, psi, X, Y, x0=x0, store_predictions=False)
            out[mode] = meta["analysis"]
        assert out["path"]["RMSE_path_dist"] < 0.2
        assert out["time"]["RMSE_e_y"] > 5 * out["path"]["RMSE_e_y"]

    def test_invalid_reference_mode_raises(self, cfg, veh):
        with pytest.raises(ValueError):
            Simulator(build_mpc(cfg, veh), kp_long=2.0, Ts=0.02, reference_mode="space")
