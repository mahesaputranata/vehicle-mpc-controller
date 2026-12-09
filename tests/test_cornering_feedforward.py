# tests/test_cornering_feedforward.py
"""Steady-state cornering feed-forward and the offset-free disturbance observer."""

import copy

import numpy as np
import pytest

from src.analysis.robustness import perturbed_vehicle
from src.controllers.mpc_controller import (
    MPCController,
    lateral_error_model_discrete,
    steady_state_cornering_gains,
    steady_state_disturbance_map,
)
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


def _cfg(cfg, ff, L):
    c = copy.deepcopy(cfg)
    c["mpc"]["cornering_feedforward"] = ff
    c["mpc"]["disturbance_observer_gain"] = L
    return c


def _circle_offset(cfg, veh, plant_veh, R=55.0, v=15.0, T=16.0):
    m, Ts = cfg["mpc"], cfg["mpc"]["Ts"]
    th = np.linspace(0, 1.5 * np.pi, 3000)
    X, Y = R * np.sin(th), R * (1 - np.cos(th))
    t = np.arange(0, T, Ts)
    sim = Simulator(build_mpc(cfg, veh), kp_long=2.0, Ts=Ts, plant=NonlinearPlant(plant_veh, Ts),
                    ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
                    delta_min=m["delta_min"], delta_max=m["delta_max"],
                    a_min=m["a_min"], a_max=m["a_max"])
    _, _, _, meta = sim.run(t, np.full(len(th), v), th, X, Y,
                            x0=np.array([v, 0, 0, 0, 0, 0]), store_predictions=False)
    pd = meta["metrics"]["path_dist"]
    return float(np.mean(pd[int(10 / Ts):len(t) - 1]))


class TestSteadyState:

    @pytest.mark.parametrize("vx", [8.0, 15.0, 25.0])
    def test_reference_is_an_equilibrium_of_the_model(self, veh, vx):
        """x_ss = [0, vy_ss, e_psi_ss, r] with delta_ss is a fixed point of the
        prediction model including the curvature term."""
        Ts, r = 0.02, 0.25
        g_vy, g_epsi, g_delta = steady_state_cornering_gains(vx, veh, Ts)
        x = np.array([0.0, g_vy * r, g_epsi * r, r])
        Ad, Bd = lateral_error_model_discrete(vx, veh, Ts)
        x_next = Ad @ x + Bd[:, 0] * g_delta * r
        x_next[2] -= Ts * r
        assert np.allclose(x_next, x, atol=1e-12)

    def test_understeer_needs_more_than_kinematic_steering(self, veh):
        """This Mini understeers: delta_ss > L/R = L * r / vx."""
        vx, r = 15.0, 15.0 / 55.0
        _, _, g_delta = steady_state_cornering_gains(vx, veh, 0.02)
        assert g_delta * r > (veh.lf + veh.lr) * r / vx

    def test_disturbance_map_restores_equilibrium(self, veh):
        vx, Ts, r = 15.0, 0.02, 0.2
        d = np.array([0.003, -0.002])
        g_vy, _, g_delta = steady_state_cornering_gains(vx, veh, Ts)
        dvy, ddelta = steady_state_disturbance_map(vx, veh, Ts) @ d
        x = np.array([0.0, g_vy * r + dvy, -(g_vy * r + dvy) / vx, r])
        Ad, Bd = lateral_error_model_discrete(vx, veh, Ts)
        x_next = Ad @ x + Bd[:, 0] * (g_delta * r + ddelta)
        x_next[2] -= Ts * r
        x_next[[1, 3]] += d
        assert np.allclose(x_next, x, atol=1e-12)


class TestController:

    def test_identical_to_original_on_a_straight_road(self, cfg, veh):
        """With zero curvature both formulations solve the same QP."""
        x = np.array([0.4, 0.1, -0.05, 0.02])
        outs = []
        for ff in (False, True):
            mpc = build_mpc(_cfg(cfg, ff, 0.0), veh)
            du, _ = mpc.compute_control(x, np.array([0.01]), np.zeros(4 * mpc.hz), vx=12.0)
            outs.append(du[0])
        assert outs[0] == pytest.approx(outs[1], abs=1e-6)

    def test_observer_requires_feedforward(self, veh):
        with pytest.raises(ValueError):
            MPCController(veh, 0.02, 10, np.eye(4), np.eye(4), np.eye(1),
                          cornering_feedforward=False, disturbance_observer_gain=0.1)

    def test_observer_gain_range(self, veh):
        with pytest.raises(ValueError):
            MPCController(veh, 0.02, 10, np.eye(4), np.eye(4), np.eye(1),
                          cornering_feedforward=True, disturbance_observer_gain=1.5)

    def test_reset_clears_disturbance_estimate(self, cfg, veh):
        mpc = build_mpc(_cfg(cfg, True, 0.5), veh)
        for k in range(3):
            mpc.compute_control(np.array([0.0, 0.5 * k, 0.0, 0.0]), np.zeros(1),
                                np.zeros(4 * mpc.hz), vx=12.0)
        assert np.any(mpc.d_hat != 0)
        mpc.reset()
        assert np.all(mpc.d_hat == 0)


class TestClosedLoopOffset:

    def test_original_design_has_steady_offset(self, cfg, veh):
        assert abs(_circle_offset(_cfg(cfg, False, 0.0), veh, veh)) > 0.10

    def test_feedforward_removes_offset_on_nominal_plant(self, cfg, veh):
        assert abs(_circle_offset(_cfg(cfg, True, 0.0), veh, veh)) < 0.005

    def test_observer_removes_offset_on_mismatched_plant(self, cfg, veh):
        plant = perturbed_vehicle(veh, {"mass_scale": 1.0, "caf_scale": 1.6, "car_scale": 1.2})
        ff_only = _circle_offset(_cfg(cfg, True, 0.0), veh, plant)
        offset_free = _circle_offset(_cfg(cfg, True, 0.05), veh, plant)
        assert abs(ff_only) > 0.02
        assert abs(offset_free) < 0.005
