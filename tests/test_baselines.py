# tests/test_baselines.py
"""Non-MPC baseline controllers and the CARLA scenario geometry (no simulator needed)."""

import copy

import numpy as np
import pytest

from src.carla_bridge.scenarios import (
    apply_lateral_offset,
    arc_length,
    check_route,
    lane_change_offset,
    load_scenarios,
)
from src.controllers.baselines import CarlaPIDController, StanleyController, build_controller
from src.controllers.mpc_controller import steady_state_cornering_gains
from src.factories.vehicle_factories import build_vehicle
from src.models.nonlinear_plant import NonlinearPlant
from src.simulation.path_reference import PathReference
from src.simulation.simulator import Simulator
from src.utils.config_loader import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("src/config/mini_cooper_s.yaml")


@pytest.fixture(scope="module")
def veh(cfg):
    return build_vehicle(cfg)


def _window(r, hz):
    w = np.zeros((hz, 4))
    w[:, 3] = r
    return w.ravel()


class TestStanley:

    def test_zero_error_straight_gives_zero_steering(self, veh):
        c = StanleyController(veh, 0.02)
        du, _ = c.compute_control(np.zeros(4), np.zeros(1), _window(0.0, c.hz), vx=12.0)
        assert du[0] == pytest.approx(0.0, abs=1e-12)

    def test_left_offset_steers_right(self, veh):
        c = StanleyController(veh, 0.02)
        delta, _ = c.steering(np.array([0.5, 0, 0, 0]), _window(0.0, c.hz), vx=12.0)
        assert delta < 0

    def test_steady_curve_gives_model_feedforward(self, veh):
        """On the model's steady state (e_y = 0, e_psi = e_psi_ss, r = r_ref) the
        steering is exactly the MPC's steady-state steering."""
        vx, r = 15.0, 0.2
        c = StanleyController(veh, 0.02)
        g_vy, g_epsi, g_delta = steady_state_cornering_gains(vx, veh, 0.02)
        delta, _ = c.steering(np.array([0.0, g_vy * r, g_epsi * r, r]), _window(r, c.hz), vx=vx)
        assert delta == pytest.approx(g_delta * r, rel=1e-12)

    def test_integrator_frozen_when_saturated(self, veh):
        c = StanleyController(veh, 0.02, k_i=0.5)
        for _ in range(50):
            c.compute_control(np.array([5.0, 0, 0, 0]), np.zeros(1), _window(0.0, c.hz), vx=12.0)
        assert c.i_ey == 0.0
        c.reset()
        c.compute_control(np.array([0.01, 0, 0, 0]), np.zeros(1), _window(0.0, c.hz), vx=12.0)
        assert c.i_ey > 0.0


def _straight(n=400, ds=0.5):
    X = np.arange(n) * ds
    return PathReference(X, np.zeros(n), np.zeros(n))


class TestCarlaPID:

    def _step(self, c, state, path):
        proj = path.project(state[4], state[5])
        c.set_context(state, path, proj)
        return c.steering()

    def test_target_to_the_left_steers_left(self, veh):
        c = CarlaPIDController(veh, 0.02)
        delta, dbg = self._step(c, np.array([10.0, 0, 0, 0, 10.0, -1.0]), _straight())
        assert dbg["angle_to_target"] > 0 and delta > 0

    def test_first_step_is_proportional_and_rate_limited(self, veh):
        """CARLA's lateral PID: first call has no D/I term; the steer change is
        limited to 0.1 per step by VehiclePIDController."""
        c = CarlaPIDController(veh, 0.02)
        state = np.array([10.0, 0, 0, 0, 10.0, -0.3])
        _, dbg = self._step(c, state, _straight())
        expected = np.clip(c.K_P * dbg["angle_to_target"], -0.1, 0.1)
        assert dbg["steer"] == pytest.approx(expected)

    def test_lookahead_matches_local_planner(self, veh):
        c = CarlaPIDController(veh, 0.02)
        path = _straight()
        state = np.array([10.0, 0, 0, 0, 20.0, 0.0])
        Xt, _ = c.target_point(state, path, path.project(20.0, 0.0))
        assert Xt == pytest.approx(20.0 + 3.0 + 0.5 * 10.0 + 1.0)

    def test_target_continues_straight_past_the_end(self, veh):
        c = CarlaPIDController(veh, 0.02)
        path = _straight(n=21)          # 10 m long
        state = np.array([10.0, 0, 0, 0, 9.5, 0.0])
        Xt, Yt = c.target_point(state, path, path.project(9.5, 0.0))
        assert Xt > path.length and Yt == pytest.approx(0.0)

    def test_needs_context(self, veh):
        with pytest.raises(RuntimeError):
            CarlaPIDController(veh, 0.02).steering()


@pytest.mark.parametrize("kind,limit", [("stanley", 0.05), ("carla_pid", 1.0)])
def test_closed_loop_circle(cfg, veh, kind, limit):
    """Both baselines drive a 55 m circle at 12 m/s on the own model."""
    R, v, Ts = 55.0, 12.0, cfg["mpc"]["Ts"]
    th = np.linspace(0, 1.2 * np.pi, 2000)
    X, Y = R * np.sin(th), R * (1 - np.cos(th))
    t = np.arange(0, 14.0, Ts)
    m = cfg["mpc"]
    sim = Simulator(build_controller(kind, copy.deepcopy(cfg), veh), kp_long=2.0, Ts=Ts,
                    plant=NonlinearPlant(veh, Ts), ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
                    delta_min=m["delta_min"], delta_max=m["delta_max"], a_min=m["a_min"], a_max=m["a_max"])
    _, _, _, meta = sim.run(t, np.full(len(th), v), th, X, Y, x0=np.array([v, 0, 0, 0, 0, 0]),
                            store_predictions=False)
    assert meta["analysis"]["max_path_dist"] < limit


class TestScenarioGeometry:

    def test_lane_change_profile_is_continuous(self):
        s = np.linspace(0, 300, 6001)
        o = lane_change_offset(s, 3.5, start=100, ramp=25, hold=25)
        assert o[0] == 0 and o[-1] == 0 and o.max() == pytest.approx(3.5)
        assert np.max(np.abs(np.diff(o))) < 0.02           # no jumps at 5 cm spacing
        assert np.max(np.abs(np.diff(np.diff(o)))) < 1e-3  # no slope jumps

    def test_offset_shifts_a_straight_road_sideways(self):
        X = np.linspace(0, 100, 201)
        Y = np.zeros_like(X)
        X2, Y2, psi2 = apply_lateral_offset(X, Y, np.zeros_like(X), np.full_like(X, 2.0))
        assert np.allclose(Y2, 2.0) and np.allclose(X2, X) and np.allclose(psi2, 0.0)

    def test_arc_length_and_gap_check(self):
        X = np.array([0.0, 1.0, 2.0, 6.0])
        assert arc_length(X, np.zeros(4))[-1] == pytest.approx(6.0)
        with pytest.raises(ValueError):
            check_route(X, np.zeros(4), max_gap=2.0)

    def test_scenario_file_parses(self):
        sc = load_scenarios("src/config/carla_scenarios.yaml")
        assert {"highway_curves", "urban_turns", "roundabout", "double_lane_change"} <= set(sc)
        assert sc["low_friction"].friction_scale < 1.0
        assert sc["double_lane_change"].lane_change["offset"] == 3.5
