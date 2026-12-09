# tests/test_robustness.py
"""Tests for measurement noise, actuator delay, delay compensation and robustness tools."""

import numpy as np
import pytest

from src.analysis.robustness import (
    UncertaintySpec,
    closed_loop_spectral_radius,
    draw_samples,
    perturbed_vehicle,
    wilson_interval,
)
from src.controllers.delay_compensation import predict_through_delay
from src.controllers.mpc_controller import lateral_error_model_discrete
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


def _straight_run(cfg, veh, T=3.0, vx=10.0, e_y0=0.5, **sim_kwargs):
    m = cfg["mpc"]
    t = np.arange(0.0, T + 0.02, 0.02)
    n = 600
    X = np.linspace(0, vx * T + 60, n)
    sim = Simulator(build_mpc(cfg, veh), kp_long=2.0, Ts=0.02, plant=NonlinearPlant(veh, 0.02),
                    ddelta_min=m["ddelta_min"], ddelta_max=m["ddelta_max"],
                    delta_min=m["delta_min"], delta_max=m["delta_max"],
                    a_min=m["a_min"], a_max=m["a_max"], **sim_kwargs)
    x0 = np.array([vx, 0, 0, 0, 0, e_y0])
    return sim.run(t, np.full(n, vx), np.zeros(n), X, np.zeros(n), x0=x0, store_predictions=False)


class TestSimulatorHooks:

    def test_noise_reaches_controller_but_not_kpis(self, cfg, veh):
        _, _, _, meta = _straight_run(cfg, veh, measurement_noise={"Y": 0.05}, noise_seed=1)
        met = meta["metrics"]
        assert not np.allclose(met["e_y_meas"][:-1], met["e_y"][:-1])
        # KPIs are computed on the true state
        assert np.allclose(met["path_dist"], met["e_y"])

    def test_noise_is_reproducible_with_seed(self, cfg, veh):
        runs = [_straight_run(cfg, veh, measurement_noise={"psi": 0.01}, noise_seed=7)[0] for _ in range(2)]
        assert np.array_equal(runs[0], runs[1])

    def test_unknown_noise_key_raises(self, cfg, veh):
        with pytest.raises(ValueError):
            Simulator(build_mpc(cfg, veh), kp_long=2.0, Ts=0.02, measurement_noise={"heading": 0.1})

    @pytest.mark.parametrize("d", [1, 3, 5])
    def test_actuator_delay_shifts_applied_steering(self, cfg, veh, d):
        _, _, _, meta = _straight_run(cfg, veh, actuator_delay_steps=d)
        cmd, applied = meta["metrics"]["delta"], meta["metrics"]["delta_applied"]
        assert np.allclose(applied[d:-1], cmd[:-1 - d])
        assert np.allclose(applied[:d], 0.0)

    def test_negative_delay_raises(self, cfg, veh):
        with pytest.raises(ValueError):
            Simulator(build_mpc(cfg, veh), kp_long=2.0, Ts=0.02, actuator_delay_steps=-1)

    def test_compensation_recovers_delayed_performance(self, cfg, veh):
        """100 ms delay without compensation degrades; with it, close to the no-delay run."""
        base = _straight_run(cfg, veh, e_y0=1.0)[3]["analysis"]["RMSE_path_dist"]
        delayed = _straight_run(cfg, veh, e_y0=1.0, actuator_delay_steps=5)[3]["analysis"]["RMSE_path_dist"]
        comp = _straight_run(cfg, veh, e_y0=1.0, actuator_delay_steps=5,
                             delay_compensation_steps=5)[3]["analysis"]["RMSE_path_dist"]
        assert delayed > base
        assert abs(comp - base) < 0.5 * abs(delayed - base)


class TestDelayPredictor:

    def test_no_commands_returns_measurement(self, veh):
        x = np.array([0.3, 0.1, 0.05, 0.02])
        assert np.allclose(predict_through_delay(x, [], [], 12.0, veh, 0.02), x)

    def test_matches_model_propagation_on_straight_road(self, veh):
        x = np.array([0.3, 0.1, 0.05, 0.02])
        cmds = [0.01, 0.02, -0.01]
        Ad, Bd = lateral_error_model_discrete(12.0, veh, 0.02)
        ref = x.copy()
        for c in cmds:
            ref = Ad @ ref + Bd[:, 0] * c
        assert np.allclose(predict_through_delay(x, cmds, np.zeros(3), 12.0, veh, 0.02), ref)

    def test_curvature_term_keeps_heading_error_on_a_curve(self, veh):
        """Yaw rate equal to the reference yaw rate must not create heading error."""
        x = np.array([0.0, 0.0, 0.0, 0.2])
        out = predict_through_delay(x, [0.0], [0.2], 12.0, veh, 0.02)
        assert abs(out[2]) < 1e-12


class TestLinearDelayMargin:

    def test_uncompensated_100ms_is_unstable(self, cfg, veh):
        assert closed_loop_spectral_radius(build_mpc(cfg, veh), 12.0, delay_steps=5) > 1.0

    def test_exact_compensation_restores_nominal_spectral_radius(self, cfg, veh):
        mpc = build_mpc(cfg, veh)
        rho0 = closed_loop_spectral_radius(mpc, 12.0, delay_steps=0)
        rho_c = closed_loop_spectral_radius(mpc, 12.0, delay_steps=5, comp_steps=5)
        assert rho_c == pytest.approx(rho0, abs=1e-9)

    def test_compensation_tolerates_delay_mismatch(self, cfg, veh):
        mpc = build_mpc(cfg, veh)
        for d in (3, 4, 5):   # assumes 80 ms, actual 60-100 ms
            assert closed_loop_spectral_radius(mpc, 12.0, delay_steps=d, comp_steps=4) < 1.0


class TestMonteCarloTools:

    def test_samples_are_within_ranges_and_reproducible(self):
        spec = UncertaintySpec()
        a, b = draw_samples(spec, 50, seed=3), draw_samples(spec, 50, seed=3)
        assert a == b
        for s in a:
            assert 0.8 <= s["mass_scale"] <= 1.2
            assert 0.7 <= s["caf_scale"] <= 1.3 and 0.7 <= s["car_scale"] <= 1.3
            assert 3 <= s["delay_steps"] <= 5

    def test_perturbed_vehicle_does_not_mutate_nominal(self, veh):
        m0 = veh.m
        v = perturbed_vehicle(veh, {"mass_scale": 1.2, "caf_scale": 0.7, "car_scale": 1.3})
        assert veh.m == m0
        assert v.m == pytest.approx(1.2 * m0)
        assert v.Caf == pytest.approx(0.7 * veh.Caf)

    def test_wilson_interval(self):
        lo, hi = wilson_interval(0, 100)
        assert lo == 0.0 and 0.03 < hi < 0.04       # "rule of three"-like bound
        lo, hi = wilson_interval(50, 100)
        assert lo < 0.5 < hi
