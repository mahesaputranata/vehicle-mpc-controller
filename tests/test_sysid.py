# tests/test_sysid.py
"""Bicycle-model identification (src/analysis/sysid.py) and the limit-cycle flag."""

import numpy as np
import pytest

from src.analysis.sysid import fit_bicycle_output_error, simulate_window

TRUE = dict(Caf=60000.0, Car=80000.0, Iz=1500.0)
M, LF, LR, TS = 1130.0, 0.9, 1.6, 0.02


def _drive(seed, n=1500, vx0=12.0, noise=0.0):
    """Log of the same bicycle model driven by a random smooth steering signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * TS
    delta = sum(a * np.sin(2 * np.pi * f * t + p)
                for a, f, p in zip(rng.uniform(0.005, 0.03, 4), rng.uniform(0.1, 1.5, 4),
                                   rng.uniform(0, 2 * np.pi, 4)))
    x = np.zeros((n, 6))
    x[:, 0] = vx0 + 3 * np.sin(0.05 * t)
    for k in range(n - 1):
        vy, r = simulate_window(x[k:k + 2], delta[k:k + 1], m=M, lf=LF, lr=LR, Ts=TS, **TRUE)
        x[k + 1, 1], x[k + 1, 3] = vy, r
    if noise:
        x[:, 1] += rng.normal(0, noise, n)
        x[:, 3] += rng.normal(0, noise / 5, n)
    return x, delta


def test_recovers_parameters_from_clean_data():
    res = fit_bicycle_output_error([_drive(1), _drive(2, vx0=18.0)], M, LF, LR, TS)
    assert res.Caf == pytest.approx(TRUE["Caf"], rel=0.02)
    assert res.Car == pytest.approx(TRUE["Car"], rel=0.02)
    assert res.Iz == pytest.approx(TRUE["Iz"], rel=0.02)
    assert res.r2_vy > 0.999 and res.r2_r > 0.999


def test_noisy_data_still_predicts_well():
    res = fit_bicycle_output_error([_drive(3, noise=0.02), _drive(4, vx0=16.0, noise=0.02)],
                                   M, LF, LR, TS)
    assert res.r2_r > 0.9
    assert res.Iz == pytest.approx(TRUE["Iz"], rel=0.25)


def test_too_little_data_raises():
    x, d = _drive(5, n=60)
    with pytest.raises(ValueError):
        fit_bicycle_output_error([(x, d)], M, LF, LR, TS)


def test_limit_cycle_flag():
    import carla_compare as cc
    Ts, limit = 0.02, 0.05
    n = 400
    calm = np.sin(np.arange(n) * Ts) * 0.05
    saw = np.cumsum(np.where((np.arange(n) // 10) % 2 == 0, limit, -limit))
    for delta, expect in ((calm, False), (saw, True)):
        meta = {"analysis": {"RMSE_path_dist": 0.1, "max_path_dist": 0.2, "RMSE_e_psi": 0.0,
                             "delta_saturation_ratio": 0.0, "max_delta": 0.1, "path_completed": 1.0},
                "metrics": {"on_path": np.ones(n, bool), "delta": delta}}
        assert cc.summarise(meta, 1.0, n, limit, Ts)["limit_cycle"] is expect
