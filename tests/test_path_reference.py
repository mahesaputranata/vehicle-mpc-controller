# tests/test_path_reference.py
"""Tests for the arc-length (closest point) path reference."""

import numpy as np
import pytest

from src.simulation.path_reference import PathReference


def _straight(n=101, L=100.0):
    X = np.linspace(0.0, L, n)
    return PathReference(X, np.zeros(n), np.zeros(n), v_ref=np.full(n, 10.0))


def _circle(R=20.0, n=400):
    phi = np.linspace(0.0, np.pi, n)
    return PathReference(R * np.sin(phi), R * (1 - np.cos(phi)), phi), R


class TestProjection:

    def test_on_path_zero_error(self):
        p = _straight().project(37.3, 0.0, local=False)
        assert abs(p.e_y) < 1e-12
        assert abs(p.s - 37.3) < 1e-9

    def test_left_offset_positive(self):
        assert _straight().project(10.0, 1.5, local=False).e_y == pytest.approx(1.5)

    def test_right_offset_negative(self):
        assert _straight().project(10.0, -2.0, local=False).e_y == pytest.approx(-2.0)

    def test_longitudinal_position_does_not_leak_into_lateral_error(self):
        """The core property the time-indexed reference violated."""
        path, R = _circle()
        for phi in np.linspace(0.2, 2.8, 8):
            Xw, Yw = (R + 0.5) * np.sin(phi), R - (R + 0.5) * np.cos(phi)
            p = path.project(Xw, Yw, local=False)
            assert p.e_y == pytest.approx(-0.5, abs=5e-3)
            assert p.s == pytest.approx(R * phi, abs=0.1)

    def test_past_end_is_off_path_and_extrapolates(self):
        path = _straight(L=50.0)
        p = path.project(60.0, 1.0, local=False)
        assert not p.on_path
        assert p.e_y == pytest.approx(1.0)
        assert p.s == pytest.approx(60.0)

    def test_local_search_far_past_end(self):
        """Regression: local window must not run off the last segment."""
        path = _straight(L=50.0)
        for x in np.arange(0.0, 200.0, 0.5):
            p = path.project(x, 0.2)
        assert not p.on_path
        assert p.s == pytest.approx(199.5)

    def test_duplicate_points_are_dropped(self):
        X = np.concatenate([np.linspace(0, 10, 11), np.full(5, 10.0)])
        path = PathReference(X, np.zeros_like(X), np.zeros_like(X))
        assert len(path.s) == 11
        assert path.length == pytest.approx(10.0)

    def test_local_search_progresses_monotonically(self):
        path = _straight()
        s_prev = -1.0
        for x in np.linspace(0, 90, 50):
            s = path.project(x, 0.3).s
            assert s >= s_prev
            s_prev = s


class TestPreview:

    def test_circle_curvature(self):
        path, R = _circle()
        mid = slice(10, -10)
        assert np.allclose(path.kappa[mid], 1.0 / R, rtol=1e-3)

    def test_yaw_rate_preview_on_circle(self):
        path, R = _circle()
        r = path.yaw_rate_preview(s0=5.0, vx=10.0, Ts=0.02, hz=50)
        assert np.allclose(r, 10.0 / R, rtol=1e-3)

    def test_yaw_rate_zero_beyond_end(self):
        path, _ = _circle()
        r = path.yaw_rate_preview(s0=path.length + 1.0, vx=10.0, Ts=0.02, hz=10)
        assert np.allclose(r, 0.0)

    def test_speed_lookup(self):
        assert _straight().speed_at(42.0) == pytest.approx(10.0)
