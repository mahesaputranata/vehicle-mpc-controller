# tests/test_speed_planner.py
"""
Tests for the speed planner pipeline.
Validates curvature computation, safe speed limits,
smoothing behaviour, and physical constraint compliance.
"""

import numpy as np
import pytest
from src.controllers.speed_planner.speed_planner_mark1 import (
    compute_curvature,
    compute_safe_speed,
    smooth_speed_profile,
    generate_speed_profile_mark_1,
)


class TestComputeCurvature:

    def test_straight_line_zero_curvature(self):
        """A straight-line path must produce near-zero curvature."""
        N = 100
        psi_ref = np.zeros(N)
        X_ref = np.linspace(0, 100, N)
        Y_ref = np.zeros(N)
        kappa = compute_curvature(psi_ref, X_ref, Y_ref)
        assert np.allclose(kappa, 0.0, atol=1e-6), \
            "Straight line should produce zero curvature"

    def test_output_length_matches_input(self):
        """Output length must match input length."""
        N = 50
        psi_ref = np.linspace(0, np.pi, N)
        X_ref = np.cos(np.linspace(0, np.pi, N))
        Y_ref = np.sin(np.linspace(0, np.pi, N))
        kappa = compute_curvature(psi_ref, X_ref, Y_ref)
        assert len(kappa) == N

    def test_curvature_is_finite(self):
        """Curvature must be finite for valid inputs."""
        N = 100
        t = np.linspace(0, 2 * np.pi, N)
        X_ref = np.cos(t)
        Y_ref = np.sin(t)
        psi_ref = t + np.pi / 2
        kappa = compute_curvature(psi_ref, X_ref, Y_ref)
        assert np.all(np.isfinite(kappa)), "Curvature contains NaN or Inf"

    def test_sine_path_has_nonzero_curvature(self):
        """A sinusoidal path must produce non-zero curvature in curved regions."""
        N = 200
        X_ref = np.linspace(0, 20, N)
        Y_ref = np.sin(X_ref)
        psi_ref = np.arctan(np.cos(X_ref))
        kappa = compute_curvature(psi_ref, X_ref, Y_ref)
        assert np.max(np.abs(kappa)) > 1e-4, \
            "Sine path should have non-zero curvature"


class TestComputeSafeSpeed:

    def test_zero_curvature_returns_nominal(self):
        """Zero curvature path should allow full nominal speed."""
        kappa = np.zeros(100)
        v = compute_safe_speed(kappa, v_nominal=10.0, a_lat_max=6.0)
        assert np.allclose(v, 10.0, atol=0.1), \
            "Straight path should allow nominal speed"

    def test_high_curvature_reduces_speed(self):
        """High curvature must result in lower safe speed."""
        kappa_straight = np.full(10, 0.001)
        kappa_curved = np.full(10, 0.5)
        v_straight = compute_safe_speed(kappa_straight, v_nominal=20.0)
        v_curved = compute_safe_speed(kappa_curved, v_nominal=20.0)
        assert np.mean(v_curved) < np.mean(v_straight), \
            "High curvature should produce lower safe speed"

    def test_speed_never_exceeds_nominal(self):
        """Safe speed must never exceed nominal speed."""
        kappa = np.random.uniform(0, 0.5, 100)
        v_nominal = 15.0
        v = compute_safe_speed(kappa, v_nominal=v_nominal)
        assert np.all(v <= v_nominal + 1e-6), \
            f"Speed exceeded nominal: max={v.max():.2f} > {v_nominal}"

    def test_speed_is_positive(self):
        """Safe speed must always be positive."""
        kappa = np.random.uniform(0, 1.0, 100)
        v = compute_safe_speed(kappa, v_nominal=10.0)
        assert np.all(v > 0), "Speed must be strictly positive"

    def test_speed_is_finite(self):
        """Safe speed must be finite for valid curvature inputs."""
        kappa = np.linspace(0, 0.5, 100)
        v = compute_safe_speed(kappa, v_nominal=10.0)
        assert np.all(np.isfinite(v)), "Speed contains NaN or Inf"


class TestSmoothSpeedProfile:

    def test_output_length_preserved(self):
        """Smoothed profile must have same length as input."""
        v = np.random.uniform(5.0, 15.0, 100)
        v_smooth = smooth_speed_profile(v, alpha=0.3)
        assert len(v_smooth) == len(v)

    def test_smoothing_reduces_variance(self):
        """Smoothed profile must have lower variance than raw input."""
        v = np.random.uniform(3.0, 15.0, 200)
        v_smooth = smooth_speed_profile(v, alpha=0.3)
        assert np.var(v_smooth) <= np.var(v), \
            "Smoothing must reduce variance"

    def test_alpha_1_unchanged(self):
        """Alpha=1.0 means no smoothing — output equals input."""
        v = np.array([5.0, 10.0, 3.0, 8.0, 6.0])
        v_smooth = smooth_speed_profile(v, alpha=1.0)
        assert np.allclose(v_smooth, v, atol=1e-9), \
            "Alpha=1.0 should return input unchanged"

    def test_first_element_preserved(self):
        """First element must always equal the first input value."""
        v = np.array([7.0, 3.0, 10.0, 5.0])
        v_smooth = smooth_speed_profile(v, alpha=0.5)
        assert v_smooth[0] == v[0], "First element must be preserved"


class TestGenerateSpeedProfileMark1:

    def test_output_length_matches_trajectory(self):
        """Speed profile length must match trajectory length."""
        N = 100
        X_ref = np.linspace(0, 50, N)
        Y_ref = np.zeros(N)
        psi_ref = np.zeros(N)
        v = generate_speed_profile_mark_1(psi_ref, X_ref, Y_ref, v_nominal=10.0)
        assert len(v) == N

    def test_speed_never_exceeds_nominal(self):
        """Full pipeline must never exceed the nominal speed."""
        N = 200
        X_ref = np.linspace(0, 40, N)
        Y_ref = 2.0 * np.sin(X_ref / 5.0)
        psi_ref = np.arctan(2.0 / 5.0 * np.cos(X_ref / 5.0))
        v_nominal = 8.0
        v = generate_speed_profile_mark_1(
            psi_ref, X_ref, Y_ref, v_nominal=v_nominal
        )
        assert np.all(v <= v_nominal + 1e-6), \
            f"Speed exceeded nominal: max={v.max():.2f}"

    def test_speed_is_positive(self):
        """Full pipeline must produce strictly positive speed."""
        N = 100
        X_ref = np.linspace(0, 30, N)
        Y_ref = np.sin(X_ref)
        psi_ref = np.arctan(np.cos(X_ref))
        v = generate_speed_profile_mark_1(psi_ref, X_ref, Y_ref, v_nominal=10.0)
        assert np.all(v > 0), "Speed must be strictly positive"

    def test_speed_is_finite(self):
        """Full pipeline must produce finite speed values."""
        N = 100
        X_ref = np.linspace(0, 30, N)
        Y_ref = np.zeros(N)
        psi_ref = np.zeros(N)
        v = generate_speed_profile_mark_1(psi_ref, X_ref, Y_ref, v_nominal=10.0)
        assert np.all(np.isfinite(v)), "Speed profile contains NaN or Inf"

    @pytest.mark.parametrize("v_nominal", [3.0, 5.0, 8.0, 10.0])
    def test_parametric_nominal_speeds(self, v_nominal):
        """Pipeline must be stable across a range of nominal speeds."""
        N = 100
        X_ref = np.linspace(0, 30, N)
        Y_ref = np.sin(X_ref)
        psi_ref = np.arctan(np.cos(X_ref))
        v = generate_speed_profile_mark_1(
            psi_ref, X_ref, Y_ref, v_nominal=v_nominal
        )
        assert np.all(np.isfinite(v))
        assert np.all(v > 0)
        assert np.all(v <= v_nominal + 1e-6)