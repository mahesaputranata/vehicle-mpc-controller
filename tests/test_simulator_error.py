# tests/test_simulator_error.py
"""
Tests for the lateral error computation inside the simulator.
These mirror exactly how the simulator computes geometric
projection errors — isolating that logic for unit testing.
"""

import numpy as np
import pytest


def compute_lateral_error(psi_ref, X_ref, Y_ref, X_veh, Y_veh):
    """
    Replicates the lateral error computation from simulator.py.
    Extracted here for isolated unit testing.
    """
    dx = X_veh - X_ref
    dy = Y_veh - Y_ref
    e_y = -np.sin(psi_ref) * dx + np.cos(psi_ref) * dy
    return e_y


def compute_heading_error(psi, psi_ref):
    """Heading error wrapped to [-pi, pi]."""
    return np.arctan2(np.sin(psi - psi_ref), np.cos(psi - psi_ref))


class TestLateralErrorComputation:

    def test_zero_error_on_reference(self):
        """Vehicle exactly on reference path must have zero lateral error."""
        e_y = compute_lateral_error(
            psi_ref=0.0, X_ref=10.0, Y_ref=5.0,
            X_veh=10.0, Y_veh=5.0
        )
        assert abs(e_y) < 1e-10, f"Expected zero error, got {e_y}"

    def test_positive_lateral_offset(self):
        """Vehicle offset left of a northward path must give positive error."""
        # Path heading north (psi=pi/2), vehicle offset left (negative X)
        e_y = compute_lateral_error(
            psi_ref=np.pi / 2,
            X_ref=0.0, Y_ref=0.0,
            X_veh=-1.0, Y_veh=0.0
        )
        assert e_y > 0, f"Expected positive lateral error, got {e_y}"

    def test_negative_lateral_offset(self):
        """Vehicle offset right of a northward path must give negative error."""
        e_y = compute_lateral_error(
            psi_ref=np.pi / 2,
            X_ref=0.0, Y_ref=0.0,
            X_veh=1.0, Y_veh=0.0
        )
        assert e_y < 0, f"Expected negative lateral error, got {e_y}"

    def test_error_magnitude_matches_offset(self):
        """Error magnitude must equal perpendicular offset distance."""
        offset = 2.5
        e_y = compute_lateral_error(
            psi_ref=0.0,
            X_ref=0.0, Y_ref=0.0,
            X_veh=0.0, Y_veh=offset
        )
        assert abs(abs(e_y) - offset) < 1e-9, \
            f"Expected magnitude {offset}, got {abs(e_y)}"

    def test_error_is_zero_for_longitudinal_offset(self):
        """Offset purely along the path direction must give zero lateral error."""
        e_y = compute_lateral_error(
            psi_ref=0.0,
            X_ref=0.0, Y_ref=0.0,
            X_veh=5.0, Y_veh=0.0
        )
        assert abs(e_y) < 1e-9, \
            f"Longitudinal offset should give zero lateral error, got {e_y}"

    @pytest.mark.parametrize("psi_ref", [0.0, np.pi/4, np.pi/2, np.pi, -np.pi/3])
    def test_on_path_zero_error_all_headings(self, psi_ref):
        """On-path vehicle must have zero error regardless of heading."""
        e_y = compute_lateral_error(
            psi_ref=psi_ref,
            X_ref=5.0, Y_ref=3.0,
            X_veh=5.0, Y_veh=3.0
        )
        assert abs(e_y) < 1e-10, \
            f"On-path error should be zero at psi_ref={psi_ref:.3f}, got {e_y}"


class TestHeadingErrorComputation:

    def test_zero_heading_error(self):
        """Matching headings must give zero error."""
        e_psi = compute_heading_error(psi=0.5, psi_ref=0.5)
        assert abs(e_psi) < 1e-10

    def test_heading_error_wrapped(self):
        """Heading error must be wrapped to [-pi, pi]."""
        e_psi = compute_heading_error(psi=0.1, psi_ref=6.0)
        assert -np.pi <= e_psi <= np.pi, \
            f"Heading error not wrapped: {e_psi}"

    def test_small_positive_error(self):
        """Small positive heading deviation must give positive error."""
        e_psi = compute_heading_error(psi=0.2, psi_ref=0.1)
        assert e_psi > 0

    def test_small_negative_error(self):
        """Small negative heading deviation must give negative error."""
        e_psi = compute_heading_error(psi=0.1, psi_ref=0.2)
        assert e_psi < 0

    @pytest.mark.parametrize("delta", [-np.pi/4, -0.1, 0.0, 0.1, np.pi/4])
    def test_error_equals_delta_for_small_angles(self, delta):
        """For small angles, error should equal the difference directly."""
        psi_ref = 0.3
        psi = psi_ref + delta
        e_psi = compute_heading_error(psi, psi_ref)
        assert abs(e_psi - delta) < 1e-9, \
            f"Expected {delta:.4f}, got {e_psi:.4f}"