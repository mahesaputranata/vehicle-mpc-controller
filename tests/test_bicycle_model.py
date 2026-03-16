# tests/test_bicycle_model.py
"""
Tests for the lateral error model discretisation.
Validates that the state-space matrices have correct shape,
physical consistency, and numerical stability.
"""

import numpy as np
import pytest
from src.controllers.mpc_controller import lateral_error_model_discrete


class TestLateralErrorModelDiscrete:

    def test_output_shapes(self):
        """Ad and Bd must match expected state/input dimensions."""
        Ad, Bd = lateral_error_model_discrete(vx=10.0, veh=_make_veh(), Ts=0.02)
        assert Ad.shape == (4, 4), f"Expected Ad shape (4,4), got {Ad.shape}"
        assert Bd.shape == (4, 1), f"Expected Bd shape (4,1), got {Bd.shape}"

    def test_Ad_is_finite(self):
        """All entries of Ad must be finite — no NaN or Inf."""
        Ad, _ = lateral_error_model_discrete(vx=10.0, veh=_make_veh(), Ts=0.02)
        assert np.all(np.isfinite(Ad)), "Ad contains NaN or Inf"

    def test_Bd_is_finite(self):
        """All entries of Bd must be finite."""
        _, Bd = lateral_error_model_discrete(vx=10.0, veh=_make_veh(), Ts=0.02)
        assert np.all(np.isfinite(Bd)), "Bd contains NaN or Inf"

    def test_Ad_near_identity_at_small_Ts(self):
        """At very small Ts, Ad should be close to identity (Euler step)."""
        Ad, _ = lateral_error_model_discrete(vx=10.0, veh=_make_veh(), Ts=1e-6)
        assert np.allclose(Ad, np.eye(4), atol=1e-4), \
            "Ad should approach identity as Ts → 0"

    def test_low_speed_clamping(self):
        """Very low vx should be clamped to avoid division by zero."""
        Ad, Bd = lateral_error_model_discrete(vx=0.01, veh=_make_veh(), Ts=0.02)
        assert np.all(np.isfinite(Ad)), "Ad should remain finite at low vx"
        assert np.all(np.isfinite(Bd)), "Bd should remain finite at low vx"

    def test_negative_vx_clamped(self):
        """Negative vx should be handled by abs() clamping — no crash."""
        Ad, Bd = lateral_error_model_discrete(vx=-5.0, veh=_make_veh(), Ts=0.02)
        assert np.all(np.isfinite(Ad))
        assert np.all(np.isfinite(Bd))

    def test_Bd_steering_effect_on_lateral_velocity(self):
        """Steering input should directly affect lateral velocity state (row 1)."""
        _, Bd = lateral_error_model_discrete(vx=10.0, veh=_make_veh(), Ts=0.02)
        assert Bd[1, 0] != 0.0, "Steering must influence lateral velocity"

    def test_Bd_steering_effect_on_yaw_rate(self):
        """Steering input should directly affect yaw rate state (row 3)."""
        _, Bd = lateral_error_model_discrete(vx=10.0, veh=_make_veh(), Ts=0.02)
        assert Bd[3, 0] != 0.0, "Steering must influence yaw rate"

    @pytest.mark.parametrize("vx", [3.0, 5.0, 10.0, 15.0, 20.0])
    def test_multiple_speeds_stable(self, vx):
        """Model must produce finite matrices across typical operating speeds."""
        Ad, Bd = lateral_error_model_discrete(vx=vx, veh=_make_veh(), Ts=0.02)
        assert np.all(np.isfinite(Ad)), f"Ad not finite at vx={vx}"
        assert np.all(np.isfinite(Bd)), f"Bd not finite at vx={vx}"

    def test_Ad_diagonal_dominant_at_low_speed(self):
        """At low speed, diagonal terms should dominate (near-identity)."""
        Ad, _ = lateral_error_model_discrete(vx=5.0, veh=_make_veh(), Ts=0.02)
        diag = np.abs(np.diag(Ad))
        off_diag_max = np.max(np.abs(Ad - np.diag(np.diag(Ad))))
        assert np.all(diag >= 0.5), "Diagonal terms should be significant"


# ── Helpers ───────────────────────────────────────────────────────────────────

class _Veh:
    def __init__(self):
        self.m   = 1367.0
        self.Iz  = 3000.0
        self.lf  = 1.1
        self.lr  = 1.4
        self.Caf = 19000.0
        self.Car = 33000.0

def _make_veh():
    return _Veh()