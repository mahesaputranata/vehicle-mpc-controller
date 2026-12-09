# tests/test_carla_frames.py
"""CARLA <-> project frame conventions and actuator mapping (no simulator needed)."""

import numpy as np
import pytest

from src.carla_bridge.frames import (
    LongitudinalMapper,
    carla_pose_to_rh,
    carla_velocity_to_body,
    carla_yaw_rate_to_rh,
    rh_pose_to_carla,
    route_arrays,
    state_from_carla,
    steer_command,
    steering_curve_factor,
    total_heading_change,
)


class TestPose:

    def test_round_trip(self):
        for x, y, yaw in [(1.0, 2.0, 30.0), (-5.0, 7.5, -170.0), (0.0, 0.0, 0.0)]:
            X, Y, psi = carla_pose_to_rh(x, y, yaw)
            assert np.allclose(rh_pose_to_carla(X, Y, psi), (x, y, yaw))

    def test_carla_right_is_project_negative_y(self):
        """A point to CARLA's right (+y) is to our right, i.e. negative Y."""
        _, Y, _ = carla_pose_to_rh(0.0, 3.0, 0.0)
        assert Y == -3.0

    def test_carla_clockwise_yaw_is_negative_psi(self):
        """CARLA yaw +90 deg faces +y_carla (right) -> psi = -pi/2 (facing -Y)."""
        _, _, psi = carla_pose_to_rh(0.0, 0.0, 90.0)
        assert psi == pytest.approx(-np.pi / 2)


class TestVelocity:

    @pytest.mark.parametrize("yaw_deg", [0.0, 37.0, 90.0, -120.0, 179.0])
    def test_driving_straight_ahead_gives_pure_vx(self, yaw_deg):
        v = 12.0
        vxw, vyw = v * np.cos(np.radians(yaw_deg)), v * np.sin(np.radians(yaw_deg))
        _, _, psi = carla_pose_to_rh(0.0, 0.0, yaw_deg)
        vx, vy = carla_velocity_to_body(vxw, vyw, psi)
        assert vx == pytest.approx(v) and vy == pytest.approx(0.0, abs=1e-12)

    def test_sliding_left_is_positive_vy(self):
        """Car facing +x, moving towards -y_CARLA (its left) -> vy > 0."""
        vx, vy = carla_velocity_to_body(0.0, -2.0, 0.0)
        assert vx == pytest.approx(0.0, abs=1e-12) and vy == pytest.approx(2.0)

    def test_yaw_rate_sign(self):
        """Turning left in CARLA = yaw decreasing = negative omega_z -> r > 0."""
        assert carla_yaw_rate_to_rh(-20.0) == pytest.approx(np.radians(20.0))

    def test_left_turn_is_consistent_between_heading_and_yaw_rate(self):
        """Integrate a CARLA left turn; psi from the pose must grow like r."""
        omega_z, dt = -30.0, 0.02          # deg/s, CARLA
        yaw0, yaw1 = 10.0, 10.0 + omega_z * dt
        _, _, psi0 = carla_pose_to_rh(0, 0, yaw0)
        _, _, psi1 = carla_pose_to_rh(0, 0, yaw1)
        assert (psi1 - psi0) / dt == pytest.approx(carla_yaw_rate_to_rh(omega_z))

    def test_state_vector_layout(self):
        s = state_from_carla(5.0, -2.0, 0.0, 10.0, 0.0, 0.0)
        assert np.allclose(s, [10.0, 0.0, 0.0, 0.0, 5.0, 2.0])


class TestSteering:

    def test_left_delta_is_negative_carla_steer(self):
        assert steer_command(0.1, np.radians(70.0)) < 0.0

    def test_scaling_and_saturation(self):
        full = np.radians(70.0)
        assert steer_command(-0.5 * full, full) == pytest.approx(0.5)
        assert steer_command(2.0 * full, full) == -1.0

    def test_curve_factor_reduces_lock_and_increases_command(self):
        curve = [(0.0, 1.0), (20.0, 0.9), (60.0, 0.8), (120.0, 0.7)]
        assert steering_curve_factor(curve, 0.0) == 1.0
        assert steering_curve_factor(curve, 40.0 / 3.6) == pytest.approx(0.85)
        assert steering_curve_factor(curve, 100.0) == pytest.approx(0.7)   # clamped
        full = np.radians(70.0)
        assert abs(steer_command(0.1, full, 0.8)) > abs(steer_command(0.1, full, 1.0))

    def test_empty_curve_means_no_scaling(self):
        assert steering_curve_factor([], 30.0) == 1.0

    def test_invalid_lock_raises(self):
        with pytest.raises(ValueError):
            steer_command(0.1, 0.0)


class TestLongitudinalMapper:

    def test_accelerate_and_brake_are_exclusive(self):
        m = LongitudinalMapper()
        th, br = m(2.0, 0.0, 0.02)
        assert th > 0 and br == 0
        m.reset()
        th, br = m(-4.0, 0.0, 0.02)
        assert th == 0 and br > 0

    def test_coast_band(self):
        m = LongitudinalMapper(ki=0.0)
        assert m(0.05, 0.0, 0.02) == (0.0, 0.0)

    def test_integrator_adds_throttle_when_car_lags(self):
        m = LongitudinalMapper()
        first, _ = m(1.0, 0.0, 0.02)
        for _ in range(100):
            last, _ = m(1.0, 0.0, 0.02)       # measured accel stays 0 -> more pedal
        assert last > first

    def test_outputs_bounded(self):
        m = LongitudinalMapper()
        for _ in range(1000):
            th, br = m(50.0, -50.0, 0.02)
        assert 0.0 <= th <= 1.0 and br == 0.0


class TestRoute:

    def test_route_is_mirrored_and_unwrapped(self):
        yaws = [170.0, 175.0, 179.0, -179.0, -175.0]       # crosses +-180 in CARLA
        poses = [(float(i), 0.0, y) for i, y in enumerate(yaws)]
        X, Y, psi = route_arrays(poses)
        assert np.all(np.abs(np.diff(psi)) < np.radians(10.0))
        assert np.allclose(X, np.arange(5.0))

    def test_duplicates_removed(self):
        X, _, _ = route_arrays([(0, 0, 0), (0, 0, 0), (1, 0, 0)])
        assert len(X) == 2

    def test_too_short_raises(self):
        with pytest.raises(ValueError):
            route_arrays([(0, 0, 0)])

    def test_total_heading_change(self):
        psi = np.linspace(0.0, np.pi / 2, 50)
        assert total_heading_change(psi) == pytest.approx(np.pi / 2)
