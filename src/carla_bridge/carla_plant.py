# src/carla_bridge/carla_plant.py
"""
CARLA as a validation plant (software-in-the-loop).

`CarlaPlant` has the same interface as `NonlinearPlant`:

    new_state, acc = plant.step(state, delta=..., a=...)

so the existing `Simulator`, MPC, path reference and KPIs run unchanged; only
the "truth" now comes from CARLA's PhysX vehicle (engine, gearbox, tyre model,
suspension, steering curve) instead of our own bicycle model.

The world runs in synchronous mode with fixed_delta_seconds = Ts, so one
`step()` is exactly one control period and runs are reproducible. The
`CarlaSession` context manager always restores the server's settings and
destroys every actor it spawned, even on Ctrl+C. Leaving a server in
synchronous mode with no client ticking it makes it look frozen.
"""

from __future__ import annotations

import logging
import queue
from dataclasses import dataclass
from typing import Any

import numpy as np

from .frames import (
    LongitudinalMapper,
    carla_velocity_to_body,
    route_arrays,
    state_from_carla,
    steer_command,
    steering_curve_factor,
    total_heading_change,
)

try:
    import carla
except ImportError as exc:  # pragma: no cover - only hit without the client
    raise ImportError(
        "The CARLA Python client is not installed. Use Python 3.7-3.10 and "
        "`pip install carla==0.9.15` (it must match the server version)."
    ) from exc

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------ session

@dataclass
class CameraConfig:
    width: int = 640
    height: int = 360
    fov: float = 90.0
    record_every: int = 10         # keep every n-th frame (10 x 20 ms = 5 fps GIF, README-sized)


class CarlaSession:
    """Connect, switch to synchronous mode, spawn, and always clean up."""

    def __init__(self, host: str = "127.0.0.1", port: int = 2000, town: str | None = "Town04",
                 Ts: float = 0.02, timeout: float = 60.0, follow_spectator: bool = True,
                 no_rendering: bool = False) -> None:
        """no_rendering: CARLA's no-rendering mode (physics only, GPU nearly idle);
        cameras record nothing in this mode."""
        self.host, self.port, self.town = host, port, town
        self.no_rendering = bool(no_rendering)
        self.Ts = float(Ts)
        self.timeout = float(timeout)
        self.follow_spectator = follow_spectator
        self.client = None
        self.world = None
        self.map = None
        self._orig_settings = None
        self._actors: list[Any] = []
        self.vehicle = None
        self._cam_queue: queue.Queue | None = None
        self._cam_cfg: CameraConfig | None = None
        self.frames: list[Any] = []
        self.collisions: list[dict[str, Any]] = []
        self._tick_count = 0

    # -- lifecycle
    def __enter__(self) -> "CarlaSession":
        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(self.timeout)
        LOGGER.info("CARLA server %s, client %s",
                    self.client.get_server_version(), self.client.get_client_version())
        world = self.client.get_world()
        if self.town and not world.get_map().name.endswith(self.town):
            LOGGER.info("Loading %s (can take a minute)...", self.town)
            world = self.client.load_world(self.town)
        self.world = world
        self.map = world.get_map()
        self._orig_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.Ts
        settings.no_rendering_mode = self.no_rendering
        world.apply_settings(settings)
        world.tick()
        return self

    def __exit__(self, *exc: Any) -> None:
        for actor in reversed(self._actors):
            try:
                if hasattr(actor, "stop"):
                    actor.stop()
                actor.destroy()
            except RuntimeError:
                pass
        self._actors.clear()
        if self.world is not None and self._orig_settings is not None:
            self.world.apply_settings(self._orig_settings)
            LOGGER.info("Restored server settings (synchronous_mode=%s)",
                        self._orig_settings.synchronous_mode)

    # -- actors
    def destroy_actors(self) -> None:
        """Destroy everything spawned so far (vehicle, sensors); keep the world."""
        for actor in reversed(self._actors):
            try:
                if hasattr(actor, "stop"):
                    actor.stop()
                actor.destroy()
            except RuntimeError:
                pass
        self._actors.clear()
        self.vehicle = None
        self.collisions = []
        self.frames = []
        self._cam_queue = None
        self.world.tick()

    def spawn_vehicle(self, transform: "carla.Transform", blueprint: str = "vehicle.mini.cooper_s",
                      v0: float = 0.0, settle_ticks: int = 30) -> "carla.Vehicle":
        lib = self.world.get_blueprint_library()
        matches = lib.filter(blueprint)
        if not matches:
            raise RuntimeError(f"Blueprint {blueprint!r} not found")
        bp = matches[0]
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "hero")
        tf = carla.Transform(carla.Location(transform.location.x, transform.location.y,
                                            transform.location.z + 0.3), transform.rotation)
        vehicle = self.world.try_spawn_actor(bp, tf)
        if vehicle is None:
            raise RuntimeError("Spawn failed (point occupied?). Try another --spawn index.")
        self._actors.append(vehicle)
        self.vehicle = vehicle

        col_bp = lib.find("sensor.other.collision")
        col = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=vehicle)
        col.listen(lambda e: self.collisions.append(
            {"frame": e.frame, "other": e.other_actor.type_id,
             "impulse": float(np.hypot(e.normal_impulse.x, e.normal_impulse.y))}))
        self._actors.append(col)

        # let the suspension settle, then give the car its initial speed
        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        for _ in range(settle_ticks):
            self.tick()
        vehicle.apply_control(carla.VehicleControl())
        fwd = vehicle.get_transform().get_forward_vector()
        vehicle.set_target_velocity(carla.Vector3D(fwd.x * v0, fwd.y * v0, 0.0))
        self.tick()
        return vehicle

    def attach_chase_camera(self, cfg: CameraConfig | None = None) -> None:
        cfg = cfg or CameraConfig()
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(cfg.width))
        bp.set_attribute("image_size_y", str(cfg.height))
        bp.set_attribute("fov", str(cfg.fov))
        tf = carla.Transform(carla.Location(x=-6.0, z=2.6), carla.Rotation(pitch=-12.0))
        cam = self.world.spawn_actor(bp, tf, attach_to=self.vehicle,
                                     attachment_type=carla.AttachmentType.Rigid)
        self._cam_queue = queue.Queue()
        cam.listen(self._cam_queue.put)
        self._cam_cfg = cfg
        self._actors.append(cam)

    # -- stepping
    def tick(self) -> int:
        frame = self.world.tick()
        self._tick_count += 1
        if self._cam_queue is not None:
            img = None
            while True:
                try:
                    img = self._cam_queue.get(timeout=2.0)
                except queue.Empty:
                    break
                if img.frame >= frame:
                    break
            if img is not None and self._tick_count % self._cam_cfg.record_every == 0:
                arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
                self.frames.append(arr[:, :, 2::-1].copy())   # BGRA -> RGB
        if self.follow_spectator and not self.no_rendering and self.vehicle is not None:
            tf = self.vehicle.get_transform()
            fwd = tf.get_forward_vector()
            loc = tf.location - carla.Location(x=8.0 * fwd.x, y=8.0 * fwd.y) + carla.Location(z=4.0)
            self.world.get_spectator().set_transform(
                carla.Transform(loc, carla.Rotation(pitch=-15.0, yaw=tf.rotation.yaw)))
        return frame

    def save_gif(self, path: str, fps: float | None = None, width: int = 400, colors: int = 96) -> bool:
        if not self.frames:
            return False
        from PIL import Image
        fps = fps or 1.0 / (self.Ts * self._cam_cfg.record_every)
        imgs = [Image.fromarray(f) for f in self.frames]
        if width and imgs[0].width > width:
            size = (width, round(imgs[0].height * width / imgs[0].width))
            imgs = [im.resize(size, Image.BILINEAR) for im in imgs]
        # one shared palette keeps the file small and avoids colour flicker
        pal = imgs[len(imgs) // 2].quantize(colors=colors, method=Image.MEDIANCUT)
        imgs = [im.quantize(palette=pal, dither=Image.NONE) for im in imgs]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], loop=0,
                     duration=int(round(1000.0 / fps)), optimize=True)
        return True


# -------------------------------------------------------------------- route

def _pose(wp: "carla.Waypoint") -> tuple[float, float, float]:
    t = wp.transform
    return t.location.x, t.location.y, t.rotation.yaw


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def trace_route(world_map: "carla.Map", start: "carla.Transform", length_m: float,
                spacing: float = 0.5) -> tuple[list[tuple[float, float, float]], "carla.Waypoint"]:
    """Follow the lane from `start` for `length_m`, going straightest through junctions."""
    wp0 = world_map.get_waypoint(start.location, project_to_road=True,
                                 lane_type=carla.LaneType.Driving)
    wp, poses, travelled = wp0, [_pose(wp0)], 0.0
    while travelled < length_m:
        nxt = wp.next(spacing)
        if not nxt:
            break
        yaw = wp.transform.rotation.yaw
        wp = min(nxt, key=lambda w: abs(_wrap_deg(w.transform.rotation.yaw - yaw)))
        poses.append(_pose(wp))
        travelled += spacing
    return poses, wp0


def pick_spawn_point(world_map: "carla.Map", length_m: float, min_radius: float = 25.0,
                     spacing: float = 2.0) -> int:
    """
    Index of the spawn point whose route has the most total heading change,
    among routes that reach the full length and never curve tighter than
    `min_radius`, i.e. the most interesting route that is still drivable at speed.
    """
    best, best_score = 0, -1.0
    for i, sp in enumerate(world_map.get_spawn_points()):
        poses, _ = trace_route(world_map, sp, length_m, spacing)
        if len(poses) * spacing < 0.95 * length_m:
            continue
        _, _, psi = route_arrays(poses)
        kappa = np.convolve(np.abs(np.diff(psi)) / spacing, np.ones(3) / 3.0, mode="same")
        if np.max(kappa) > 1.0 / min_radius:
            continue
        score = total_heading_change(psi)
        if score > best_score:
            best, best_score = i, score
    LOGGER.info("Auto-selected spawn point %d (total heading change %.0f deg)",
                best, np.degrees(best_score))
    return best


# -------------------------------------------------------------------- plant

class CarlaPlant:
    """Drop-in replacement for `NonlinearPlant` backed by a CARLA vehicle."""

    def __init__(self, session: CarlaSession, Ts: float,
                 long_mapper: LongitudinalMapper | None = None, a_filter: float = 0.3) -> None:
        if session.vehicle is None:
            raise ValueError("spawn a vehicle in the session first")
        self.session = session
        self.vehicle = session.vehicle
        self.Ts = float(Ts)
        self.long_mapper = long_mapper or LongitudinalMapper()
        self.a_filter = float(a_filter)

        pc = self.vehicle.get_physics_control()
        front = [w for w in pc.wheels[:2]]
        self.max_steer_rad = float(np.radians(np.mean([w.max_steer_angle for w in front])))
        self.steering_curve = [(p.x, p.y) for p in pc.steering_curve]
        try:
            self.physics = self._describe_physics(pc)
        except Exception as exc:  # informational only, never fail a run on it
            LOGGER.warning("Could not read vehicle physics: %s", exc)
            self.physics = {"max_steer_deg": float(np.degrees(self.max_steer_rad))}
        self.reset_debug_stats()
        self._state = self.read_state()

    # -- interface shared with NonlinearPlant
    def reset_debug_stats(self) -> None:
        self.debug_stats = {"steer_saturation_count": 0, "collision_count": 0, "ticks": 0}
        self.log = {"steer_cmd": [], "wheel_angle": [], "throttle": [], "brake": [], "a_meas": []}
        self._a_meas = 0.0
        self.long_mapper.reset()

    def get_debug_stats(self) -> dict[str, int]:
        self.debug_stats["collision_count"] = len(self.session.collisions)
        return dict(self.debug_stats)

    def step(self, states: np.ndarray, delta: float, a: float, **_: Any) -> tuple[np.ndarray, np.ndarray]:
        """Apply (delta, a) for one period. `states` is ignored: CARLA owns the truth."""
        vx = self._state[0]
        steer = steer_command(delta, self.max_steer_rad,
                              steering_curve_factor(self.steering_curve, vx))
        if abs(steer) >= 1.0:
            self.debug_stats["steer_saturation_count"] += 1
        throttle, brake = self.long_mapper(a, self._a_meas, self.Ts)
        self.vehicle.apply_control(carla.VehicleControl(
            throttle=throttle, steer=steer, brake=brake, hand_brake=False, reverse=False))
        self.session.tick()
        self.debug_stats["ticks"] += 1

        new = self.read_state()
        a_raw = (new[0] - self._state[0]) / self.Ts
        self._a_meas += self.a_filter * (a_raw - self._a_meas)
        acc_w = self.vehicle.get_acceleration()
        ax, ay = carla_velocity_to_body(acc_w.x, acc_w.y, new[2])
        self._state = new

        self.log["steer_cmd"].append(steer)
        self.log["wheel_angle"].append(self.wheel_angle())
        self.log["throttle"].append(throttle)
        self.log["brake"].append(brake)
        self.log["a_meas"].append(self._a_meas)
        return new.copy(), np.array([ax, ay, 0.0])

    # -- helpers
    def read_state(self) -> np.ndarray:
        tf = self.vehicle.get_transform()
        v = self.vehicle.get_velocity()
        w = self.vehicle.get_angular_velocity()
        return state_from_carla(tf.location.x, tf.location.y, tf.rotation.yaw, v.x, v.y, w.z)

    def wheel_angle(self) -> float:
        """Measured front road-wheel angle [rad, left positive], NaN if unavailable."""
        try:
            fl = self.vehicle.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)
            fr = self.vehicle.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel)
            return -float(np.radians(0.5 * (fl + fr)))
        except (AttributeError, RuntimeError):
            return float("nan")

    def _describe_physics(self, pc: Any) -> dict[str, Any]:
        """Physics parameters CARLA uses for this car (for the report / sys-id)."""
        tf = self.vehicle.get_transform()
        fwd = tf.get_forward_vector()
        com = tf.transform(pc.center_of_mass)
        # wheel positions are world coordinates in cm
        along = [((w.position.x / 100.0 - com.x) * fwd.x + (w.position.y / 100.0 - com.y) * fwd.y)
                 for w in pc.wheels]
        lf = float(np.mean(along[:2]))
        lr = float(-np.mean(along[2:]))
        return {
            "mass": float(pc.mass),
            "moi": float(pc.moi),
            "lf_est": lf,
            "lr_est": lr,
            "wheelbase_est": lf + lr,
            "max_steer_deg": float(np.degrees(self.max_steer_rad)),
            "steering_curve": self.steering_curve,
            "tire_friction": [float(w.tire_friction) for w in pc.wheels],
            "lat_stiff_value": [float(getattr(w, "lat_stiff_value", np.nan)) for w in pc.wheels],
        }
