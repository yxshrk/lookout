import math

import numpy as np
import pytest
from conftest import blank_scene

from lookout.aircraft import BatteryLow, Camera, DroneSpec, GuardrailError
from lookout.simulator.drone import SimulatedDrone


def test_footprint_grows_with_altitude():
    cam = Camera(hfov_deg=90, width_px=640, height_px=480)
    assert cam.footprint(50) == pytest.approx((100, 75))
    assert cam.gsd(50) == pytest.approx(100 / 640)
    assert cam.altitude_for_gsd(cam.gsd(37)) == pytest.approx(37)


def test_lowest_altitude_matches_source_resolution(scene):
    drone = SimulatedDrone(scene)
    assert drone.camera.gsd(drone.min_altitude) == pytest.approx(scene.gsd)


def test_pixel_and_world_round_trip(scene):
    drone = SimulatedDrone(scene)
    drone.set_altitude(40)
    drone.fly_to(60, 45)
    frame = drone.capture()
    for x, y in [(60, 45), (55.5, 41.25), (70, 50)]:
        assert frame.to_world(*frame.to_pixel(x, y)) == pytest.approx((x, y))


def test_photo_shows_ground_where_geometry_says():
    """Paint a red square at a known spot and find it in the photo."""
    s = blank_scene()
    gx, gy = 47.0, 33.0
    s.image[round((gy - 1) / s.gsd) : round((gy + 1) / s.gsd), round((gx - 1) / s.gsd) : round((gx + 1) / s.gsd)] = (
        255,
        0,
        0,
    )
    drone = SimulatedDrone(s)
    drone.set_altitude(30)
    drone.fly_to(55, 40)
    frame = drone.capture()
    red = (frame.image[..., 0] > 200) & (frame.image[..., 1] < 80)
    ys, xs = np.nonzero(red)
    assert len(xs) > 0
    x, y = frame.to_world(xs.mean() + 0.5, ys.mean() + 0.5)
    assert math.hypot(x - gx, y - gy) < 2 * frame.gsd


def test_ground_outside_the_map_is_black(scene):
    drone = SimulatedDrone(scene)
    drone.set_altitude(40)
    frame = drone.capture()  # over home, the top-left corner
    assert frame.image[0, 0].tolist() == [0, 0, 0]
    assert frame.image[-1, -1].tolist() == [100, 100, 100]


def test_geofence_rejects_and_changes_nothing(scene):
    drone = SimulatedDrone(scene)
    drone.set_altitude(40)
    before = drone.x, drone.y, drone.altitude, drone.battery, drone.t
    with pytest.raises(GuardrailError, match="outside the search area"):
        drone.fly_to(500, 10)
    assert (drone.x, drone.y, drone.altitude, drone.battery, drone.t) == before


def test_altitude_limits(scene):
    drone = SimulatedDrone(scene)
    with pytest.raises(GuardrailError):
        drone.set_altitude(drone.min_altitude - 1)
    with pytest.raises(GuardrailError):
        drone.set_altitude(drone.spec.max_altitude_m + 1)


def test_cannot_fly_or_photograph_before_take_off(scene):
    drone = SimulatedDrone(scene)
    with pytest.raises(GuardrailError, match="take off"):
        drone.fly_to(10, 10)
    with pytest.raises(GuardrailError, match="take off"):
        drone.capture()


def test_battery_reserve_is_never_planned_into(scene):
    spec = DroneSpec(battery_s=60, reserve_s=20, speed_mps=10, climb_mps=10)
    drone = SimulatedDrone(scene, spec)
    drone.set_altitude(30)  # 3 s up; 3 s to come down
    before = drone.battery
    # 60 m out costs 6 s, then 6 s back and 3 s down: 60 - 3 - 6 = 51 left >= 15 + 20 needed. Fine.
    drone.fly_to(60, 0)
    # Another 50 m out would leave 46 s against 11 + 3 + 20 = 34 needed; still fine.
    drone.fly_to(110, 0)
    # Photos cost 2 s each; spare battery shrinks until the drone refuses.
    with pytest.raises(BatteryLow):
        for _ in range(100):
            drone.capture()
    assert drone.spare_battery() >= 0
    drone.return_home()
    assert drone.landed and drone.battery >= spec.reserve_s - 1e-9
    assert before > drone.battery


def test_landed_drone_does_nothing(scene):
    drone = SimulatedDrone(scene)
    drone.set_altitude(40)
    drone.return_home()
    with pytest.raises(GuardrailError, match="landed"):
        drone.fly_to(10, 10)


ZONE = (40.0, 20.0, 80.0, 60.0)


def test_the_drone_goes_round_a_no_fly_zone_and_never_through_it():
    drone = SimulatedDrone(blank_scene(gsd=0.04), home=(10.0, 40.0), no_fly=(ZONE,))
    drone.set_altitude(30)
    with pytest.raises(GuardrailError, match="no-fly"):
        drone.fly_to(110, 40)
    path = drone.path((10, 40), (110, 40))
    assert len(path) > 1 and 100 < drone.distance((10, 40), (110, 40)) < 130
    for x, y in path:
        drone.fly_to(x, y)
    assert (drone.x, drone.y) == (110, 40)
    assert drone.return_cost(110, 40, 0) == pytest.approx(drone.distance((110, 40), (10, 40)) / drone.spec.speed_mps)


def test_there_is_no_way_into_a_no_fly_zone():
    drone = SimulatedDrone(blank_scene(gsd=0.04), home=(10.0, 40.0), no_fly=(ZONE,))
    assert (
        drone.banned(60, 40)
        and drone.path((10, 40), (60, 40)) is None
        and math.isinf(drone.distance((10, 40), (60, 40)))
    )
    assert not drone.banned(40, 20) and drone.path((40, 20), (80, 20)) == [(80, 20)]  # along the edge is fine
    with pytest.raises(ValueError, match="no-fly"):
        SimulatedDrone(blank_scene(gsd=0.04), home=(60.0, 40.0), no_fly=(ZONE,))
