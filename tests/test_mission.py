import json

import pytest
from PIL import Image

from conftest import blank_scene
from lookout.drone.strategies import Report, Sweep, lawnmower
from lookout.simulator.mission import aggregate, benchmark, coverage, run_mission
from lookout.simulator.scene import Target, generate_scene, load_voc_scene, mosaic
from lookout.simulator.scoring import score_reports
from lookout.simulator.sim import DroneSpec
from lookout.vision.detect import SimulatedDetector


def report(x, y):
    return Report(x, y, 0.9, 0.0, 0)


def test_scoring_matches_one_to_one():
    people = [Target(10, 10, 1, 1), Target(50, 50, 1, 1)]
    reports = [report(11, 10), report(10, 12), report(80, 80)]  # two near the first person
    s = score_reports(reports, people, radius_m=5)
    assert (s.found, s.false_alarms) == (1, 2)
    assert s.matches == [(0, 0)]  # the closer report wins
    assert s.recall == 0.5 and s.precision == pytest.approx(1 / 3)


def test_scoring_radius():
    people = [Target(0, 0, 1, 1)]
    assert score_reports([report(4.9, 0)], people, 5).found == 1
    assert score_reports([report(5.1, 0)], people, 5).found == 0


def test_people_who_were_there_anyway_are_neither_found_nor_false():
    people = [Target(0, 0, 1, 1)]
    s = score_reports([report(1, 0), report(50, 1), report(90, 0)], people, bystanders=[(50, 0), (200, 0)])
    assert (s.found, s.false_alarms, s.bystanders) == (1, 1, [1])
    # somebody missing right beside a passer-by still counts as found
    s = score_reports([report(53, 0)], people, bystanders=[(50, 0)])
    assert (s.false_alarms, s.bystanders) == (1, []), "three metres from a passer-by is not the passer-by"

    s = score_reports([report(1, 0)], people, bystanders=[(1, 0)])
    assert (s.found, s.false_alarms, s.bystanders) == (1, 0, [])


def test_lawnmower_covers_every_point():
    pts = lawnmower(120, 90, (40, 30), overlap=0.2)
    for gx in range(0, 121, 3):
        for gy in range(0, 91, 3):
            assert any(abs(gx - x) <= 20 and abs(gy - y) <= 15 for x, y in pts)
    # rows alternate direction
    assert pts[0][0] < pts[1][0]


def perfect(scene, seed=0):
    return SimulatedDetector(scene, seed, size50_px=0.1, slope_px=0.01, clutter_per_frame=0, decoy_rate=0)


def test_sweep_with_perfect_detector_finds_everyone(scene):
    result = run_mission(scene, Sweep(altitude=40), perfect(scene))
    assert result.score.found == 2 and result.score.false_alarms == 0
    assert result.coverage == pytest.approx(1.0)
    assert result.events[-1]["type"] == "landed"


def test_overlapping_photos_do_not_double_report(scene):
    result = run_mission(scene, Sweep(altitude=40, overlap=0.6), perfect(scene))
    assert max(r.hits for r in result.reports) > 1  # seen in several photos...
    assert len(result.reports) == 2  # ...but reported once each


def test_short_battery_stops_early_and_lands_with_reserve(scene):
    spec = DroneSpec(battery_s=90)
    result = run_mission(scene, Sweep(altitude=30), perfect(scene), spec=spec)
    assert result.coverage < 1.0
    assert result.battery_used_s <= spec.battery_s - spec.reserve_s + 1e-9


def test_same_seed_same_result():
    s = generate_scene(3, width_m=150, height_m=100)
    a = run_mission(s, Sweep(), SimulatedDetector(s, seed=7)).to_dict()
    b = run_mission(s, Sweep(), SimulatedDetector(s, seed=7)).to_dict()
    assert json.dumps(a) == json.dumps(b)


def test_synthetic_scene_is_consistent():
    s = generate_scene(1, width_m=150, height_m=100, gsd=0.05)
    assert s.image.shape == (2000, 3000, 3)
    assert 1 <= len(s.persons) <= 4
    for p in s.persons:
        assert 0 <= p.x <= s.width_m and 0 <= p.y <= s.height_m
        assert 0.3 < p.size < 2.0


def test_coverage_counts_photographed_area():
    s = blank_scene(width_m=100, height_m=100)
    events = [{"type": "capture", "x": 25, "y": 50, "width_m": 50, "height_m": 100}]
    assert coverage(s, events) == pytest.approx(0.5)


def test_benchmark_aggregates_per_strategy(scene):
    results = benchmark([scene, scene], [Sweep(altitude=40), Sweep(altitude=80)], perfect)
    rows = aggregate(results)
    assert [r["strategy"] for r in rows] == ["sweep@40m", "sweep@80m"]
    assert rows[0]["missions"] == 2 and rows[0]["people"] == 4


VOC = """<annotation>
  <object><name>human</name><bndbox><xmin>100</xmin><ymin>40</ymin><xmax>120</xmax><ymax>80</ymax></bndbox></object>
  <object><name>human</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>20</ymax></bndbox></object>
</annotation>"""


def test_voc_loader_and_mosaic(tmp_path):
    Image.new("RGB", (200, 100), (50, 90, 50)).save(tmp_path / "a.jpg")
    (tmp_path / "a.xml").write_text(VOC)
    s = load_voc_scene(tmp_path / "a.jpg", tmp_path / "a.xml", gsd=0.02)
    assert s.width_m == pytest.approx(4.0)
    assert (s.persons[0].x, s.persons[0].y) == pytest.approx((2.2, 1.2))
    assert (s.persons[0].w, s.persons[0].h) == pytest.approx((0.4, 0.8))

    m = mosaic([s, s, s], cols=2)
    assert m.image.shape == (200, 400, 3)
    assert len(m.persons) == 6
    assert (m.persons[2].x, m.persons[4].y) == pytest.approx((2.2 + 4.0, 1.2 + 2.0))


def test_stubborn_detector_repeats_its_mistakes():
    """Same altitude, different photos: each person and rock is seen every time or never, at one score."""
    from lookout.simulator.sim import Drone
    from lookout.vision.detect import StubbornDetector

    people = [Target(40 + 4 * i, 40, 1.0, 0.5) for i in range(8)]
    rocks = [Target(40 + 4 * i, 50, 1.0, 0.8) for i in range(8)]
    scene = blank_scene(persons=people, decoys=rocks)
    detector = StubbornDetector(scene, seed=2, clutter_per_frame=0)
    drone = Drone(scene)
    drone.set_altitude(50)
    drone.fly_to(54, 45)
    photos = [sorted(round(d.score, 6) for d in detector.detect(drone.capture())) for _ in range(5)]
    assert 0 < len(photos[0]) < 16 and all(p == photos[0] for p in photos)
    assert len(scene.persons) == 8 and detector.scene is scene  # left as it was found
