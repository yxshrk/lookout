"""The dry flights behind docs/design-log.md, section 23: how photographed ground and the chance of being spotted are
counted."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from conftest import blank_scene

from lookout.agent.intel import Place
from lookout.aircraft import DroneSpec
from lookout.missions.scenarios import Scenario
from lookout.vision.sight import Sight

ROOT = Path(__file__).resolve().parents[1]
SIGHT = Sight(((0.036, 0.35), (0.049, 0.17), (0.066, 0.15)))


@pytest.fixture
def fly(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(ROOT)
    return importlib.import_module("experiments.coverage.fly")


@pytest.fixture
def score(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(ROOT)
    return importlib.import_module("experiments.coverage.score")


def test_ground_in_two_photos_counts_once_at_its_sharpest(fly):
    photos = [(50, 50, 40, 20, 0.066), (60, 50, 40, 20, 0.036)]
    assert fly.ground_shown(photos, 200, 100) == {"3.6": pytest.approx(800 / 1e6), "6.6": pytest.approx(200 / 1e6)}


def test_a_photo_over_the_edge_counts_only_what_is_on_the_map(fly):
    assert fly.ground_shown([(0, 0, 40, 20, 0.036)], 200, 100) == {"3.6": pytest.approx(200 / 1e6)}


def test_the_chance_of_being_spotted_follows_the_best_photo_and_grows_a_little_with_more(fly):
    near, far = (50, 50, 46, 35, 0.036), (50, 50, 84, 63, 0.066)
    assert fly.spotted(500, 500, [near], SIGHT) == 0
    assert fly.spotted(50, 50, [near], SIGHT) == pytest.approx(0.35)
    assert fly.spotted(50, 50, [far], SIGHT) == pytest.approx(0.15)
    assert fly.spotted(50, 50, [near, near], SIGHT) == pytest.approx(0.35 * 1.25)


@pytest.mark.parametrize("name", ["medium", "large"])
def test_a_bigger_camera_shows_the_same_detail_from_higher_up(fly, name):
    from lookout.aircraft import Camera

    today, setup = Camera(width_px=1280, height_px=960), fly.SETUPS[name]
    camera, lowest = Camera(**setup["camera"]), setup["rules"]["search_altitudes_m"][0]
    assert camera.gsd(lowest) == pytest.approx(today.gsd(33), rel=0.01)
    assert max(setup["rules"]["search_altitudes_m"]) <= 120


def test_the_mark_needs_all_three(score, monkeypatch):
    def flight(setup, commander, anywhere, chance, km2):
        return {
            "setup": setup,
            "commander": commander,
            "mission": 1,
            "photos": 1,
            "km2": {"3.6": km2},
            "map_km2": 1.0,
            "elsewhere_shown": anywhere,
            "elsewhere_spotted": anywhere,
            "people": [{"mentioned": True, "chance": chance}, {"mentioned": False, "chance": 0}],
        }

    flights = [
        flight(s, c, *v)
        for c in ("rules", "perfect")
        for s, v in {
            "today": (0.1, 0.3, 0.1),
            "good": (0.3, 0.4, 0.11),
            "noisy": (0.3, 0.4, 0.9),
            "blind": (0.3, 0.2, 0.1),
        }.items()
    ]
    lines = {
        line.split()[0]: line.split()[-3:]
        for line in reversed(score.report(flights).split("Against today")[0].splitlines())
        if line.split() and line.split()[0] in ("good", "noisy", "blind")
    }
    assert lines == {"good": ["yes", "yes", "yes"], "noisy": ["yes", "yes", "no"], "blind": ["yes", "no", "yes"]}


def test_nobody_unreported_is_in_a_place_a_report_speaks_of(fly):
    """The rule spoken_of() rests on, checked on missions made by the generator."""
    import json

    # the seven already flown; the others stay unread
    for path in sorted((ROOT / "missions/heldout").glob("*.json"))[:7]:
        mission = json.loads(path.read_text())
        silent = {p["about"].split(" at ", 1)[1].rsplit(" (", 1)[0] for p in mission["people"] if not p["mentioned"]}
        assert not silent & fly.spoken_of(mission)


def test_a_false_alarm_counts_by_the_ground_it_lies_on_and_not_by_the_photo_that_showed_it_first(monkeypatch):
    monkeypatch.syspath_prepend(ROOT)
    count = importlib.import_module("experiments.coverage.alarms").count

    def photo(x, altitude, why="own", w=46, h=34):
        return {"kind": "photo", "x": x, "y": 50, "w": w, "h": h, "altitude": altitude, "why": why}

    events = [
        photo(200, 60, w=84, h=62),
        {"kind": "lead", "id": 0, "x": 200, "y": 50},
        photo(200, 33),
        photo(500, 60, w=84, h=62),
        {"kind": "lead", "id": 1, "x": 500, "y": 50},
        photo(500, 33, "check"),
        {"kind": "lead", "id": 1, "x": 501, "y": 50},
        {"kind": "debrief", "wrong": [0, 1]},
    ]
    alarms, ground = count(events)
    assert alarms == {"sharp": 1, "blurred": 1}  # a closer look at a spot does not make its ground sharp
    assert ground["sharp"] == pytest.approx(46 * 34 / 1e6, rel=0.05)
    assert ground["blurred"] == pytest.approx((2 * 84 * 62 - 46 * 34) / 1e6, rel=0.05)


def test_a_dry_flight_keeps_no_pictures(fly, monkeypatch):
    """It swaps out four parts of the flight by name. If one has moved, a dry flight would quietly draw every photo."""
    pytest.importorskip("langgraph")
    for part, name in (
        (fly.models, "low"),
        (fly.models, "high"),
        (fly.code, "jpeg"),
        (fly.code, "painted"),
        (fly.simulated, "render_view"),
    ):
        monkeypatch.setattr(part, name, getattr(part, name))  # so that they are put back afterwards
    scenario = Scenario(
        "test",
        "Test",
        blank_scene(600, 400, gsd=0.1),
        (10.0, 10.0),
        (Place("barn", 450, 250, 500, 300),),
        "Find them at the barn.",
        (),
        (),
        DroneSpec(battery_s=200),
        "nobody",
        satellite=np.full((200, 300, 3), 90, np.uint8),
        satellite_date="May",
    )
    monkeypatch.setattr(fly, "load", lambda mission, folder: scenario)
    flight = fly.dry("test", None, "rules", {})
    assert flight.photos and set(flight.photos.values()) == {b""}
    assert fly.low_photos(flight) and not any(frame.image.any() for frame in flight.onboard.photos.values())
