"""The mission files in the repository."""

import json
import math
from pathlib import Path

import pytest

from lookout.scenarios import available, load
from lookout.sim import Drone

ROOT = Path(__file__).parent.parent
FILES = sorted((ROOT / "missions").glob("*.json"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_mission_files_are_complete_and_consistent(path):
    mission = json.loads(path.read_text())
    chart = json.loads((ROOT / "missions" / "maps" / f"{mission['map']}.json").read_text())
    assert mission["title"] and mission["brief"] and mission["people"]
    times = [r["t"] for r in mission["reports"]]
    assert times == sorted(times) and times[0] == 0
    assert all(p["pose"] in ("lying", "sitting", "standing") for p in mission["people"])
    assert len({place["name"] for place in chart["places"]}) == len(chart["places"])
    for x0, y0, x1, y1 in [*(place["box"] for place in chart["places"]), *chart.get("no_fly", ())]:
        assert x0 < x1 and y0 < y1


@pytest.mark.parametrize("name", available(ROOT / "missions"))
def test_loading_a_mission_puts_everyone_on_real_ground_the_drone_can_reach(name):
    chart = json.loads((ROOT / "missions/maps" / f"{json.loads((ROOT / f'missions/{name}.json').read_text())['map']}.json").read_text())
    if not all((ROOT / chart[k]).exists() for k in ("image", "satellite") if k in chart):
        pytest.skip("the map has not been downloaded")
    pytest.importorskip("tifffile")
    s = load(name, ROOT / "missions")
    drone = Drone(s.scene, s.spec, s.camera, s.home, s.no_fly)
    grid = s.scene.valid
    assert len(s.scene.decoys) >= 5 and s.documents and s.intel().reports == []
    for person in s.scene.persons:
        assert grid[int(person.y / s.scene.height_m * grid.shape[0]), int(person.x / s.scene.width_m * grid.shape[1])]
        assert 2 * drone.return_cost(person.x, person.y, 40) < s.spec.battery_s - s.spec.reserve_s


def test_an_unknown_mission_is_refused():
    with pytest.raises(ValueError, match="no mission"):
        load("../../etc/passwd", ROOT / "missions")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_nobody_is_hidden_right_beside_a_real_passer_by(path):
    """Otherwise a report of one could not be told from a report of the other."""
    mission = json.loads(path.read_text())
    chart = json.loads((ROOT / "missions/maps" / f"{mission['map']}.json").read_text())
    for spot in chart.get("bystanders", ()):
        assert all(math.dist((p["x"], p["y"]), spot) > 10 for p in mission["people"])
