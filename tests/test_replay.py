"""Recorded flights as a page of plain files."""

import json

import numpy as np
import pytest
from conftest import blank_scene
from PIL import Image

pytest.importorskip("starlette")
pytest.importorskip("langgraph")
from lookout.missions import scenarios  # noqa: E402
from lookout.missions.scenarios import Scenario  # noqa: E402
from lookout.web import replay  # noqa: E402


@pytest.fixture
def flight(tmp_path, monkeypatch):
    scenario = Scenario(
        "test",
        "Test",
        blank_scene(400, 300, gsd=0.1),
        (10.0, 10.0),
        (),
        "Find them.",
        (),
        (),
        None,
        "nobody",
        satellite=np.full((150, 200, 3), 90, np.uint8),
        satellite_date="May",
    )
    monkeypatch.setattr(scenarios, "load", lambda name, folder=None: scenario if name == "test" else pytest.fail(name))
    folder = tmp_path / "saved/test-1222-101112"  # as run.py and the live page name it, with the date and time
    folder.mkdir(parents=True)
    (folder / "events.json").write_text(json.dumps([{"kind": "start", "t": 0, "text": '</script> \u2028 "quoted"'}]))
    Image.fromarray(np.zeros((96, 128, 3), np.uint8)).save(folder / "000.jpg")
    Image.fromarray(np.zeros((9, 12, 4), np.uint8)).save(folder / "000-cover.png")
    return replay.Recording("first", "The first", folder, "test", "What happens.", ((12, "Look here"),))


def test_the_page_has_every_file_it_asks_for(flight, tmp_path):
    out = tmp_path / "page"
    replay.build([flight], "Hello", out)
    page = (out / "index.html").read_text()
    assert page.index("replay.js") < page.index("story.js") < page.index("app.js")  # the stand-in has to be there first
    assert "Hello" in page
    for name in (
        "story.js",
        "map.js",
        "trace.js",
        "app.js",
        "style.css",
        "replay.js",
        "ground/map.jpg",
        "ground/satellite.jpg",
        "flights/first/000.jpg",
        "flights/first/000-cover.png",
    ):
        assert (out / name).stat().st_size
    # the page places its boxes by the photo's own pixels
    assert Image.open(out / "flights/first/000.jpg").size == (128, 96)


def test_the_events_reach_the_page_unchanged(flight, tmp_path):
    replay.build([flight], "", tmp_path / "page")
    text = (tmp_path / "page/flights/first/events.js").read_text()
    name, events = json.loads("[" + text.removeprefix("recorded(").removesuffix(");\n") + "]")
    assert name == "first" and events == json.loads((flight.events / "events.json").read_text())
    listed = (tmp_path / "page/replay.js").read_text().split("const recordings = ", 1)[1].split(";\n", 1)[0]
    assert json.loads(listed) == [
        {"name": "first", "title": "The first", "note": "What happens.", "moments": [[12, "Look here"]]}
    ]


def test_a_changed_live_page_is_noticed(flight, tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<html></html>")
    monkeypatch.setattr(replay, "WEB", web)
    with pytest.raises(ValueError, match="index.html has changed"):
        replay.build([flight], "", tmp_path / "page")
