"""Missions written as files: a map, a brief, field reports and where the people really are.

A mission file lives in `missions/` next to the maps and the guidance notes.
The people's positions are used to put figures on the ground and to score the
mission afterwards. The agent never gets them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..agent.intel import Document, FieldReport, Intel, Place, words
from ..aircraft import Camera, DroneSpec
from ..drone.rules import Rules
from ..geometry import Box
from ..paths import MISSIONS
from ..simulator.bigmap import TiledGround, satellite_view
from ..simulator.figures import Light
from ..simulator.people import place_people_at
from ..simulator.scene import Scene, load_orthophoto

GROUND_GSD = 0.035  # metres per pixel a small map is flown at: sharp enough to go down to 16 m
SATELLITE_PX = 2600  # width the satellite picture is cut out at, about 0.8 m per pixel
_LISTED = re.compile(r"\band\b|[,&+/]")  # what stands between the people of a list
_DETAILS = re.compile(r"\b(?:of|from|in|on|at|near|by|with|who)\b")  # what only describes them comes after one of these


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    scene: Scene
    home: tuple[float, float]
    places: tuple[Place, ...]
    brief: str
    reports: tuple[FieldReport, ...]
    documents: tuple[Document, ...]
    spec: DroneSpec
    credit: str
    seed: int = 0
    missing: int = 1  # how many the brief says are missing
    no_fly: tuple[Box, ...] = ()
    camera: Camera = Camera()
    rules: Rules = Rules()
    bystanders: tuple[tuple[float, float], ...] = ()  # real people who were there when the map was photographed
    satellite: np.ndarray | None = None  # the same ground from space, taken before the flight
    satellite_date: str = ""
    # report -> whom it tells were rescued, and how many
    rescues: dict[int, tuple[str, int]] = field(default_factory=dict)
    # what a perfect reader changes on each report (0 is the brief); only the perfect reader and scoring use it
    key: dict | None = None
    mentioned: tuple[bool, ...] = ()  # per person: whether a report or the brief says where they really are

    def intel(self) -> Intel:
        """A fresh copy for one flight, since reports move from scheduled to delivered."""
        return Intel(self.brief, list(self.places), list(self.documents), list(self.reports))


def available(folder: Path = MISSIONS) -> dict[str, str]:
    """Mission names and titles."""
    return {path.stem: json.loads(path.read_text())["title"] for path in sorted(folder.glob("*.json"))}


def load(name: str, folder: Path = MISSIONS) -> Scenario:
    if name not in available(folder):
        raise ValueError(f"there is no mission {name!r}; choose from {', '.join(available(folder))}")
    data = json.loads((folder / f"{name}.json").read_text())
    # a set of missions in a folder of its own shares the maps
    base = folder if (folder / "maps").is_dir() else folder.parent
    chart = json.loads((base / "maps" / f"{data['map']}.json").read_text())
    root = base.resolve().parent
    ground = bare_ground(root / chart["image"], chart.get("gsd"))
    people = [(p["x"], p["y"], p["pose"], p.get("wearing"), p.get("height")) for p in data["people"]]
    return Scenario(
        name=name,
        title=data["title"],
        scene=place_people_at(ground, people, data["decoys"], data["seed"], light=Light(**chart.get("light", {}))),
        home=tuple(chart["home"]),
        places=tuple(Place(p["name"], *p["box"], p["about"]) for p in chart["places"]),
        brief=data["brief"],
        reports=tuple(FieldReport(i, r["t"], r["source"], r["text"]) for i, r in enumerate(data["reports"], 1)),
        documents=tuple(
            Document(p.read_text().splitlines()[0].lstrip("# "), p.read_text().split("\n", 1)[1])
            for p in sorted((base / "guidance").glob("*.md"))
        ),
        spec=DroneSpec(battery_s=data.get("battery_s", 600.0), **chart.get("drone", {})),
        credit=chart["credit"],
        seed=data["seed"],
        missing=data.get("missing", len(people)),
        no_fly=tuple(tuple(box) for box in chart.get("no_fly", ())),
        bystanders=tuple(tuple(spot) for spot in chart.get("bystanders", ())),
        camera=Camera(**chart.get("camera", {})),
        rules=Rules(**{k: tuple(v) if isinstance(v, list) else v for k, v in chart.get("rules", {}).items()}),
        satellite=_satellite(root / chart["satellite"], root / chart["image"]) if "satellite" in chart else None,
        satellite_date=chart.get("satellite_date", ""),
        rescues=rescue_records(data),
        key={0: data["brief_key"], **{i: r["key"] for i, r in enumerate(data["reports"], 1)}}
        if "brief_key" in data
        else None,
        mentioned=tuple(p.get("mentioned", True) for p in data["people"]),
    )


def rescue_records(mission: dict) -> dict[int, tuple[str, int]]:
    """Report number -> whom it tells were rescued and how many they are, from the mission file or its answer key."""
    out = {}
    for i, r in enumerate(mission["reports"], 1):
        if isinstance(r.get("rescue"), dict):
            out[i] = r["rescue"]["person"], r["rescue"]["how_many"]
        elif r.get("rescue"):
            who = next(p["person"] for p in r["key"]["people"] if p["status"] == "safe")
            out[i] = who, next(p["how_many"] for p in mission["brief_key"]["people"] if p["person"] == who)
    return out


def in_records(records: dict[int, tuple[str, int]], report: int, person: str, how_many: int) -> bool:
    """Whether the ground team's records show these very people rescued in this report. The agent picks its own names,
    so "the old couple" is the team's "couple". A name that lacks the team's words is somebody else, and so is one that
    speaks of anybody more, such as "the couple's nurse". A rescue of three does not close a case of five."""
    who, size = records.get(report, ("", 0))
    recorded = set(words(who))
    return how_many <= size and bool(recorded) and recorded <= set(words(person)) and _people_in(person) <= recorded


def _people_in(name: str) -> set[str]:
    """The word for each person or group a name speaks of, which in English comes last and before any "of" or "from":
    "brothers' father" is a father, "old couple on the roof" a couple, "mother and son" a mother and a son."""
    each = [words(_DETAILS.split(part)[0]) for part in _LISTED.split(name.lower())]
    return {found[-1] for found in each if found}


@lru_cache(maxsize=1)
def bare_ground(path: Path, gsd: float | None) -> Scene:
    """The map without people. One that knows its own scale is read piece by piece, since it can be far too big to
    load."""
    if gsd is None:
        ground = TiledGround(path)
        return Scene(path.stem, ground, ground.gsd, [], valid=ground.valid(2000))
    return load_orthophoto(path, gsd, GROUND_GSD)


@lru_cache(maxsize=1)
def _satellite(path: Path, ground: Path) -> np.ndarray:
    return satellite_view(path, TiledGround(ground), SATELLITE_PX)
