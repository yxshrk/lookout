"""One complete flight: it puts the parts together, records everything that happens, and ends with the debrief.

The record is a list of timed events (events.py) and the photos. The live page, the replay and the experiments read
nothing else, so a live flight and a recorded one look the same.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import subprocess
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import events, models
from .agent.loop import fly_mission
from .agent.mission_control import MissionControl
from .drone.onboard import Onboard
from .missions.scenarios import Scenario, in_records
from .missions.scoring import score_reports
from .paths import MODELS, ROOT
from .pictures import jpeg, painted
from .simulator.drone import SimulatedDrone

log = logging.getLogger("lookout")
QUIET_S = 15  # with no news for this long, whoever follows the flight is told that it is still going


class Flight:
    """One mission and everything that has happened in it so far."""

    def __init__(self, scenario: Scenario, chosen: dict[str, dict], rate: float) -> None:
        """`chosen` holds the settings of one model for each role in models.toml."""
        self.scenario = scenario
        self.events: list[dict] = []
        self.photos: dict[str, bytes] = {}  # file name -> picture
        self.over = False
        self._drawn = ""
        self._more = asyncio.Event()
        self.typed: dict[int, tuple[str, int]] = {}  # reports marked as a rescue on the page -> of whom, and how many
        scene = scenario.scene
        self.drone = SimulatedDrone(scene, scenario.spec, scenario.camera, scenario.home, scenario.no_fly)
        self.onboard = Onboard(
            self.drone,
            models.low(chosen["low"], scene, scenario.seed),
            scenario.rules,
            self.emit,
            models.high(chosen["high"]),
            missing=scenario.missing,
            judge=models.judge(chosen["judge"]),
            confirms=self.rescued,  # the ground team knows whom it has rescued
        )
        self.commander = models.commander(chosen["commander"], scenario.key)
        self.control = MissionControl(
            self.onboard, scenario.intel(), rate, answer_s=self.commander.answer_s if self.commander else None
        )
        self.emit(
            events.Start(
                code=code_version(),
                title=scenario.title,
                brief=scenario.brief,
                area=(scene.width_m, scene.height_m),
                home=scenario.home,
                battery=scenario.spec.battery_s,
                reserve=self.drone.spec.reserve_s,
                models={role: chosen[role]["label"] for role in models.ROLES},
                no_fly=scenario.no_fly,
                satellite=scenario.satellite_date if scenario.satellite is not None else None,
                credit=scenario.credit,
                places=[{"name": p.name, "box": (p.x0, p.y0, p.x1, p.y1)} for p in scenario.places],
            )
        )
        if scenario.satellite is not None:
            self.onboard.study(scenario.satellite)
        self._draw_map()

    def emit(self, event: events.Event) -> None:
        """Record what happened, and wake up whoever is watching."""
        if isinstance(event, events.Photo):
            self._keep_pictures(event)
        if isinstance(event, events.Decision):
            event = replace(event, search=self._targets(), missing=self._missing())
        self.events.append({"kind": event.kind, "t": round(self.drone.t, 2), **rounded(event.data())})
        self._more.set()
        self._more = asyncio.Event()
        if isinstance(event, (events.Decision, events.Rescue, events.Task, events.TaskDone)):
            self._draw_map()

    def _keep_pictures(self, photo: events.Photo) -> None:
        self.photos[f"{photo.id:03d}.jpg"] = jpeg(self.onboard.photos[photo.id].image, 78)
        if photo.why == "wide":
            self.photos[f"{photo.id:03d}-cover.png"] = painted(self.onboard.covers[photo.id])

    def _targets(self) -> list[events.SearchTarget]:
        """What the search rests on now, for the map."""
        box, part_box = self.onboard.search.places.box, self.onboard.search.places.part_box
        return [
            {
                "person": t.person,
                "place": t.place,
                "strength": t.strength,
                "box": box(t.place),
                **({"part": t.part, "part_box": part_box(t.place, t.part)} if t.part else {}),
            }
            for t in self.onboard.search.case.targets
        ]

    def _missing(self) -> list[events.MissingGroup]:
        return [{"person": name, "how_many": how_many} for name, how_many in self.missing().items()]

    def _draw_map(self) -> None:
        """Where the drone now expects people, as rows of 0 to 255, if that has changed."""
        grid = (np.sqrt(self.onboard.search.map.left()) * 255).astype(np.uint8)
        rows = base64.b64encode(grid.tobytes()).decode()
        if rows != self._drawn:
            self._drawn = rows
            self.emit(events.Expect(columns=grid.shape[1], rows=rows))

    # ----------------------------------------------------------- what people on the ground can ask and do

    def missing(self) -> dict[str, int]:
        """Everybody the agent has named who is still missing, and how many each name stands for."""
        return {p.name: p.how_many for p in self.onboard.search.case.people if p.status == "missing"}

    def recall(self) -> None:
        self.onboard.go_home("called back by the team")

    def set_rate(self, rate: float) -> None:
        """How many seconds of the mission pass in one real second."""
        self.control.clock.set_rate(rate)

    def report(self, text: str, rescued: tuple[str, int] | None = None) -> None:
        """Someone on the ground sends in a report, and says if it is a rescue: of whom, and how many. That needs no
        reading, so code takes it in, whoever is in command. A rescue in the mission's own reports is not marked: there
        it is the commander's job to work out who was rescued."""
        number = self.control.add_report("You", text)
        if rescued:
            self.typed[number] = rescued
            if self.onboard.rescue(number, *rescued):
                self.emit(events.Rescue(*rescued, source=str(number), search=self._targets(), missing=self._missing()))

    def rescued(self, report: int, person: str, how_many: int) -> bool:
        """What the ground team's records say. One typed on the page was marked with a name from the agent's own list,
        so it is about exactly that person or group, and not about another whose name holds the same words."""
        if report in self.typed:
            who, size = self.typed[report]
            return how_many <= size and person.strip().lower() == who.lower()
        return in_records(self.scenario.rescues, report, person, how_many)

    # ----------------------------------------------------------- the flight, and who follows it

    async def run(self) -> None:
        try:
            await fly_mission(self.control, self.commander, self.emit)
        except Exception as error:
            log.exception("the mission went wrong")
            only_the_agent = self.drone.landed and any(e["kind"] == "agent_lost" for e in self.events)
            if not only_the_agent:
                self.emit(events.Crashed(f"{type(error).__name__}: {error}"))
        try:
            self.debrief()
        except Exception:  # the flight is over either way: nobody should be left waiting for it
            log.exception("the debrief went wrong")
        self.end()

    def debrief(self) -> None:
        """Only now, with the flight over, is the truth shown."""
        people, reports, leads = self.scenario.scene.persons, self.onboard.reported(), self.onboard.leads.reported()
        # wide photos are not for people
        low = [f for i, f in self.onboard.photos.items() if i not in self.onboard.covers]
        score = score_reports(reports, people, bystanders=self.scenario.bystanders)
        found = {person: reports[report].t for report, person in score.matches}
        nearest = [
            round(min(math.dist((r.x, r.y), (p.x, p.y)) for r in reports), 1) if reports else None for p in people
        ]
        right = {report for report, _ in score.matches} | set(score.bystanders)
        self.emit(
            events.Debrief(
                found=score.found,
                total=score.total,
                false_alarms=score.false_alarms,
                bystanders=len(score.bystanders),
                wrong=[lead.id for i, lead in enumerate(leads) if i not in right],
                photos=len(self.onboard.photos),
                distance=self.drone.distance_m,
                people=[
                    {
                        "x": p.x,
                        "y": p.y,
                        "found": i in found,
                        "at": found.get(i),
                        "photographed": any(f.contains(p.x, p.y) for f in low),
                        "nearest_m": nearest[i],
                        "mentioned": i >= len(self.scenario.mentioned) or self.scenario.mentioned[i],
                    }
                    for i, p in enumerate(people)
                ],
                reports=len(reports),
                safe_calls=list(self.onboard.search.case.roster.safe_calls),
                answered_by={
                    "commander": self.commander.answered_by if self.commander else [],
                    "judge": self.onboard.second_looks.answered_by,
                },
            )
        )

    async def follow(self) -> AsyncIterator[dict | None]:
        """Every event so far, then each new one as it happens, until the flight is over. None if nothing has happened
        for a while."""
        sent = 0
        while True:
            more = self._more
            while sent < len(self.events):
                yield self.events[sent]
                sent += 1
            if self.over:
                return
            try:
                await asyncio.wait_for(more.wait(), QUIET_S)
            except TimeoutError:
                yield None

    def end(self) -> None:
        """Nothing more will come: whoever is watching can stop waiting."""
        self.over = True
        self._more.set()

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "events.json").write_text(json.dumps(self.events))
        for name, data in self.photos.items():
            (folder / name).write_bytes(data)


def code_version() -> dict:
    """What this flight ran on: the commit, whether tracked files had changed since, and a fingerprint of the code and
    models.toml as they are, so two flights can be shown to have run the same."""
    files = sorted((ROOT / "src" / "lookout").rglob("*.py")) + [MODELS]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files if f.exists())).hexdigest()[:16]

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "changed": bool(git("status", "--porcelain", "--untracked-files=no")),
        "code": digest,
    }


def rounded(value):
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return value
