"""Everything that happens on the drone itself, with nobody steering.

The drone looks at the ground in two ways. It flies long hops high up, and on
arrival takes one wide photo, which the high-altitude model (vision/scout.py) turns
into what covers the ground: water, buildings, trees, dry ground. Then it goes
down, and the low-altitude model (vision/detect.py) looks for people in each photo. A
fixed rule acts on the result: ignore a low score, report a high one, and take
a closer look at anything in between, unless the photo was already taken from
as low as closer looks go. The safety rules keep enough battery to get home.
With a judge set (vision/judge.py), spots the detector was unsure of are cut out and
sent for a second look; the drone does not wait for the verdict.

None of this waits for the agent. The agent (agent/loop.py) reads the reports and
writes who is missing and where they might be (search/casefile.py). That changes the
map, and the drone keeps making whichever visit the map says is worth most
(choose.py). The agent cannot fly it. With no agent at all the drone searches
by the ground alone, and then flies home.

A person the detector sees is a sighting, not a find: most people it sees are
not the missing. Every sighting goes to the rescue team, and code works out how
likely each one is to be one of the people the search is for.

`step()` advances the mission by one small action, so whoever runs it decides
how fast time passes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .. import events
from ..aircraft import Drone, Frame, GuardrailError
from ..geometry import Box, Point, around, centre, distance_to, overlap
from ..search.answer import Answer
from ..search.roster import nobody_confirms
from ..search.search import Search
from ..vision.detect import Detector
from ..vision.judge import Judge
from ..vision.scout import CLASSES, UNKNOWN, Scout
from .choose import Chooser, Visit
from .leads import Lead, Leads, Seen
from .news import EndedVisit, ReportedPerson, SeenPerson, Unread
from .pilot import Pilot, Stop
from .rules import Rules
from .second_look import SecondLooks

# one sighting of somebody else in this many photos, until a place shows otherwise (0.2 a photo, measured)
OTHERS_IN = 5
WORTH_A_STEP = 0.25  # a sighting this likely to be one of the missing is put to the agent at once


@dataclass
class Task:
    """What the drone is working through: the photos of one visit."""

    name: str  # in words
    altitude: float
    spots: list[Point]
    photos: int = 0
    taken: int = 0


class Onboard:
    def __init__(
        self,
        drone: Drone,
        detector: Detector,
        rules: Rules = Rules(),
        emit: events.Emit = events.silent,
        scout: Scout | None = None,
        missing: float = 1.0,
        judge: Judge | None = None,
        confirms: Callable[[int, str, int], bool] = nobody_confirms,
    ) -> None:
        """Without a `scout` the drone never flies high and never takes wide photos. With a `judge`, spots the detector
        scored between the judge's floor and its own cut-off get a second look. `confirms` is the ground team's word on
        a rescue (search/roster.py)."""
        self.drone, self.detector, self.rules, self.scout, self.emit = drone, detector, rules, scout, emit
        self.second_looks = SecondLooks(judge)

        self.search = Search(
            *drone.area,
            drone.ground,
            missing,
            judge.sight if judge else detector.sight,
            judge.others_in if judge else OTHERS_IN,
            confirms,
        )
        self.pilot = Pilot(drone, rules, high=scout is not None)
        self.choose = Chooser(self.pilot, self.search.map, self.search.places)
        self.leads = Leads(rules, self.pilot.allowed(rules.look_altitudes_m[0]), self._lead_changed)
        self.unread = Unread()

        self.photos: dict[int, Frame] = {}
        self.covers: dict[int, np.ndarray] = {}  # what the high-altitude model made of each wide photo
        self.wide_at: list[tuple[Box, float]] = []  # ground shown by wide photos, and when
        self.task: Task | None = None
        self.homeward: str | None = None  # why the drone is flying home
        self._stop: Stop | None = None  # where it is flying now
        self.search.sync()

    def study(self, picture: np.ndarray) -> None:
        """Before take-off: let the high-altitude model read a satellite picture of the whole area."""
        if self.scout:
            w, h = self.drone.area
            self.search.map.add_cover(w / 2, h / 2, w, h, self.scout.analyse(picture, w / picture.shape[1]))

    # ----------------------------------------------------------- what others can ask of it

    def update(self, answer: Answer) -> list[str]:
        """Carry out one answer of the agent: people, targets, ground readings, places ruled out, reports taken
        back. Returns what was refused. The drone leaves its visit if the change has made another one worth more."""
        refused, changed = self.search.update(answer)
        if changed:
            self._rethink()
        return refused

    def rescue(self, report: int, person: str, how_many: int) -> bool:
        """Somebody on the ground says who was rescued, so the drone need not look for them any more. False if nobody
        of that name is missing."""
        rescued = self.search.rescue(report, person, how_many)
        if rescued:
            self._rethink()
        return rescued

    def sync(self) -> None:
        """The case file was changed from outside: bring the map in line with it, and the drone with the map."""
        self.search.sync()
        self._rethink()

    def go_home(self, reason: str) -> None:
        if not self.homeward and not self.drone.landed:
            self.homeward = reason
            self._drop_task()
            self._leave()
            self.emit(events.Homeward(reason))

    def reported(self) -> list[ReportedPerson]:
        """What the rescue team is told: everyone confirmed, and every sighting that could not be settled."""
        return [ReportedPerson(v.x, v.y, v.score, v.t, v.photo_id) for v in self.leads.reported()]

    @property
    def judging(self) -> bool:
        """A second look is still out."""
        return bool(self.second_looks.out)

    # ----------------------------------------------------------- one tick

    def step(self) -> None:
        self.collect()
        if self.drone.landed:
            return
        try:
            if not self.homeward:
                self._stop = self._stop or self._choose()
                if self._stop is None:
                    self.go_home(
                        "the battery left is only enough to get back"
                        if self._worth_more_battery()
                        else "nothing left worth searching"
                    )
            if self.homeward:
                self._fly_home()
            elif self.pilot.fly_toward(self._stop):
                self._pose()
            else:
                self._photograph(self._stop)
        except GuardrailError as refusal:  # should not happen; if it does, getting home matters most
            self.homeward = self.homeward or f"a safety limit was reached: {refusal}"
            self._land()

    def _fly_home(self) -> None:
        if self.pilot.fly_home():
            self._pose()
        else:
            self._land()

    def _land(self) -> None:
        self.drone.return_home()
        for lead in self.leads.open():
            self.leads.settle(lead, "unsure", "Never checked up close.")
        self._pose()
        self.second_looks.close()
        self._leave()
        self.emit(events.Landed(self.homeward))

    def _pose(self) -> None:
        d = self.drone
        why = "home" if self.homeward else self._stop.why if self._stop else "own"
        to_get_home = d.return_cost(d.x, d.y, d.altitude) + d.spec.reserve_s
        self.emit(events.Pose(d.x, d.y, d.altitude, d.battery, to_get_home, why))

    # ----------------------------------------------------------- deciding where to go

    def _choose(self) -> Stop | None:
        """What to photograph next: an open lead first, then the current task, then the visit worth most."""
        here = self.drone.x, self.drone.y
        for lead in sorted(self.leads.open(), key=lambda v: math.dist((v.x, v.y), here)):
            stop = self._closer_look(lead)
            if self.pilot.can_reach(stop):
                return stop
            self.leads.settle(lead, "unsure", "Could not go closer.")
        if self.task:
            stop = self._next_spot()
            if self.pilot.can_reach(stop):
                return stop
            self._finish("cut short to keep enough battery")
        best, rest = self.choose.best()
        return self._start(best, rest) if best else None

    def _closer_look(self, lead: Lead) -> Stop:
        look = len(lead.looks)
        x = min(max(lead.x + self.rules.look_shift_m * look, 0), self.drone.area[0])
        return Stop(x, lead.y, self.pilot.allowed(self.rules.look_altitudes_m[look]), "check")

    def _next_spot(self) -> Stop:
        return Stop(*self.task.spots[0], self.task.altitude, "own")

    def _start(self, visit: Visit, rest: list[Visit]) -> Stop:
        """Make this visit the task, and say where it begins. `rest` are the visits that lost to it."""
        self._leave(
            lambda place: distance_to(self.search.places.box(place), *centre(visit.box)) > self.rules.cruise_over_m
        )
        self.task = Task(self.choose.label(visit.name), visit.altitude, list(visit.route), photos=len(visit.route))
        self.emit(
            events.Task(
                name=self.task.name,
                box=visit.box,
                altitude=visit.altitude,
                photos=len(visit.route),
                finds=visit.finds,
                seconds=visit.seconds,
                others=[
                    {"name": self.choose.label(v.name), "finds": v.finds, "seconds": v.seconds}
                    for v in _elsewhere(visit, rest)
                ],
            )
        )
        if not visit.wide_first:
            return self._next_spot()
        x, y = centre(visit.box)
        if self.drone.banned(x, y):
            x, y = self.task.spots[0]
        return Stop(x, y, self.pilot.wide_m, "wide")

    def _finish(self, how: str) -> None:
        task, self.task = self.task, None
        self.emit(events.TaskDone(task.name, how, taken=task.taken, photos=task.photos))

    def _drop_task(self) -> None:
        self.task, self._stop = None, None

    def _rethink(self) -> None:
        """The map has changed, so the drone's last choice may no longer be the best one."""
        if self.task:
            self._drop_task()

    def _worth_more_battery(self) -> bool:
        """Whether there is still something to find for a drone that could stay longer."""
        chance = self.search.map.sight.chance(self.drone.camera.gsd(self.pilot.altitudes[0]))
        return float((self.search.map.weight * self.search.map.more(chance)).sum()) > 1e-3

    # ----------------------------------------------------------- looking

    def _photograph(self, stop: Stop) -> None:
        frame = self.drone.capture()
        self._stop = None
        self._pose()
        self.look(frame, stop.why)

    def look(self, frame: Frame, why: str) -> None:
        """Read a photo that has just been taken. `why` is what it was taken for, as in `Stop`."""
        self.photos[frame.index] = frame
        if why == "wide":
            self._look_wide(frame)
        else:
            self._look_for_people(frame, why)

    def _look_wide(self, frame: Frame) -> None:
        """Stage one, high up: what covers the ground, and so which part is worth going down to."""
        classes = self.scout.analyse(frame.image, frame.gsd)
        shown = self.search.map.on_map(frame.x, frame.y, frame.width_m, frame.height_m, classes.shape)
        classes = np.where(shown, classes, UNKNOWN).astype(np.uint8)
        self.covers[frame.index] = classes
        self.search.map.add_cover(frame.x, frame.y, frame.width_m, frame.height_m, classes)
        seen = around(frame.x, frame.y, frame.width_m, frame.height_m)
        self.choose.surveyed_from_high(seen)
        self.wide_at.append((seen, self.drone.t))
        shares = {name: round(float((classes == i).sum() / max(shown.sum(), 1)), 2) for i, name in enumerate(CLASSES)}
        self._show(frame, "wide", cover=shares)
        self._drop_task()  # choose again, now that the ground is known

    def _look_for_people(self, frame: Frame, why: str) -> None:
        """Stage two, low down: the person detector on every photo, and a decision about each thing it sees."""
        if why == "own":
            self.search.photo_taken(frame.x, frame.y)
            self.unread.photo_in(self.search.targets_at(frame.x, frame.y))
        people, doubtful = self._detect(frame)
        # with a judge, a photo counts for what the judge and detector spot together once the verdicts are in
        sight = self.detector.sight if doubtful else self.search.map.sight
        self.search.map.add_look(frame.x, frame.y, frame.width_m, frame.height_m, sight.chance(frame.gsd))
        if doubtful:
            call = self.second_looks.ask(frame, doubtful, self.search.targets_at)
            self.emit(events.JudgeAsked(frame.index, spots=len(call.spots), dropped=len(doubtful) - len(call.spots)))
        self._show(frame, why, people)
        self.leads.take_in(frame, people)
        if why == "own" and self.task:
            self.task.spots.pop(0)
            self.task.taken += 1
            if not self.task.spots:
                self._finish("done")

    def _detect(self, frame: Frame) -> tuple[list[Seen], list[Seen]]:
        """Everybody the detector sees in a photo, and the doubtful spots that are worth a second look."""
        cut, floor = self.detector.threshold, self.second_looks.floor
        high, wide = frame.image.shape[:2]
        people, doubtful = [], []
        for found in self.detector.detect(frame, lowest=min(cut, floor)):
            # someone cut off by the edge can be placed just outside the photo: keep them in it
            px, py = min(max(found.px, 1), wide - 1), min(max(found.py, 1), high - 1)
            seen = Seen(*frame.to_world(px, py), found.score, px, py, max(found.w, found.h))
            if found.score >= max(self.rules.reject_below, cut):
                people.append(seen)
            elif found.score >= floor:
                doubtful.append(seen)
        return people, self.leads.not_known(doubtful, people, frame)

    def _show(self, frame: Frame, why: str, people: list[Seen] = (), cover: dict | None = None) -> None:
        chance, sharpest = self.search.map.sight.chance, self.drone.camera.gsd(self.pilot.altitudes[0])
        self.emit(
            events.Photo(
                frame.index,
                frame.x,
                frame.y,
                frame.width_m,
                frame.height_m,
                frame.altitude,
                why,
                [{"px": seen.px, "py": seen.py, "size": seen.size, "score": seen.score} for seen in people],
                0 if why == "wide" else min(chance(frame.gsd) / chance(sharpest), 1),
                cover,
            )
        )

    def collect(self) -> None:
        """Take in the second looks that have come back. One that failed leaves its photo as if no judge had looked."""
        for look in self.second_looks.answered():
            if look.failed is not None:
                self.emit(events.Judged(look.photo, failed=look.failed))
                continue
            frame = self.photos[look.photo]
            chance = self.search.map.sight.chance(frame.gsd)
            self.search.map.add_credit(frame.x, frame.y, frame.width_m, frame.height_m, chance)
            for x, y, score in look.people:  # the others are dropped, "cannot tell" too
                self.leads.add_judged(frame, x, y, score, self.drone.t)
            self.emit(events.Judged(look.photo, answers=look.answers))
        self._report_ended()

    # ----------------------------------------------------------- telling the agent and the rescue team

    def _lead_changed(self, lead: Lead) -> None:
        self.emit(
            events.Lead(
                lead.id,
                lead.x,
                lead.y,
                lead.score,
                lead.status,
                lead.note,
                photo=lead.photo_id,
                wearing=lead.wearing,
                where=self.search.places.where(lead.x, lead.y),
            )
        )
        if lead.status in ("confirmed", "unsure"):
            self._sighted(lead)

    def _sighted(self, lead: Lead) -> None:
        """Somebody was seen. That is news for the rescue team whoever it is."""
        sighting = self.search.add_sighting(lead.x, lead.y, lead.wearing, self.photos[lead.first_photo])
        self.unread.seen_in(self.search.targets_at(lead.x, lead.y), sighting.name)
        self._rethink()
        what = "one person" if lead.status == "confirmed" else "possibly a person"
        where = self.search.places.where(lead.x, lead.y)
        words = ", ".join(filter(None, (what, lead.wearing and f"{lead.wearing} clothes", where)))
        likely = {person: chance for person, chance in sighting.likely.items() if chance >= 0.05}
        worth_a_step = max(sighting.likely.values(), default=0) >= WORTH_A_STEP
        self.unread.person_seen(SeenPerson(sighting.name, words, likely), worth_a_step)
        self.emit(events.Sighting(sighting.name, lead.id, sighting.place, sighting.likely))

    def _leave(self, gone_from: Callable[[str], bool] = lambda place: True) -> None:
        """The drone has finished with a target place for now: it is hopping away, or going home. The agent hears
        what came of it, also if that is nothing: only the agent can read the report again and see that it may have
        meant somewhere else."""
        self.unread.leave(gone_from)
        self._report_ended()

    def _report_ended(self) -> None:
        """Tell the agent about each place the drone has left, once no second look at a photo of it is still out."""
        for stay in self.unread.ended(self.second_looks.waits_for):
            name = self.search.end_visit(stay.place)
            self.unread.visit_ended(EndedVisit(name, stay.place, stay.photos, tuple(stay.sightings)))
            searched = self.search.map.summary(self.search.places.box(stay.place))["searched"]
            self.emit(events.Visit(name, stay.place, stay.photos, stay.sightings, searched))


def _elsewhere(best: Visit, rest: list[Visit], most: int = 2) -> list[Visit]:
    """The next best visits, each to other ground than the ones before it."""
    chosen = [best]
    for visit in rest:
        if len(chosen) <= most and not any(overlap(visit.box, other.box) for other in chosen):
            chosen.append(visit)
    return chosen[1:]
