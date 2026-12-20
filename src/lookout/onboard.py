"""Everything that happens on the drone itself, with nobody steering.

The drone looks at the ground in two ways. It flies long hops high up, and on
arrival takes one wide photo, which the high-altitude model (scout.py) turns
into what covers the ground: water, buildings, trees, dry ground. Then it goes
down, and the low-altitude model (detect.py) looks for people in each photo. A
fixed rule acts on the result: ignore a low score, report a high one, and go
lower still for anything in between. The safety rules keep enough battery to
get home.

None of this waits for the agent. The agent (agent.py) adds clues from reports
and can send the drone to a place. With no order, or no contact at all, the
drone keeps making whichever visit is worth most (choose.py), and then flies home.

`step()` advances the mission by one small action, so whoever runs it decides
how fast time passes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .belief import Clue, SearchMap, Sight
from .choose import Chooser, Visit
from .detect import Detector, clothing
from .scout import CLASSES, UNKNOWN, Scout
from .sim import Box, Drone, Frame, GuardrailError, Point
from .strategies import Report


@dataclass(frozen=True)
class Rules:
    """Set by people before take-off. Nothing in the air can change them, the agent included."""

    search_altitudes_m: tuple[float, ...] = (30.0, 40.0, 50.0)  # for finding people; the maths picks one per visit
    wide_altitude_m: float = 100.0  # for long hops and wide photos
    cruise_over_m: float = 150.0  # hops longer than this are flown at the wide altitude
    ignore_below: float = 0.5  # detector scores under this are dropped
    sure_above: float = 0.7  # scores over this are reported without a closer look
    look_altitudes_m: tuple[float, ...] = (25.0, 17.0)  # closer looks, lower each time, until one settles it
    look_shift_m: float = 2.5  # each further look is taken from a little to the side
    confirm_above: float = 0.6  # average score of the closer looks
    reject_below: float = 0.4
    same_place_m: float = 3.0
    tick_s: float = 1.0  # longest stretch of flying in one step
    spare_s: float = 1.0  # kept on top of the reserve, so rounding never trips the simulator's own limit


@dataclass
class Lead:
    """Something that may be a person."""

    id: int
    x: float
    y: float
    score: float
    photo_id: int
    t: float  # when it was first seen
    status: str = "open"  # open, then confirmed, unsure or rejected
    note: str = ""
    wearing: str | None = None  # one or two main colours of the clothes
    looks: list[float] = field(default_factory=list)  # detector score of each closer look, 0 if it saw nothing


@dataclass(frozen=True)
class Stop:
    x: float
    y: float
    altitude: float
    why: str  # order or own (looking for people), wide (from high up), check (closer look)


@dataclass
class Task:
    """What the drone is working through: a search of one place, or wide photos of it."""

    name: str
    box: Box
    by: str  # agent, or own when the drone chose it
    altitude: float
    spots: list[Point]
    wide: bool = False
    photos: int = 0
    taken: int = 0


class Onboard:
    def __init__(self, drone: Drone, detector: Detector, rules: Rules = Rules(), emit: Callable[..., None] | None = None,
                 scout: Scout | None = None, places: dict[str, Box] | None = None, missing: float = 1.0) -> None:
        """Without a `scout` the drone never flies high and never takes wide photos."""
        self.drone, self.detector, self.rules, self.scout = drone, detector, rules, scout
        self.emit = emit or (lambda kind, **data: None)
        self.map = SearchMap(drone.scene.width_m, drone.scene.height_m, drone.scene.valid, people=missing,
                             sight=getattr(detector, "sight", Sight()))
        self.leads: list[Lead] = []
        self.photos: dict[int, Frame] = {}
        self.covers: dict[int, np.ndarray] = {}  # what the high-altitude model made of each wide photo
        self.task: Task | None = None
        self.homeward: str | None = None  # why the drone is flying home
        self.news: list[str] = []  # what the agent has not been told yet
        self._stop: Stop | None = None
        self.altitudes = sorted({self._allowed(a) for a in rules.search_altitudes_m})
        self.wide_m = self._allowed(rules.wide_altitude_m) if scout else None
        self.choose = Chooser(drone, self.map, self.altitudes, self.wide_m, rules.cruise_over_m, rules.spare_s)
        for name, box in (places or {}).items():
            self.choose.add_place(name, box)

    def study(self, picture: np.ndarray) -> None:
        """Before take-off: let the high-altitude model read a satellite picture of the whole area."""
        if self.scout:
            w, h = self.drone.scene.width_m, self.drone.scene.height_m
            self.map.add_cover(w / 2, h / 2, w, h, self.scout.analyse(picture, w / picture.shape[1]))

    # ----------------------------------------------------------- what the agent can do

    def add_clue(self, report: int, place: str, likely: bool, trust: str) -> None:
        """A report makes one place more or less likely. A second clue from the same report about it replaces the first."""
        box = self.choose.box(place)
        if box is None:
            raise GuardrailError(f"there is no place called {place!r} on this map")
        self.map.add_clue(Clue(report, place, box, likely, trust))
        self._rethink()

    def drop_report(self, report: int) -> int:
        gone = self.map.drop_report(report)
        if gone:
            self._rethink()
        return gone

    def search(self, place: str) -> Visit:
        """Look for people in one place, dropping whatever was being done before."""
        self._check_order(place)
        visit = self.choose.visit(place)
        if visit is None:
            raise GuardrailError(self.why_not(place))
        self._start(visit, "agent")
        return visit

    def survey(self, place: str) -> int:
        """Photograph one place from high up and have the high-altitude model read it. Returns the number of photos."""
        self._check_order(place)
        if not self.scout:
            raise GuardrailError("this drone has no high-altitude model")
        box = self.choose.box(place)
        if self.choose.is_surveyed(box):
            raise GuardrailError("that place has already been photographed from high up")
        spots = self.choose.wide_route(box)
        if not spots:
            raise GuardrailError("that place is inside a no-fly zone")
        if self.cost(*spots[0], self.wide_m) is None:
            raise GuardrailError("there is not enough battery left to go there and still get home")
        self.task, self._stop = Task(place, box, "agent", self.wide_m, spots, wide=True, photos=len(spots)), None
        self.emit("task", name=place, box=box, by="agent", altitude=self.wide_m, photos=len(spots), wide=True)
        return len(spots)

    def drop_order(self) -> None:
        self.task, self._stop = None, None

    def go_home(self, reason: str) -> None:
        if not self.homeward and not self.drone.landed:
            self.homeward = reason
            self.drop_order()
            self.emit("homeward", reason=reason)

    def _check_order(self, place: str) -> None:
        if self.homeward:
            raise GuardrailError(f"the drone is going home: {self.homeward}")
        if self.choose.box(place) is None:
            raise GuardrailError(f"there is no place called {place!r} on this map")

    def why_not(self, place: str) -> str:
        box = self.choose.box(place)
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if self.map.summary(box)["searched"] > 0.5 * self.map.sight.chance(self.drone.camera.gsd(self.altitudes[0])):
            return "that place has already been searched"
        if self.drone.banned(x, y):
            return "that place is inside a no-fly zone"
        return "there is not enough battery left to search there and still get home"

    # ----------------------------------------------------------- deciding

    def _start(self, visit: Visit, by: str, others: list[Visit] = ()) -> None:
        self._stop = None
        self.task = Task(visit.name, visit.box, by, visit.altitude, list(visit.route), photos=len(visit.route))
        if visit.wide_first:
            self._stop = self._wide_stop(visit.box)
        self.emit("task", name=self.label(visit.name), box=visit.box, by=by, altitude=visit.altitude,
                  photos=len(visit.route), wide=False, finds=visit.finds, seconds=visit.seconds,
                  others=[{"name": self.label(v.name), "finds": v.finds, "seconds": v.seconds} for v in others])

    def _rethink(self) -> None:
        """The map has changed, so the drone's own last choice may no longer be the best one."""
        if self.task and self.task.by == "own":
            self.drop_order()

    def _choose(self) -> Stop | None:
        """What to photograph next: an open lead first, then the current task, then the visit worth most."""
        here = self.drone.x, self.drone.y
        for lead in sorted((v for v in self.leads if v.status == "open"), key=lambda v: math.dist((v.x, v.y), here)):
            look = len(lead.looks)
            altitude = self._allowed(self.rules.look_altitudes_m[look])
            x = min(max(lead.x + self.rules.look_shift_m * look, 0), self.drone.scene.width_m)
            if self.cost(x, lead.y, altitude) is not None:
                return Stop(x, lead.y, altitude, "check")
            self._settle(lead, "unsure", "Could not go closer.")
        if self.task:
            stop = self._next_spot()
            if self.cost(stop.x, stop.y, stop.altitude) is not None:
                return stop
            self._finish("cut short to keep enough battery")
        ranked = self.choose.ranked()
        if not ranked:
            return None
        best = ranked[0]
        elsewhere = [v for v in ranked[1:] if not _overlap(v.box, best.box)]
        others = [next((v for v in elsewhere), None)]
        others += [next((v for v in elsewhere if others[0] and not _overlap(v.box, others[0].box)), None)]
        self._start(best, "own", [v for v in others if v])
        return self._stop or self._next_spot()

    def _next_spot(self) -> Stop:
        why = "wide" if self.task.wide else "order" if self.task.by == "agent" else "own"
        return Stop(*self.task.spots[0], self.task.altitude, why)

    def _wide_stop(self, box: Box) -> Stop:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if self.drone.banned(x, y):
            x, y = self.task.spots[0]
        return Stop(x, y, self.wide_m, "wide")

    def cost(self, x: float, y: float, altitude: float) -> float | None:
        """Seconds to take a photo there, or None if the drone could not get home afterwards."""
        d = self.drone
        away = d.distance((d.x, d.y), (x, y))
        seconds = self.choose.move_s(away, d.altitude, altitude) + d.spec.capture_s
        return seconds if seconds + d.return_cost(x, y, altitude) <= self.choose.budget() else None

    # ----------------------------------------------------------- flying

    def step(self) -> None:
        if self.drone.landed:
            return
        try:
            if not self.homeward:
                self._stop = self._stop or self._choose()
                if self._stop is None:
                    self.go_home("the battery left is only enough to get back" if self._worth_more_battery()
                                 else "nothing left worth searching")
            if self.homeward:
                self._fly_home()
            elif not self._fly_toward(self._stop):
                self._photograph(self._stop)
        except GuardrailError as refusal:  # should not happen; if it does, getting home matters most
            self.homeward = self.homeward or f"a safety limit was reached: {refusal}"
            self._land()

    def _fly_toward(self, stop: Stop) -> bool:
        """One stretch of climbing or flying. False once the drone is there."""
        d, tick = self.drone, self.rules.tick_s
        path = d.path((d.x, d.y), (stop.x, stop.y))
        away = d.distance((d.x, d.y), (stop.x, stop.y))
        height = self.choose.transit(away, d.altitude, stop.altitude) if away > 1e-6 else stop.altitude
        climb = height - d.altitude
        if abs(climb) > 1e-6:
            limit = d.spec.climb_mps * tick
            reached = d.altitude + min(max(climb, -limit), limit)
            d.set_altitude(height if abs(climb) <= limit else max(reached, min(d.min_altitude, height)))
        elif away > 1e-6:
            self._fly_along(path)
        else:
            return False
        self._pose()
        return True

    def _fly_along(self, path: list[Point]) -> None:
        """One tick of flying toward the next point of a path."""
        d, (x, y) = self.drone, path[0]
        part = min(1.0, d.spec.speed_mps * self.rules.tick_s / max(math.hypot(x - d.x, y - d.y), 1e-9))
        d.fly_to(*((x, y) if part == 1 else (d.x + (x - d.x) * part, d.y + (y - d.y) * part)))

    def _fly_home(self) -> None:
        d = self.drone
        if d.distance((d.x, d.y), d.home) <= d.spec.speed_mps * self.rules.tick_s or d.altitude == 0:
            return self._land()
        self._fly_along(d.path((d.x, d.y), d.home))
        self._pose()

    def _land(self) -> None:
        self.drone.return_home()
        for lead in self.leads:
            if lead.status == "open":
                self._settle(lead, "unsure", "Never checked up close.")
        self._pose()
        self.emit("landed", reason=self.homeward)
        self.news.append(f"The drone has landed: {self.homeward}.")

    # ----------------------------------------------------------- looking

    def _photograph(self, stop: Stop) -> None:
        frame = self.drone.capture()
        self.photos[frame.index] = frame
        self._stop = None
        self._pose()
        if stop.why == "wide":
            self._look_wide(frame)
        else:
            self._look_for_people(frame, stop)

    def _look_wide(self, frame: Frame) -> None:
        """Stage one, high up: what covers the ground, and so which part is worth going down to."""
        classes = self.scout.analyse(frame.image, frame.gsd)
        shown = self.map.on_map(frame.x, frame.y, frame.width_m, frame.height_m, classes.shape)
        classes = np.where(shown, classes, UNKNOWN).astype(np.uint8)
        self.covers[frame.index] = classes
        self.map.add_cover(frame.x, frame.y, frame.width_m, frame.height_m, classes)
        seen = (frame.x - frame.width_m / 2, frame.y - frame.height_m / 2, frame.x + frame.width_m / 2, frame.y + frame.height_m / 2)
        self.choose.surveyed.append(seen)
        shares = {name: round(float((classes == i).sum() / max(shown.sum(), 1)), 2) for i, name in enumerate(CLASSES)}
        self.emit("photo", id=frame.index, x=frame.x, y=frame.y, w=frame.width_m, h=frame.height_m, altitude=frame.altitude,
                  why="wide", sightings=[], cover=shares)
        task = self.task
        mix = ", ".join(f"{share:.0%} {name}" for name, share in sorted(shares.items(), key=lambda kv: -kv[1]) if share >= 0.05)
        best = self._best_part(task.name)
        self.news.append(f"Wide photo over {self.label(task.name)}: {mix}."
                         + (f" The part worth most from here: {best.name}." if best else ""))
        if task.wide:
            task.spots.pop(0)
            task.taken += 1
            if not task.spots:
                self._finish("done")
        elif task.by == "own":
            self.drop_order()  # choose again, now that the ground is known
        elif visit := self.choose.visit(task.name):
            task.altitude, task.spots, task.photos = visit.altitude, list(visit.route), len(visit.route)

    def _best_part(self, name: str) -> Visit | None:
        parts = [v for part in self.choose.parts.get(name, ()) if (v := self.choose.visit(part))]
        return max(parts, key=lambda v: v.per_minute, default=None)

    def _look_for_people(self, frame: Frame, stop: Stop) -> None:
        """Stage two, low down: the person detector on every photo, and a decision about each thing it sees."""
        self.map.add_look(frame.x, frame.y, frame.width_m, frame.height_m, self.map.sight.chance(frame.gsd))
        high, wide = frame.image.shape[:2]
        sightings = []
        for found in self.detector.detect(frame):
            if found.score >= self.rules.reject_below:
                # someone cut off by the edge can be placed just outside the photo: keep them in it
                px, py = min(max(found.px, 1), wide - 1), min(max(found.py, 1), high - 1)
                sightings.append((*frame.to_world(px, py), found.score, px, py, max(found.w, found.h)))
        self.emit("photo", id=frame.index, x=frame.x, y=frame.y, w=frame.width_m, h=frame.height_m,
                  altitude=frame.altitude, why=stop.why,
                  sightings=[{"px": px, "py": py, "size": size, "score": score} for _, _, score, px, py, size in sightings])

        close = frame.altitude <= self._allowed(self.rules.look_altitudes_m[0]) + 0.5
        for x, y, score, *_ in sightings:
            if score >= self.rules.ignore_below and self._near(self.leads, x, y) is None:
                lead = Lead(len(self.leads), x, y, score, frame.index, frame.t, wearing=clothing(frame, x, y))
                self.leads.append(lead)
                if score >= self.rules.sure_above:
                    self._settle(lead, "confirmed", f"Clear from {frame.altitude:.0f} m.")
                elif not close:
                    lead.note = f"Seen from {frame.altitude:.0f} m. Going down for a closer look."
                    self._tell(lead)
        if close:
            for lead in self.leads:
                if lead.status == "open" and frame.contains(lead.x, lead.y):
                    self._judge(lead, frame, sightings)

        if stop.why in ("order", "own") and self.task:
            self.task.spots.pop(0)
            self.task.taken += 1
            if not self.task.spots:
                self._finish("done")

    def _judge(self, lead: Lead, frame: Frame, sightings: list[tuple]) -> None:
        """Weigh one closer look at a lead together with any before it."""
        here = [s for s in sightings if math.dist(s[:2], (lead.x, lead.y)) <= self.rules.same_place_m]
        best = max(here, key=lambda s: s[2], default=None)
        lead.looks.append(best[2] if best else 0.0)
        lead.photo_id = frame.index
        if best:
            lead.x, lead.y = best[:2]
            lead.wearing = clothing(frame, lead.x, lead.y) or lead.wearing
        average = sum(lead.looks) / len(lead.looks)
        seen = f"{'Looks' if len(lead.looks) > 1 else 'Look'} from {frame.altitude:.0f} m"
        if average >= self.rules.confirm_above:
            lead.score = average
            self._settle(lead, "confirmed", f"{seen}: still looks like a person ({average:.0%}).")
        elif average < self.rules.reject_below:
            self._settle(lead, "rejected", f"{seen}: not a person ({average:.0%}).")
        elif len(lead.looks) >= len(self.rules.look_altitudes_m):
            lead.score = average
            self._settle(lead, "unsure", f"{seen}: still not clear ({average:.0%}).")
        else:
            lead.note = f"{seen}: not settled ({average:.0%}). Looking again."
            self._tell(lead)

    def _settle(self, lead: Lead, status: str, note: str) -> None:
        lead.status, lead.note = status, note
        self._tell(lead)
        if status in ("confirmed", "unsure"):
            what = f"Person found, {lead.score:.0%} sure" if status == "confirmed" else "Possible person, not settled"
            self.news.append(f"{what}: {self.describe(lead)}.")
        if status == "confirmed":
            self.map.add_find(lead.x, lead.y)
            self._rethink()

    def describe(self, lead: Lead) -> str:
        """Where someone is and what they look like, in words a report could be matched with."""
        cover = self.map.cover_at(lead.x, lead.y)
        return ", ".join(filter(None, (f"at ({lead.x:.0f}, {lead.y:.0f})", self.where(lead.x, lead.y),
                                       cover and f"on {cover}", lead.wearing and f"wearing {lead.wearing}")))

    def _tell(self, lead: Lead) -> None:
        self.emit("lead", id=lead.id, x=lead.x, y=lead.y, score=lead.score, status=lead.status, note=lead.note,
                  photo=lead.photo_id, wearing=lead.wearing, where=self.where(lead.x, lead.y))

    def _finish(self, how: str) -> None:
        task, self.task = self.task, None
        self.emit("task_done", name=self.label(task.name), by=task.by, how=how, taken=task.taken, photos=task.photos, wide=task.wide)
        if task.by == "agent":
            self.news.append(f"{'Survey' if task.wide else 'Search'} of {task.name} {how}: {task.taken} of {task.photos} photos.")

    # ----------------------------------------------------------- results and helpers

    def reports(self) -> list[Report]:
        """What the rescue team is told: everyone confirmed, and every sighting that could not be settled."""
        return [Report(v.x, v.y, v.score, v.t, v.photo_id) for v in self.reported()]

    def reported(self) -> list[Lead]:
        return [v for v in self.leads if v.status in ("confirmed", "unsure")]

    def doing(self) -> str:
        if self.drone.landed:
            return "landed"
        if self.homeward:
            return f"flying home: {self.homeward}"
        if self._stop and self._stop.why == "check":
            return "taking a closer look at a possible person"
        if self.task:
            t = self.task
            what = "photographing from high up" if t.wide else "searching"
            return (f"{what}: {self.label(t.name)}, {'your order' if t.by == 'agent' else 'its own choice'}, "
                    f"{t.taken} of {t.photos} photos taken")
        return "choosing where to go next"

    def where(self, x: float, y: float) -> str:
        """The named place a point is in, or the nearest one."""
        def away(box: Box) -> float:
            return math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))
        places = self.choose.places
        if not places:
            return ""
        name = min(places, key=lambda n: (away(places[n]), (places[n][2] - places[n][0]) * (places[n][3] - places[n][1])))
        distance = away(places[name])
        return f"in {name}" if distance == 0 else f"{distance:.0f} m from {name}"

    def label(self, name: str) -> str:
        """Blocks of ground have no name of their own, so say where they are."""
        if not name.startswith("block "):
            return name
        box = self.choose.box(name)
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return " ".join(filter(None, (f"ground around ({x:.0f}, {y:.0f})", self.where(x, y))))

    def _allowed(self, altitude: float) -> float:
        return min(max(altitude, self.drone.min_altitude), self.drone.spec.max_altitude_m)

    def _near(self, leads: list[Lead], x: float, y: float) -> Lead | None:
        best = min(leads, key=lambda v: math.dist((v.x, v.y), (x, y)), default=None)
        return best if best and math.dist((best.x, best.y), (x, y)) <= self.rules.same_place_m else None

    def _worth_more_battery(self) -> bool:
        lowest = self.altitudes[0]
        chance = self.map.sight.chance(self.drone.camera.gsd(lowest))
        return float((self.map.weight * np.maximum(chance - self.map.seen, 0)).sum()) > 1e-3

    def _pose(self) -> None:
        d = self.drone
        why = "home" if self.homeward else self._stop.why if self._stop else "own"
        self.emit("pose", x=d.x, y=d.y, altitude=d.altitude, battery=d.battery,
                  to_get_home=d.return_cost(d.x, d.y, d.altitude) + d.spec.reserve_s, why=why)


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
