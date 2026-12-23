"""Everything that happens on the drone itself, with nobody steering.

The drone looks at the ground in two ways. It flies long hops high up, and on
arrival takes one wide photo, which the high-altitude model (scout.py) turns
into what covers the ground: water, buildings, trees, dry ground. Then it goes
down, and the low-altitude model (detect.py) looks for people in each photo. A
fixed rule acts on the result: ignore a low score, report a high one, and go
lower still for anything in between. The safety rules keep enough battery to
get home. With a judge set (judge.py), spots the detector was unsure of are cut
out and sent for a second look; the drone does not wait for the verdict.

None of this waits for the agent. The agent (agent.py) reads the reports and
writes who is missing and where they might be (casefile.py). That changes the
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
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from . import step
from .belief import Group, SearchMap, Sight
from .casefile import OTHERS, Answer, Casefile, place_names
from .choose import Chooser, Visit
from .detect import Detector, clothing
from .judge import Spot, sheet
from .scout import CLASSES, UNKNOWN, Scout
from .sim import Box, Drone, Frame, GuardrailError, Point
from .strategies import Report


DARK = frozenset({"black", "grey"})  # trousers, hair and shade: on nearly everybody, so they say nothing
CLOTHES_FIT = 4.0  # how much likelier a sighting is to be somebody when the colours fit; as much less when they do not
OTHERS_IN = 5  # one sighting of somebody else in this many photos, until a place shows otherwise (0.2 a photo, measured)
WORTH_A_STEP = 0.25  # a sighting this likely to be one of the missing is put to the agent at once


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
    same_place_m: float = 3.0  # a box this close to a lead from an earlier photo is the same person seen again
    apart_m: float = 1.5  # boxes in one photo at least this far apart are two people; closer ones are often one, boxed twice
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
    first_photo: int = -1  # the search photo it was first seen in


@dataclass
class Sighting:
    """Somebody the detector saw and could not rule out. The rescue team hears of every one."""

    name: str  # S1, S2, ... as the agent knows it
    lead: Lead
    place: str  # the named place it is in, or nearest to
    photo: Box  # the ground the search photo showed
    hit: float  # the detector's chance of spotting a person in that photo
    others: float  # people who are not the missing, and false alarms, to expect in one photo here
    likely: dict[str, float] = field(default_factory=dict)  # missing person -> the chance that this is them


@dataclass
class Stay:
    """The photos taken in one target place before the drone moves on."""

    place: str
    photos: int = 0
    sightings: list[str] = field(default_factory=list)
    leaving: bool = False  # the drone has moved on; the agent hears of it once the judge has answered for its photos


@dataclass
class Call:
    """Cut-outs of one photo, sent to the judge."""

    verdicts: Future
    photo: int
    spots: list[tuple[float, float, float]]  # where each cut-out is on the ground, and its score, in sheet order
    places: set[str]  # target places whose visit waits for the verdicts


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
    by: str  # own: the drone chose it. Nothing else gives it tasks any more
    altitude: float
    spots: list[Point]
    wide: bool = False
    photos: int = 0
    taken: int = 0


class Onboard:
    def __init__(self, drone: Drone, detector: Detector, rules: Rules = Rules(), emit: Callable[..., None] | None = None,
                 scout: Scout | None = None, places: dict[str, Box] | None = None, missing: float = 1.0, judge=None) -> None:
        """Without a `scout` the drone never flies high and never takes wide photos. With a `judge`, the detector
        also reports scores from the judge's floor up to its own cut-off, and those spots get a second look."""
        self.drone, self.detector, self.rules, self.scout, self.judge = drone, detector, rules, scout, judge
        self.emit = emit or (lambda kind, **data: None)
        self.alone = getattr(detector, "sight", Sight())  # what the detector spots on its own
        self.cut = getattr(detector, "threshold", 0.0)  # its cut-off: everything above it takes the old path
        if judge and hasattr(detector, "threshold"):
            detector.threshold = min(self.cut, judge.floor)
        self.others_in = judge.others_in if judge else OTHERS_IN
        self.map = SearchMap(drone.scene.width_m, drone.scene.height_m, drone.scene.valid, people=missing,
                             sight=judge.sight if judge else self.alone)
        self.calls: list[Call] = []  # sent to the judge, no verdicts yet
        self.judge_usage: list = []  # what each answered call cost, in tokens
        self._judge_pool = ThreadPoolExecutor(max_workers=4) if judge else None
        self.leads: list[Lead] = []
        self.photos: dict[int, Frame] = {}
        self.covers: dict[int, np.ndarray] = {}  # what the high-altitude model made of each wide photo
        self.task: Task | None = None
        self.homeward: str | None = None  # why the drone is flying home
        self.sightings: list[Sighting] = []
        self.news: list[step.Visit | step.Sighting] = []  # what the agent has not been told yet
        self.wake = False  # something in the news is worth a step of the agent
        self.low_spots: list[Point] = []  # where search photos were taken
        self.wide_at: list[tuple[Box, float]] = []  # ground shown by wide photos, and when
        self._stays: dict[str, Stay] = {}  # target places the drone is taking photos in
        self._stop: Stop | None = None
        self.altitudes = sorted({self._allowed(a) for a in rules.search_altitudes_m})
        self.wide_m = self._allowed(rules.wide_altitude_m) if scout else None
        self.choose = Chooser(drone, self.map, self.altitudes, self.wide_m, rules.cruise_over_m, rules.spare_s)
        for name, box in (places or {}).items():
            self.choose.add_place(name, box)
        self.case = Casefile(round(missing), self._proper, self.parts_of)
        self.sync()

    def study(self, picture: np.ndarray) -> None:
        """Before take-off: let the high-altitude model read a satellite picture of the whole area."""
        if self.scout:
            w, h = self.drone.scene.width_m, self.drone.scene.height_m
            self.map.add_cover(w / 2, h / 2, w, h, self.scout.analyse(picture, w / picture.shape[1]))

    # ----------------------------------------------------------- what the agent can do

    def update(self, answer: Answer) -> list[str]:
        """Carry out one answer of the agent: people, targets, ground readings, places ruled out, reports taken
        back. Returns what was refused. The drone leaves its visit if the change has made another one worth more."""
        before = self.case.state()
        refused = self.case.apply(answer)
        if self.case.state() != before:
            self.sync()
        return refused

    def sync(self) -> None:
        """Bring the map in line with the people and targets on file."""
        case = self.case
        named = [(p.name, p.how_many) for p in case.people if p.status == "missing"]
        everyone = named + ([(OTHERS, case.others)] if case.others else [])
        groups = [Group(name, how_many, tuple((self.choose.box(t.place), t.strength, self.part_box(t.place, t.part))
                                              for t in case.targets if t.person == name),
                        any_ground=tuple(self.choose.box(g.place) for g in case.any_ground if g.person == name))
                  for name, how_many in everyone]
        cleared = tuple(self.choose.box(c.place) for c in case.cleared)
        self.map.set_search(groups, cleared)
        wears = {p.name: p.wears for p in case.people}
        for sighting in self.sightings:  # a sighting can become likely later, when a report gives the clothes
            sighting.likely = {g.name: chance for g in groups
                               if (chance := self._likely(sighting, g, wears.get(g.name, ()))) >= 0.005}
        counted = [s for s in self.sightings if s.name not in case.taken_back]
        self.map.set_search([replace(g, seen=max((s.likely.get(g.name, 0) for s in counted), default=0.0)) for g in groups], cleared)
        self._rethink()

    def _likely(self, sighting: Sighting, group: Group, wears: tuple[str, ...]) -> float:
        """The chance that a sighting is this missing person: what the map expected of them in that photo, against
        what it expects of everybody else."""
        colours = set((sighting.lead.wearing or "").split(" and ")) - {""}
        known = wears and colours and not colours <= DARK and not set(wears) <= DARK
        clothes = 1.0 if not known else CLOTHES_FIT if colours & set(wears) else 1 / CLOTHES_FIT
        them = group.how_many * self.map.share(group.name, sighting.photo) * sighting.hit * clothes
        return them / (them + sighting.others)

    def _proper(self, text: str) -> str | None:
        """A place name as the map spells it, if the map has that ground."""
        name = place_names(self.choose.places)(text)
        return name if name and self.choose.box(name) else None

    def parts_of(self, place: str) -> tuple[str, ...]:
        """The parts of a place the agent can name, as callers speak: a side ("north") is every cell along that edge,
        and a corner ("north-west") or the middle is one cell. A long thin place has only west, middle and east. None
        for a place small enough to be searched whole."""
        cells = self._cells(place)
        if not any("-" in cell for cell in cells):  # cut one way only: west, middle and east, in that order
            return tuple(cells)
        sides = [side for side in ("north", "south", "east", "west") if any(side in cell.split("-") for cell in cells)]
        return tuple(sides + [cell for cell in cells if cell not in sides and (cell == "middle" or "-" in cell)])

    def part_box(self, place: str, part: str | None) -> Box | None:
        """The ground a part stands for: one cell, or the cells along a side together."""
        boxes = [box for cell, box in self._cells(place).items() if part == cell or (part and part in cell.split("-"))]
        if not part or not boxes or (part == "middle" and part not in self._cells(place)):
            return None
        return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))

    def _cells(self, place: str) -> dict[str, Box]:
        """The cells the planner cuts a place into, by their compass names."""
        self.choose.box(place)  # the ground beside a place gets its cells when it is first named
        return {name.rsplit(", ", 1)[1]: box for name, box in self.choose.parts.get(place, {}).items()}

    def drop_order(self) -> None:
        self.task, self._stop = None, None

    def go_home(self, reason: str) -> None:
        if not self.homeward and not self.drone.landed:
            self.homeward = reason
            self.drop_order()
            self._leave()
            self.emit("homeward", reason=reason)

    # ----------------------------------------------------------- deciding

    def _start(self, visit: Visit, by: str, others: list[Visit] = ()) -> None:
        self._stop = None
        x, y = (visit.box[0] + visit.box[2]) / 2, (visit.box[1] + visit.box[3]) / 2
        self._leave(lambda box: math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3])) > self.rules.cruise_over_m)
        self.task = Task(visit.name, visit.box, by, visit.altitude, list(visit.route), photos=len(visit.route))
        if visit.wide_first:
            self._stop = self._wide_stop(visit.box)
        self.emit("task", name=self.label(visit.name), box=visit.box, by=by, altitude=visit.altitude,
                  photos=len(visit.route), wide=False, finds=visit.finds, seconds=visit.seconds,
                  others=[{"name": self.label(v.name), "finds": v.finds, "seconds": v.seconds} for v in others])

    def _rethink(self) -> None:
        """The map has changed, so the drone's last choice may no longer be the best one."""
        if self.task:
            self.drop_order()

    def _targets_at(self, x: float, y: float) -> list[str]:
        """The target places a point is in."""
        return sorted({t.place for t in self.case.targets if (b := self.choose.box(t.place))[0] <= x <= b[2] and b[1] <= y <= b[3]})

    def _leave(self, gone_from: Callable[[Box], bool] = lambda box: True) -> None:
        """The drone has finished with a target place for now: it is hopping away, or going home. The agent hears
        what came of it, also if that is nothing: only the agent can read the report again and see that it may have
        meant somewhere else."""
        for place, stay in self._stays.items():
            if gone_from(self.choose.box(place)):
                stay.leaving = True
        self._report_left()

    def _report_left(self) -> None:
        """Tell the agent about each place the drone has left, once no verdict on a photo of it is still out."""
        for place, stay in list(self._stays.items()):
            if stay.leaving and not any(place in call.places for call in self.calls):
                del self._stays[place]
                name = f"V{len(self.case.visits) + 1}"
                self.case.add_visit(name, place)
                self.news.append(step.Visit(name, place, stay.photos, tuple(stay.sightings)))
                self.wake = True
                self.emit("visit", name=name, place=place, photos=stay.photos, sightings=stay.sightings,
                          searched=self.map.summary(self.choose.box(place))["searched"])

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
        best, rest = self.choose.best()
        if not best:
            return None
        elsewhere = [v for v in rest if not _overlap(v.box, best.box)]
        others = [next((v for v in elsewhere), None)]
        others += [next((v for v in elsewhere if others[0] and not _overlap(v.box, others[0].box)), None)]
        self._start(best, "own", [v for v in others if v])
        return self._stop or self._next_spot()

    def _next_spot(self) -> Stop:
        why = "wide" if self.task.wide else "own"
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

    @property
    def judging(self) -> bool:
        """A call to the judge is still out."""
        return bool(self.calls)

    def step(self) -> None:
        self.collect()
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
        self._leave()
        self.emit("landed", reason=self.homeward)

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
        self.wide_at.append((seen, self.drone.t))
        shares = {name: round(float((classes == i).sum() / max(shown.sum(), 1)), 2) for i, name in enumerate(CLASSES)}
        self.emit("photo", id=frame.index, x=frame.x, y=frame.y, w=frame.width_m, h=frame.height_m, altitude=frame.altitude,
                  why="wide", sightings=[], cover=shares)
        self.drop_order()  # choose again, now that the ground is known

    def _look_for_people(self, frame: Frame, stop: Stop) -> None:
        """Stage two, low down: the person detector on every photo, and a decision about each thing it sees."""
        if stop.why == "own":
            self.low_spots.append((frame.x, frame.y))
            for place in self._targets_at(frame.x, frame.y):
                stay = self._stays.setdefault(place, Stay(place))
                stay.photos, stay.leaving = stay.photos + 1, False
        high, wide = frame.image.shape[:2]
        sightings, unsure = [], []
        for found in self.detector.detect(frame):
            # someone cut off by the edge can be placed just outside the photo: keep them in it
            px, py = min(max(found.px, 1), wide - 1), min(max(found.py, 1), high - 1)
            seen = (*frame.to_world(px, py), found.score, px, py, max(found.w, found.h))
            if found.score >= max(self.rules.reject_below, self.cut if self.judge else 0.0):
                sightings.append(seen)
            elif self.judge and found.score >= self.judge.floor:
                unsure.append(seen)
        close = frame.altitude <= self._allowed(self.rules.look_altitudes_m[0]) + 0.5
        # an unsure spot near a lead, or near someone clear in this photo, is the same person seen again. But a lead that
        # was ruled out, or that this closer look may rule out, hides nobody: the judge gets the spot
        known = [v for v in self.leads if v.status in ("confirmed", "unsure") or (v.status == "open" and not close)]
        unsure = [u for u in unsure if self._near(known, u[0], u[1]) is None
                  and all(math.dist(u[:2], s[:2]) > self.rules.same_place_m for s in sightings)]
        # with a judge, a photo counts for what the judge and detector spot together once the verdicts are in
        chance = (self.alone if unsure else self.map.sight).chance(frame.gsd)
        self.map.add_look(frame.x, frame.y, frame.width_m, frame.height_m, chance)
        if unsure:
            self._ask_judge(frame, unsure)
        self.emit("photo", id=frame.index, x=frame.x, y=frame.y, w=frame.width_m, h=frame.height_m,
                  altitude=frame.altitude, why=stop.why,
                  sightings=[{"px": px, "py": py, "size": size, "score": score} for _, _, score, px, py, size in sightings])

        shown = {}  # lead -> what this photo shows of it
        for seen, lead in self._who_is_who(sightings):
            x, y, score = seen[:3]
            clear = score >= self.rules.sure_above
            if lead is None:
                fresh = score >= self.rules.ignore_below
            else:  # what was ruled out is taken up again once it would be reported without a closer look
                fresh = lead.status == "rejected" and (clear or (close and score >= self.rules.confirm_above))
            if fresh:
                lead = self._take_up(lead, x, y, score, frame, frame.t)
                if clear:
                    self._settle(lead, "confirmed", f"Clear from {frame.altitude:.0f} m.")
                elif not close:
                    lead.note = f"Seen from {frame.altitude:.0f} m. Going down for a closer look."
                    self._tell(lead)
            if lead:
                shown[lead.id] = seen
        if close:
            for lead in self.leads:
                if lead.status == "open" and frame.contains(lead.x, lead.y):
                    self._judge(lead, frame, shown.get(lead.id))

        if stop.why == "own" and self.task:
            self.task.spots.pop(0)
            self.task.taken += 1
            if not self.task.spots:
                self._finish("done")

    def _who_is_who(self, sightings: list[tuple]) -> list[tuple[tuple, Lead | None]]:
        """The people in one photo, each with the lead it is, or None for somebody new. Boxes closer than `apart_m` are
        one person. A lead is at most one of the people, nearest first, so two side by side stay two. What was ruled
        out stands for its own spot only, not for the ground round it."""
        people: list[tuple] = []
        for seen in sorted(sightings, key=lambda s: -s[2]):
            if all(math.dist(seen[:2], other[:2]) >= self.rules.apart_m for other in people):
                people.append(seen)
        pairs = sorted((math.dist(seen[:2], (v.x, v.y)), i, v.id) for i, seen in enumerate(people) for v in self.leads)
        found: dict[int, int] = {}  # person in the photo -> lead
        for far, i, lead in pairs:
            reach = self.rules.apart_m if self.leads[lead].status == "rejected" else self.rules.same_place_m
            if far <= reach and i not in found and lead not in found.values():
                found[i] = lead
        return [(seen, self.leads[found[i]] if i in found else None) for i, seen in enumerate(people)]

    def _take_up(self, ruled_out: Lead | None, x: float, y: float, score: float, frame: Frame, t: float) -> Lead:
        """A new lead, or one that was ruled out and is seen again: that one starts afresh from this photo."""
        lead = Lead(ruled_out.id if ruled_out else len(self.leads), x, y, score, frame.index, t,
                    wearing=clothing(frame, x, y), first_photo=frame.index)
        self.leads[lead.id:lead.id + 1] = [lead]
        return lead

    def _ask_judge(self, frame: Frame, unsure: list[tuple]) -> None:
        picture, chosen = sheet(frame.image, frame.gsd, [Spot(px, py, score) for _, _, score, px, py, _ in unsure])
        spots = [(*frame.to_world(spot.x, spot.y), spot.score) for spot in chosen]
        places = {p for x, y, _ in [(frame.x, frame.y, 0), *spots] for p in self._targets_at(x, y)}
        self.calls.append(Call(self._judge_pool.submit(self.judge.judge, picture, len(chosen)), frame.index, spots, places))
        self.emit("judge_asked", photo=frame.index, spots=len(chosen), dropped=len(unsure) - len(chosen))

    def collect(self) -> None:
        """Take in the verdicts that have come back. A person becomes an unsure sighting, as the detector's own
        unsure ones do; not a person and cannot tell are dropped. A call that failed leaves its photo as if no
        judge had looked."""
        for call in [c for c in self.calls if c.verdicts.done()]:
            self.calls.remove(call)
            frame = self.photos[call.photo]
            try:
                answers, usage = call.verdicts.result()
            except Exception as error:  # noqa: BLE001 - whatever went wrong, the drone flies on without this verdict
                self.emit("judged", photo=call.photo, failed=str(error)[:200])
                continue
            self.judge_usage.append(usage)
            self.map.add_credit(frame.x, frame.y, frame.width_m, frame.height_m, self.map.sight.chance(frame.gsd))
            for (x, y, score), answer in zip(call.spots, answers):
                if answer == "person" and self._near([v for v in self.leads if v.status != "rejected"], x, y) is None:
                    lead = self._take_up(self._near(self.leads, x, y), x, y, score, frame, self.drone.t)
                    self._settle(lead, "unsure", f"Second look at a cut-out from {frame.altitude:.0f} m: a person.")
            self.emit("judged", photo=call.photo, answers=list(answers))
        self._report_left()

    def _judge(self, lead: Lead, frame: Frame, shown: tuple | None) -> None:
        """Weigh one closer look at a lead, and what it showed of it, together with any before it."""
        lead.looks.append(shown[2] if shown else 0.0)
        lead.photo_id = frame.index
        if shown:
            lead.x, lead.y = shown[:2]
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
            self._sighting(lead)

    def _sighting(self, lead: Lead) -> None:
        """Somebody was seen. That is news for the rescue team whoever it is, and evidence for the search: it is
        weighed against how many people who are not missing turn up in photos of this place."""
        frame = self.photos[lead.first_photo]
        place = self._place_at(lead.x, lead.y)
        here = self.choose.places.get(place, (0.0, 0.0, 0.0, 0.0))
        inside = lambda x, y: here[0] <= x <= here[2] and here[1] <= y <= here[3]  # noqa: E731
        before = sum(s.place == place for s in self.sightings)
        photos = sum(inside(x, y) for x, y in self.low_spots)
        half_w, half_h = frame.width_m / 2, frame.height_m / 2
        sighting = Sighting(f"S{len(self.sightings) + 1}", lead, place,
                            (frame.x - half_w, frame.y - half_h, frame.x + half_w, frame.y + half_h),
                            self.map.sight.chance(frame.gsd), (1 + before) / (self.others_in + photos))
        self.sightings.append(sighting)
        self.case.add_sighting(sighting.name)
        for place in self._targets_at(lead.x, lead.y):
            self._stays.setdefault(place, Stay(place)).sightings.append(sighting.name)
        self.sync()
        what = "one person" if lead.status == "confirmed" else "possibly a person"
        words = ", ".join(filter(None, (what, lead.wearing and f"{lead.wearing} clothes", self.where(lead.x, lead.y))))
        self.news.append(step.Sighting(sighting.name, words, {k: v for k, v in sighting.likely.items() if v >= 0.05}))
        self.wake = self.wake or max(sighting.likely.values(), default=0) >= WORTH_A_STEP
        self.emit("sighting", name=sighting.name, lead=lead.id, place=place, likely=sighting.likely)

    def _place_at(self, x: float, y: float) -> str:
        """The named place a point is in, or the nearest one."""
        def away(box: Box) -> float:
            return math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))
        places = self.choose.places
        return min(places, key=lambda n: (away(places[n]), (places[n][2] - places[n][0]) * (places[n][3] - places[n][1])), default="")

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
            return f"{what}: {self.label(t.name)}, {t.taken} of {t.photos} photos taken"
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
        return float((self.map.weight * self.map.more(chance)).sum()) > 1e-3

    def _pose(self) -> None:
        d = self.drone
        why = "home" if self.homeward else self._stop.why if self._stop else "own"
        self.emit("pose", x=d.x, y=d.y, altitude=d.altitude, battery=d.battery,
                  to_get_home=d.return_cost(d.x, d.y, d.altitude) + d.spec.reserve_s, why=why)


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
