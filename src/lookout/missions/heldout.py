"""Held-out flood missions on the Canoas map, made by code from a seed, so that nobody tuned the flow on them.

Each mission puts 3 to 6 missing people, in 2 to 4 groups, on open dry ground inside the named places, and writes
the brief and the field reports from phrase lists written once, by hand, before any mission was made. About one
group in five is in no report at all. Every report carries its key: what a perfect reader would change in the case
file on reading it, and nothing it could not know yet. The flight never sees the key. The perfect reader
(commanders.KeyCommander) and the scorer do.

Kinds of report, each with its key:
  clear        where a group is, by the place's name or only by what it looks like      target, likely
  hearsay      the same, as a guess                                                      target, possible
  late         a clear report that comes after four minutes                              target, likely
  corrected    a wrong place first, put right one to three minutes later                 target; then take back, target
  clothes      a clear report without clothes, the colours later                         target; then wears
  brief        the brief itself says where a group stayed                                target from report 0
  rescue       a group the brief names is picked up: a real rescue the team has on file  safe
  empty        a place searched and nobody left there                                    cleared
  other        other people picked up, not the missing (the trap Sonnet once fell into)  nothing
  hint         a general remark that names no place                                      nothing

    python -m lookout.missions.heldout missions/heldout 50     # writes the set, checks it and prints its fingerprint
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np

from ..agent.intel import words
from ..aircraft import Camera, DroneSpec
from ..geometry import inside
from ..paths import ROOT
from ..simulator.body import WEARING
from ..simulator.drone import SimulatedDrone
from ..simulator.people import open_ground
from ..vision.scout import CLASSES, ColourScout
from .scenarios import bare_ground

MAP = "canoas"
FIRST_SEED = 7001  # the set is seeds 7001 onwards; anything tried while writing this file used other seeds
LEFT_OUT = {"sports field", "east end of the dyke"}  # all under water; the rescue base
COLOURS = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "white",
    "black",
    "brown",
)  # the ones simulator/figures.py can paint
POSES = ("lying", "sitting", "standing")

# Per place: phrases that use its name (the keyword rules can match them) and phrases that only describe it, which a
# reader has to match with what the map says about the place. Checked below: the first kind holds every word of the
# name, the second does not.
PHRASES = {
    "dyke road, eastern part": (
        ["on the eastern part of the dyke road"],
        ["on the embankment, not far before the rescue base", "on the raised dirt road, the stretch nearest the base"],
    ),
    "dyke road, middle part": (
        ["on the middle part of the dyke road"],
        ["halfway along the embankment", "on the raised dirt road, about halfway along"],
    ),
    "dyke road, western part": (
        ["on the western part of the dyke road"],
        ["at the far end of the embankment, away from the base", "where the raised dirt road ends in the west"],
    ),
    "fan streets": (
        ["in the fan streets"],
        [
            "among the small houses north of the big traffic island",
            "in the little streets that spread out north of the oval island",
        ],
    ),
    "round garden": (
        ["by the round garden"],
        ["under the big trees on the oval traffic island", "on the traffic island full of trees"],
    ),
    "park with football pitches": (
        ["in the park with the football pitches"],
        ["by the fenced sports pitches on the east side", "in the flooded park beside the long grey buildings"],
    ),
    "arched hall": (
        ["at the arched hall"],
        ["by the big hall with the curved white roof", "on the curved roof of the big hall in the east"],
    ),
    "main avenue": (
        ["on the main avenue"],
        ["outside the shops on the wide avenue through the middle", "on the big flooded avenue with the shops"],
    ),
    "rusty roof": (
        ["on the rusty roof"],
        ["on the warehouse with the red metal roof", "on the big red metal roof north of the shops"],
    ),
    "apartment blocks": (
        ["in the apartment blocks"],
        ["in the grey blocks of flats", "on the flat roofs of the grey flats"],
    ),
    "U-shaped building": (
        ["at the U-shaped building"],
        ["at the long low building around the flooded yard", "by the long low building just east of the flats"],
    ),
    "white building": (
        ["on the white building"],
        [
            "on the roof of the biggest building, between the solar panels",
            "on the largest building, the one covered in solar panels",
        ],
    ),
    "blue roof": (
        ["on the blue roof"],
        ["on the hall with the blue solar panels in the south-west", "by the raised car park in the south-west"],
    ),
    "southern fan streets": (
        ["in the southern fan streets"],
        [
            "among the houses on the slanting streets south of the traffic island",
            "in the streets south of the oval island",
        ],
    ),
}

# Groups: the name a reader might give them, how a report first mentions them, how it mentions them again, how many.
GROUPS = [
    ("guard", "the night guard", "the guard", 1),
    ("nurse", "a nurse from the clinic", "the nurse", 1),
    ("shop owner", "the owner of a shop", "the shop owner", 1),
    ("fisherman", "an old fisherman", "the fisherman", 1),
    ("driver", "a delivery driver", "the driver", 1),
    ("teacher", "a teacher", "the teacher", 1),
    ("neighbour", "an elderly neighbour", "the neighbour", 1),
    ("mechanic", "a mechanic", "the mechanic", 1),
    ("couple", "an old couple", "the old couple", 2),
    ("brothers", "two brothers", "the brothers", 2),
    ("mother and son", "a mother and her son", "the mother and her son", 2),
    ("workers", "two workers", "the two workers", 2),
    ("sisters", "two sisters", "the sisters", 2),
    ("friends", "two friends", "the two friends", 2),
    ("family", "a family of three", "the family", 3),
]
OTHERS_SAVED = {
    "brothers": "children",
    "sisters": "children",
    "mother and son": "children",
    "family": "children",
    "couple": "elderly people",
    "neighbour": "elderly people",
    "fisherman": "elderly people",
}
SOURCES = [
    "Fire service",
    "Neighbour",
    "Radio operator",
    "Boat crew",
    "Police",
    "Civil defence",
    "Caller",
    "Relative",
    "Bus driver",
    "Volunteer",
    "Hospital",
    "Church helper",
]
NUMBERS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}


def _check_phrases(names: set[str]) -> None:
    assert set(COLOURS) <= set(WEARING), "every colour can be painted"
    assert set(PHRASES) == names - LEFT_OUT, "every place a person can be in has phrases"
    for name, (exact, vague) in PHRASES.items():
        need = set(words(name))
        assert all(need <= set(words(p)) for p in exact), name
        assert not any(set(words(other)) <= set(words(p)) for p in vague for other in names), name


class Ground:
    """Where a missing person can be put: open dry ground inside a place, away from the real residents, outside the
    no-fly area and near enough for the drone to get there and back with room to spare."""

    def __init__(self, root: Path) -> None:
        self.chart = json.loads((root / "missions" / "maps" / f"{MAP}.json").read_text())
        _check_phrases({p["name"] for p in self.chart["places"]})
        self.boxes = {p["name"]: p["box"] for p in self.chart["places"] if p["name"] not in LEFT_OUT}
        bare = bare_ground(root / self.chart["image"], self.chart.get("gsd"))
        self.width_m, self.height_m = bare.width_m, bare.height_m
        self.open, self.cell = open_ground(bare, 5.0)
        small = bare.image.small(round(self.width_m / 0.6))
        self.water = ColourScout().analyse(small, self.width_m / small.shape[1]) == CLASSES.index("water")
        self.residents = np.array(self.chart["bystanders"])
        spec = DroneSpec(battery_s=600.0, **self.chart.get("drone", {}))
        self.drone = SimulatedDrone(
            bare,
            spec,
            Camera(**self.chart.get("camera", {})),
            tuple(self.chart["home"]),
            tuple(tuple(b) for b in self.chart.get("no_fly", ())),
        )
        self.spare = spec.battery_s - spec.reserve_s

    def ok(self, x: float, y: float) -> bool:
        i, j = int(y / self.cell), int(x / self.cell)
        if not (0 <= i < self.open.shape[0] and 0 <= j < self.open.shape[1] and self.open[i, j]):
            return False
        wi, wj = int(y / self.height_m * self.water.shape[0]), int(x / self.width_m * self.water.shape[1])
        if self.water[max(wi - 2, 0) : wi + 3, max(wj - 2, 0) : wj + 3].any():  # nobody within about 1.5 m of water
            return False
        if any(inside(box, x, y) for box in self.chart.get("no_fly", ())):
            return False
        if np.hypot(*(self.residents - (x, y)).T).min() <= 10:
            return False
        return 2 * self.drone.return_cost(x, y, 40) < self.spare

    def group(self, rng: random.Random, place: str, size: int) -> list[tuple[float, float]] | None:
        """Spots for a group that keeps together: 1.5 to 6 m apart, all inside the place."""
        x0, y0, x1, y1 = self.boxes[place]
        within = x0 + 2, y0 + 2, x1 - 2, y1 - 2
        for _ in range(400):
            first = (round(rng.uniform(x0 + 2, x1 - 2), 1), round(rng.uniform(y0 + 2, y1 - 2), 1))
            if not self.ok(*first):
                continue
            spots = [first]
            for _ in range(80):
                if len(spots) == size:
                    return spots
                angle, far = rng.uniform(0, 2 * math.pi), rng.uniform(1.5, 6)
                p = (round(first[0] + far * math.cos(angle), 1), round(first[1] + far * math.sin(angle), 1))
                if inside(within, *p) and self.ok(*p) and all(1.5 <= math.dist(p, q) <= 6 for q in spots):
                    spots.append(p)
            if len(spots) == size:
                return spots
        return None


@dataclass
class MadeUpGroup:
    """People who are missing together."""

    name: str  # what a reader might call them
    first: str  # how a report first mentions them
    again: str  # and how it mentions them again
    size: int
    place: str
    spots: list[tuple[float, float]] = field(default_factory=list)
    wearing: list[str] = field(default_factory=list)
    kind: str = "unknown"  # the kind of report that tells of them, or "unknown" for none
    in_brief: bool = False

    @property
    def be(self) -> str:
        return "is" if self.size == 1 else "are"

    @property
    def dressed(self) -> str:
        worn = sorted(set(self.wearing))
        if self.size == 1 or len(worn) > 1:
            return f"wearing {' and '.join(worn)}"
        return f"both in {worn[0]}" if self.size == 2 else f"all in {worn[0]}"

    def mentioned_as(self) -> str:
        """How a report speaks of them, given whether the brief has done so already."""
        return self.again if self.in_brief else self.first

    def target(self, place: str | None = None, strength: str = "likely") -> dict:
        return {"person": self.name, "place": place or self.place, "strength": strength}

    def person(self, colours: bool = False) -> dict:
        return {
            "person": self.name,
            "how_many": self.size,
            "wears": sorted(set(self.wearing)) if colours else [],
            "status": None,
        }


def _key(**changes: list) -> dict:
    """What a perfect reader changes on reading one report."""
    return {"people": [], "targets": [], "retract": [], "cleared": [], **changes}


class _Maker:
    """Makes up one mission. The order in which the dice are rolled is part of the test set: any change to it gives
    other missions, and the set is frozen (tests/test_heldout.py)."""

    def __init__(self, seed: int, ground: Ground) -> None:
        self.seed, self.rng = seed, random.Random(seed)
        self.reports: list[dict] = []  # each: t, source, text, key, and an id used to point at it before the numbering
        self.brief_key = _key()
        chosen, spare = self._choose_groups()
        self.empty = list(ground.boxes)  # places with nobody missing in them, once the groups have theirs
        self.rng.shuffle(self.empty)
        self.groups = [self._put(ground, *group) for group in chosen]
        self._choose_kinds()
        self.sources = self.rng.sample(SOURCES, len(SOURCES))
        for group in self.groups:
            self._tell_of(group)
        self.rescued = self._rescue(spare) if self.rng.random() < 0.35 else None
        self._tell_of_empty_places()
        self._tell_of_others()
        if not self.reports:  # the first report always comes at the start; here it is one that names no place
            self._report(0, "Most people who stayed behind climbed onto roofs or the embankment.", _key())

    # ----------------------------------------------------------- who and where

    def _choose_groups(self) -> tuple[list[tuple], tuple]:
        """2 to 4 groups on the map, 3 to 6 people in all, and a spare one that may be rescued before the drone finds
        it."""
        while True:
            count = self.rng.choice((2, 3, 3, 4))
            chosen = self.rng.sample(GROUPS, count + 1)
            if 3 <= sum(size for *_, size in chosen[:count]) <= 6:
                return chosen[:count], chosen[count]

    def _put(self, ground: Ground, name: str, first: str, again: str, size: int) -> MadeUpGroup:
        """Put a group in the first empty place that has room for it."""
        for place in self.empty:
            if spots := ground.group(self.rng, place, size):
                self.empty.remove(place)
                return MadeUpGroup(name, first, again, size, place, spots, [self.rng.choice(COLOURS) for _ in spots])
        raise RuntimeError(f"seed {self.seed}: no room for {name}")

    def _choose_kinds(self) -> None:
        for group in self.groups:
            group.kind = self.rng.choices(
                ("unknown", "clear", "hearsay", "late", "corrected", "clothes", "brief"), (20, 22, 8, 15, 15, 10, 10)
            )[0]
        if all(group.kind == "unknown" for group in self.groups):  # a mission with no clue at all is not worth flying
            self.groups[0].kind = "clear"

    # ----------------------------------------------------------- the reports

    def _report(self, t: float, text: str, key: dict, rescue: bool = False) -> int:
        number = len(self.reports)
        self.reports.append(
            {
                "id": number,
                "t": round(t),
                "source": self.sources[number % len(self.sources)],
                "text": text,
                "rescue": rescue,
                "key": key,
            }
        )
        return number

    def _where(self, place: str) -> str:
        """A place by its name, or only by what it looks like."""
        exact, vague = PHRASES[place]
        return self.rng.choice(exact if self.rng.random() < 0.5 else vague)

    def _tell_of(self, group: MadeUpGroup) -> None:
        """Whatever the brief and the reports say of one group."""
        kind = group.kind
        group.in_brief = kind in ("corrected", "brief") or (kind != "unknown" and self.rng.random() < 0.4)
        if group.in_brief:
            self.brief_key["people"].append(group.person())
        if kind in ("clear", "late", "hearsay"):
            self._one_report(group)
        elif kind == "corrected":
            self._wrong_place_first(group)
        elif kind == "clothes":
            self._clothes_later(group)
        elif kind == "brief":
            self.brief_key["targets"].append(group.target())

    def _one_report(self, group: MadeUpGroup) -> None:
        rng = self.rng
        t = rng.uniform(240, 420) if group.kind == "late" else rng.uniform(0, 200)
        colours, strength, who = rng.random() < 0.5, "likely", group.mentioned_as()
        if group.kind == "hearsay":
            colours, strength = False, "possible"
            text = f"A neighbour thinks {who} may have gone {self._where(group.place)}."
        else:
            text = rng.choice(
                [
                    "{Who} {be} stuck {where}{dress}.",
                    "We can see {who} waving {where}{dress}.",
                    "A message came through from {who}: still {where}{dress}.",
                ]
            )
            text = text.format(
                Who=who.capitalize(),
                who=who,
                be=group.be,
                where=self._where(group.place),
                dress=f", {group.dressed}" if colours else "",
            )
        news = not group.in_brief or colours
        self._report(
            t, text, _key(people=[group.person(colours)] if news else [], targets=[group.target(strength=strength)])
        )

    def _wrong_place_first(self, group: MadeUpGroup) -> None:
        rng = self.rng
        wrong = rng.choice(self.empty)
        t = rng.uniform(0, 150)
        first = self._report(
            t,
            f"{group.again.capitalize()} {group.be} {self._where(wrong)}, a neighbour told us.",
            _key(targets=[group.target(wrong)]),
        )
        self._report(
            t + rng.uniform(60, 200),
            f"Correction about {group.again}: the neighbour mixed up the buildings. "
            f"They are {self._where(group.place)}, not there.",
            _key(retract=[first], targets=[group.target()]),
        )

    def _clothes_later(self, group: MadeUpGroup) -> None:
        t = self.rng.uniform(0, 200)
        self._report(
            t,
            f"{group.mentioned_as().capitalize()} {group.be} {self._where(group.place)}.",
            _key(people=[] if group.in_brief else [group.person()], targets=[group.target()]),
        )
        self._report(
            t + self.rng.uniform(60, 200),
            f"A relative called back about {group.again}: they are {group.dressed}.",
            _key(people=[group.person(colours=True)]),
        )

    def _rescue(self, spare: tuple) -> MadeUpGroup:
        """A group the brief names, picked up by a boat before the drone finds them: a real rescue, on the team's
        records."""
        group = MadeUpGroup(*spare, place=self.rng.choice(self.empty))
        self.brief_key["people"].append(group.person())
        self.brief_key["targets"].append(group.target())
        self._report(
            self.rng.uniform(30, 300),
            f"We have just picked up {group.again}. "
            f"{'All of them are' if group.size > 1 else 'They are'} safe with us.",
            _key(people=[{**group.person(), "how_many": None, "status": "safe"}]),
            rescue=True,
        )
        return group

    def _tell_of_empty_places(self) -> None:
        rng = self.rng
        empty = [place for place in self.empty if not self.rescued or place != self.rescued.place]
        for place in rng.sample(empty, rng.choice((0, 1, 1, 2))):
            t = rng.uniform(0, 300)
            text = rng.choice(
                [
                    "Our boats went through {} this morning. Nobody is left there.",
                    "We searched {} an hour ago and found nobody.",
                ]
            )
            self._report(t, text.format(self._where(place)), _key(cleared=[place]))

    def _tell_of_others(self) -> None:
        """Reports that change nothing: other people picked up, and a general remark."""
        rng = self.rng
        kin = [OTHERS_SAVED[group.name] for group in self.groups if group.name in OTHERS_SAVED]
        if kin and rng.random() < 0.5:
            t = rng.uniform(60, 360)
            self._report(
                t,
                f"We have picked up some other {rng.choice(kin)} {self._where(rng.choice(self.empty))}. "
                "They are safe with us.",
                _key(),
            )
        if rng.random() < 0.3:
            t = rng.uniform(0, 300)
            self._report(
                t,
                rng.choice(
                    [
                        "Most people who stayed behind climbed onto roofs or the embankment.",
                        "The water is still rising in the lower streets.",
                    ]
                ),
                _key(),
            )

    # ----------------------------------------------------------- the finished mission

    def mission(self) -> dict:
        missing = sum(group.size for group in self.groups) + (self.rescued.size if self.rescued else 0)
        brief = self._brief(missing)
        reports = self._numbered_reports()
        people = [
            {
                "x": x,
                "y": y,
                "pose": self.rng.choice(POSES),
                "wearing": colour,
                "about": f"{group.name} at {group.place} ({group.kind})",
                "group": group.name,
                "mentioned": group.kind != "unknown",
            }
            for group in self.groups
            for (x, y), colour in zip(group.spots, group.wearing)
        ]
        return {
            "title": f"Canoas, held out: {self.seed}",
            "map": MAP,
            "seed": self.seed,
            "missing": missing,
            "brief": brief,
            "brief_key": self.brief_key,
            "reports": reports,
            "people": people,
            "decoys": 60,
            "made_by": "lookout.heldout",
        }

    def _brief(self, missing: int) -> str:
        named = [group for group in self.groups if group.in_brief]
        told = [
            f"{g.first.capitalize()} stayed behind {self._where(g.place)}."
            if g.kind == "brief"
            else f"{g.first.capitalize()} {g.be} missing."
            for g in named
        ]
        if self.rescued:
            g = self.rescued
            told.append(f"{g.first.capitalize()} {'was' if g.size == 1 else 'were'} last seen {self._where(g.place)}.")
            named.append(g)
        self.rng.shuffle(told)
        rest = missing - sum(group.size for group in named)
        if rest and named:
            told.append(f"We know nothing about the other {rest}.")
        elif rest:
            told.append("")
        return " ".join(
            [
                "The dyke failed and the neighbourhood is under water.",
                f"{NUMBERS[missing]} {'person is' if missing == 1 else 'people are'} missing.",
                *told,
                "Find as many as you can before the battery runs out.",
            ]
        ).replace("  ", " ")

    def _numbered_reports(self) -> list[dict]:
        """The reports in the order they come in, numbered from 1, the first at the start of the mission."""
        reports = sorted(self.reports, key=lambda report: report["t"])
        reports[0]["t"] = 0
        number = {report["id"]: i for i, report in enumerate(reports, 1)}
        return [
            {
                "t": r["t"],
                "source": r["source"],
                "text": r["text"],
                **({"rescue": True} if r["rescue"] else {}),
                "key": {**r["key"], "retract": [number[i] for i in r["key"]["retract"]]},
            }
            for r in reports
        ]


def make(seed: int, ground: Ground) -> dict:
    """One mission, the same every time for the same seed."""
    return _Maker(seed, ground).mission()


class _MissionCheck:
    """Looks for everything that would make a mission unfair or impossible."""

    def __init__(self, mission: dict, ground: Ground) -> None:
        self.mission, self.ground, self.people = mission, ground, mission["people"]
        self.sizes = Counter(person["group"] for person in self.people)
        self.keys = [mission["brief_key"], *(report["key"] for report in mission["reports"])]  # by report number

    def _is_in(self, person: dict, place: str) -> bool:
        return inside(self.ground.boxes[place], person["x"], person["y"])

    def _anybody_in(self, place: str) -> bool:
        return any(self._is_in(person, place) for person in self.people)

    def problems(self) -> list[str]:
        found = [*self._setting()]
        for number, key in enumerate(self.keys):
            found += [*self._targets(number, key), *self._people(number, key)]
        return [*found, *self._whole()]

    def _setting(self) -> Iterator[str]:
        times = [report["t"] for report in self.mission["reports"]]
        if not times or times != sorted(times) or times[0] != 0:
            yield "reports are not in time order from 0"
        if not 3 <= len(self.people) <= 6:
            yield f"{len(self.people)} people"
        for person in self.people:
            if not self.ground.ok(person["x"], person["y"]):
                yield f"{person['about']}: not on open dry ground the drone can reach, away from residents"

    def _targets(self, number: int, key: dict) -> Iterator[str]:
        """What one report says of places."""
        for earlier in key["retract"]:
            if not 0 < earlier < number:
                yield f"report {number} takes back report {earlier}, which is not earlier"
        wrong = any(number in other["retract"] for other in self.keys)
        for target in key["targets"]:
            who, place = target["person"], target["place"]
            if not wrong and not all(self._is_in(p, place) for p in self.people if p["group"] == who):
                yield f"report {number} puts {who} at {place}, where they are not"
            if wrong and self._anybody_in(place):
                yield f"report {number}'s wrong place has somebody in it"
        for place in key["cleared"]:
            if self._anybody_in(place):
                yield f"report {number} clears {place}, where somebody is"

    def _people(self, number: int, key: dict) -> Iterator[str]:
        """What one report says of people."""
        rescue = number > 0 and self.mission["reports"][number - 1].get("rescue")
        for change in key["people"]:
            who = change["person"]
            if change["status"] == "safe" and (who in self.sizes or not rescue):
                yield f"report {number} makes {who} safe"
            if change["wears"] and set(change["wears"]) != {p["wearing"] for p in self.people if p["group"] == who}:
                yield f"report {number} gets {who}'s clothes wrong"

    def _whole(self) -> Iterator[str]:
        """What only shows when all the reports are taken together."""
        targets = [target for key in self.keys for target in key["targets"]]
        changes = [change for key in self.keys for change in key["people"]]
        for p in self.people:
            if p["mentioned"] != any(t["person"] == p["group"] and self._is_in(p, t["place"]) for t in targets):
                yield f"{p['about']}: mentioned is wrong"
        said = {change["person"]: change["how_many"] for change in changes if change["how_many"]}
        if sum(said.values()) > self.mission["missing"]:
            yield "more people named than are missing"
        if any(said.get(group, size) != size for group, size in self.sizes.items()):
            yield "a group's size is given wrong"
        rescued = {change["person"] for change in changes if change["status"] == "safe"}
        if not {change["person"] for change in changes} <= self.sizes.keys() | rescued:
            yield "a name that belongs to nobody"
        for a, b in permutations(self.people, 2):
            if a["group"] != b["group"] and math.dist((a["x"], a["y"]), (b["x"], b["y"])) < 10:
                yield "two groups within 10 m"


def problems(mission: dict, ground: Ground) -> list[str]:
    """Everything that would make a mission unfair or impossible; an empty list for a good one."""
    return _MissionCheck(mission, ground).problems()


def fingerprint(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.json")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def write(folder: Path, count: int, root: Path = ROOT) -> str:
    ground = Ground(root)
    folder.mkdir(parents=True, exist_ok=True)
    for seed in range(FIRST_SEED, FIRST_SEED + count):
        mission = make(seed, ground)
        if wrong := problems(mission, ground):
            raise RuntimeError(f"seed {seed}: {wrong}")
        (folder / f"heldout-{seed}.json").write_text(json.dumps(mission, indent=1) + "\n")
    return fingerprint(folder)


@lru_cache(maxsize=1)
def ground(root: Path = ROOT) -> Ground:
    return Ground(root)


if __name__ == "__main__":
    print(write(Path(sys.argv[1]), int(sys.argv[2])))
