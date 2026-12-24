"""Held-out flood missions on the Canoas map, made by code from a seed, so that nobody tuned the flow on them.

Each mission puts 3 to 6 missing people, in 2 to 4 groups, on open dry ground inside the named places, and writes
the brief and the field reports from phrase lists written once, by hand, before any mission was made. About one
group in five is in no report at all. Every report carries its key: what a perfect reader would change in the case
file on reading it, and nothing it could not know yet. The flight never sees the key. The perfect reader
(planners.KeyReader) and the scorer do.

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

    python -m lookout.heldout missions/heldout 50     # writes the set, checks it and prints its fingerprint
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..agent.intel import words

MAP = "canoas"
FIRST_SEED = 7001  # the set is seeds 7001 onwards; anything tried while writing this file used other seeds
LEFT_OUT = {"sports field", "east end of the dyke"}  # all under water; the rescue base
COLOURS = ("red", "orange", "yellow", "green", "blue", "white", "black", "brown")  # the ones figures.py can paint
POSES = ("lying", "sitting", "standing")

# Per place: phrases that use its name (the keyword rules can match them) and phrases that only describe it, which a
# reader has to match with what the map says about the place. Checked below: the first kind holds every word of the
# name, the second does not.
PHRASES = {
    "dyke road, eastern part": (["on the eastern part of the dyke road"],
                                ["on the embankment, not far before the rescue base", "on the raised dirt road, the stretch nearest the base"]),
    "dyke road, middle part": (["on the middle part of the dyke road"],
                               ["halfway along the embankment", "on the raised dirt road, about halfway along"]),
    "dyke road, western part": (["on the western part of the dyke road"],
                                ["at the far end of the embankment, away from the base", "where the raised dirt road ends in the west"]),
    "fan streets": (["in the fan streets"],
                    ["among the small houses north of the big traffic island", "in the little streets that spread out north of the oval island"]),
    "round garden": (["by the round garden"], ["under the big trees on the oval traffic island", "on the traffic island full of trees"]),
    "park with football pitches": (["in the park with the football pitches"],
                                   ["by the fenced sports pitches on the east side", "in the flooded park beside the long grey buildings"]),
    "arched hall": (["at the arched hall"], ["by the big hall with the curved white roof", "on the curved roof of the big hall in the east"]),
    "main avenue": (["on the main avenue"], ["outside the shops on the wide avenue through the middle", "on the big flooded avenue with the shops"]),
    "rusty roof": (["on the rusty roof"], ["on the warehouse with the red metal roof", "on the big red metal roof north of the shops"]),
    "apartment blocks": (["in the apartment blocks"], ["in the grey blocks of flats", "on the flat roofs of the grey flats"]),
    "U-shaped building": (["at the U-shaped building"],
                          ["at the long low building around the flooded yard", "by the long low building just east of the flats"]),
    "white building": (["on the white building"],
                       ["on the roof of the biggest building, between the solar panels", "on the largest building, the one covered in solar panels"]),
    "blue roof": (["on the blue roof"], ["on the hall with the blue solar panels in the south-west", "by the raised car park in the south-west"]),
    "southern fan streets": (["in the southern fan streets"],
                             ["among the houses on the slanting streets south of the traffic island", "in the streets south of the oval island"]),
}

# Groups: the name a reader might give them, how a report first mentions them, how it mentions them again, how many.
GROUPS = [
    ("guard", "the night guard", "the guard", 1), ("nurse", "a nurse from the clinic", "the nurse", 1),
    ("shop owner", "the owner of a shop", "the shop owner", 1), ("fisherman", "an old fisherman", "the fisherman", 1),
    ("driver", "a delivery driver", "the driver", 1), ("teacher", "a teacher", "the teacher", 1),
    ("neighbour", "an elderly neighbour", "the neighbour", 1), ("mechanic", "a mechanic", "the mechanic", 1),
    ("couple", "an old couple", "the old couple", 2), ("brothers", "two brothers", "the brothers", 2),
    ("mother and son", "a mother and her son", "the mother and her son", 2), ("workers", "two workers", "the two workers", 2),
    ("sisters", "two sisters", "the sisters", 2), ("friends", "two friends", "the two friends", 2),
    ("family", "a family of three", "the family", 3),
]
OTHERS_SAVED = {"brothers": "children", "sisters": "children", "mother and son": "children", "family": "children",
                "couple": "elderly people", "neighbour": "elderly people", "fisherman": "elderly people"}
SOURCES = ["Fire service", "Neighbour", "Radio operator", "Boat crew", "Police", "Civil defence", "Caller", "Relative",
           "Bus driver", "Volunteer", "Hospital", "Church helper"]
NUMBERS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}


def _check_phrases(names: set[str]) -> None:
    from .figures import WEARING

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
        from ..vision.scout import CLASSES, ColourScout
        from .scenarios import _ground
        from .scene import _open_ground
        from .sim import Camera, Drone, DroneSpec

        self.chart = json.loads((root / "missions" / "maps" / f"{MAP}.json").read_text())
        _check_phrases({p["name"] for p in self.chart["places"]})
        self.boxes = {p["name"]: p["box"] for p in self.chart["places"] if p["name"] not in LEFT_OUT}
        bare = _ground(root / self.chart["image"], self.chart.get("gsd"))
        self.width_m, self.height_m = bare.width_m, bare.height_m
        self.open, self.cell = _open_ground(bare, 5.0)
        small = bare.image.small(round(self.width_m / 0.6))
        self.water = ColourScout().analyse(small, self.width_m / small.shape[1]) == CLASSES.index("water")
        self.residents = np.array(self.chart["bystanders"])
        spec = DroneSpec(battery_s=600.0, **self.chart.get("drone", {}))
        self.drone = Drone(bare, spec, Camera(**self.chart.get("camera", {})), tuple(self.chart["home"]),
                           tuple(tuple(b) for b in self.chart.get("no_fly", ())))
        self.spare = spec.battery_s - spec.reserve_s

    def ok(self, x: float, y: float) -> bool:
        i, j = int(y / self.cell), int(x / self.cell)
        if not (0 <= i < self.open.shape[0] and 0 <= j < self.open.shape[1] and self.open[i, j]):
            return False
        wi, wj = int(y / self.height_m * self.water.shape[0]), int(x / self.width_m * self.water.shape[1])
        if self.water[max(wi - 2, 0):wi + 3, max(wj - 2, 0):wj + 3].any():  # nobody within about 1.5 m of water
            return False
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in self.chart.get("no_fly", ())):
            return False
        if np.hypot(*(self.residents - (x, y)).T).min() <= 10:
            return False
        return 2 * self.drone.return_cost(x, y, 40) < self.spare

    def group(self, rng: random.Random, place: str, size: int) -> list[tuple[float, float]] | None:
        """Spots for a group that keeps together: 1.5 to 6 m apart, all inside the place."""
        x0, y0, x1, y1 = self.boxes[place]
        inside = lambda p: x0 + 2 <= p[0] <= x1 - 2 and y0 + 2 <= p[1] <= y1 - 2  # noqa: E731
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
                if inside(p) and self.ok(*p) and all(1.5 <= math.dist(p, q) <= 6 for q in spots):
                    spots.append(p)
            if len(spots) == size:
                return spots
        return None


def make(seed: int, ground: Ground) -> dict:
    """One mission, the same every time for the same seed."""
    rng = random.Random(seed)
    while True:  # 2 to 4 groups on the map, 3 to 6 people in all
        count = rng.choice((2, 3, 3, 4))
        chosen = rng.sample(GROUPS, count + 1)  # one spare, for a group that is rescued before the flight finds them
        on_map, spare = chosen[:count], chosen[count]
        if 3 <= sum(g[3] for g in on_map) <= 6:
            break
    places = list(ground.boxes)
    rng.shuffle(places)
    groups = []
    for name, first, again, size in on_map:
        for place in list(places):
            spots = ground.group(rng, place, size)
            if spots:
                places.remove(place)
                break
        else:
            raise RuntimeError(f"seed {seed}: no room for {name}")
        groups.append({"name": name, "first": first, "again": again, "size": size, "place": place, "spots": spots,
                       "wearing": [rng.choice(COLOURS) for _ in spots]})
    empty = places  # places with nobody missing in them: for wrong guesses, searched places and the rescued group
    for g in groups:
        g["kind"] = rng.choices(("unknown", "clear", "hearsay", "late", "corrected", "clothes", "brief"),
                                (20, 22, 8, 15, 15, 10, 10))[0]
    if all(g["kind"] == "unknown" for g in groups):  # a mission with no clue at all is not worth flying
        groups[0]["kind"] = "clear"

    reports: list[dict] = []  # each: t, source, text, key, and an id used to point at it before the numbering
    named_in_brief: list[dict] = []
    brief_key = {"people": [], "targets": [], "retract": [], "cleared": []}
    sources = rng.sample(SOURCES, len(SOURCES))
    source = lambda: sources[len(reports) % len(sources)]  # noqa: E731

    def where(place: str, plain: bool | None = None) -> str:
        exact, vague = PHRASES[place]
        return rng.choice(exact if (rng.random() < 0.5 if plain is None else plain) else vague)

    def add(t: float, text: str, key: dict, rescue: bool = False) -> int:
        reports.append({"id": len(reports), "t": round(t), "source": source(), "text": text, "rescue": rescue,
                        "key": {"people": [], "targets": [], "retract": [], "cleared": [], **key}})
        return len(reports) - 1

    def person(g: dict, colours: bool = False) -> dict:
        return {"person": g["name"], "how_many": g["size"], "wears": sorted(set(g["wearing"])) if colours else [], "status": None}

    def dressed(g: dict) -> str:
        worn = sorted(set(g["wearing"]))
        return f"wearing {' and '.join(worn)}" if g["size"] == 1 or len(worn) > 1 else f"both in {worn[0]}" if g["size"] == 2 else f"all in {worn[0]}"

    be = lambda g: "is" if g["size"] == 1 else "are"  # noqa: E731
    for g in groups:
        kind = g["kind"]
        in_brief = kind in ("corrected", "brief") or (kind != "unknown" and rng.random() < 0.4)
        if in_brief:
            named_in_brief.append(g)
            brief_key["people"].append(person(g))
        target = {"person": g["name"], "place": g["place"], "strength": "likely"}
        if kind == "clear" or kind == "late" or kind == "hearsay":
            t = rng.uniform(0, 200) if kind != "late" else rng.uniform(240, 420)
            colours = rng.random() < 0.5
            if kind == "hearsay":
                text = f"A neighbour thinks {g['again' if in_brief else 'first']} may have gone {where(g['place'])}."
                target["strength"] = "possible"
                colours = False
            else:
                text = rng.choice(["{Who} {be} stuck {where}{dress}.", "We can see {who} waving {where}{dress}.",
                                   "A message came through from {who}: still {where}{dress}."]).format(
                    Who=(g["again"] if in_brief else g["first"]).capitalize(), who=g["again"] if in_brief else g["first"],
                    be=be(g), where=where(g["place"]), dress=f", {dressed(g)}" if colours else "")
            add(t, text, {"people": [] if in_brief and not colours else [person(g, colours)], "targets": [target]})
        elif kind == "corrected":
            wrong = rng.choice(empty)
            t = rng.uniform(0, 150)
            first = add(t, f"{g['again'].capitalize()} {be(g)} {where(wrong)}, a neighbour told us.",
                        {"targets": [{"person": g["name"], "place": wrong, "strength": "likely"}]})
            add(t + rng.uniform(60, 200),
                f"Correction about {g['again']}: the neighbour mixed up the buildings. They are {where(g['place'])}, not there.",
                {"retract": [first], "targets": [target]})
        elif kind == "clothes":
            t = rng.uniform(0, 200)
            add(t, f"{(g['again'] if in_brief else g['first']).capitalize()} {be(g)} {where(g['place'])}.",
                {"people": [] if in_brief else [person(g)], "targets": [target]})
            add(t + rng.uniform(60, 200), f"A relative called back about {g['again']}: they are {dressed(g)}.",
                {"people": [person(g, True)]})
        elif kind == "brief":
            brief_key["targets"].append(target)
        g["mentioned"] = kind != "unknown"

    # a group the brief names, picked up by a boat before the drone finds them: a real rescue, on the team's records
    rescued = None
    if rng.random() < 0.35:
        name, first, again, size = spare
        rescued = {"name": name, "first": first, "again": again, "size": size, "place": rng.choice(empty)}
        brief_key["people"].append({"person": name, "how_many": size, "wears": [], "status": None})
        brief_key["targets"].append({"person": name, "place": rescued["place"], "strength": "likely"})
        add(rng.uniform(30, 300), f"We have just picked up {again}. {'All of them are' if size > 1 else 'They are'} safe with us.",
            {"people": [{"person": name, "how_many": None, "wears": [], "status": "safe"}]}, rescue=True)
    for place in rng.sample([p for p in empty if not rescued or p != rescued["place"]], rng.choice((0, 1, 1, 2))):
        add(rng.uniform(0, 300), rng.choice(["Our boats went through {w} this morning. Nobody is left there.",
                                             "We searched {w} an hour ago and found nobody."]).format(w=where(place)),
            {"cleared": [place]})
    kin = [OTHERS_SAVED[g["name"]] for g in groups if g["name"] in OTHERS_SAVED]
    if kin and rng.random() < 0.5:
        add(rng.uniform(60, 360), f"We have picked up some other {rng.choice(kin)} {where(rng.choice(empty))}. They are safe with us.", {})
    if rng.random() < 0.3:
        add(rng.uniform(0, 300), rng.choice(["Most people who stayed behind climbed onto roofs or the embankment.",
                                             "The water is still rising in the lower streets."]), {})

    if not reports:  # the first report always comes at the start; here it is one that names no place
        add(0, "Most people who stayed behind climbed onto roofs or the embankment.", {})
    on_map = sum(g["size"] for g in groups)
    missing = on_map + (rescued["size"] if rescued else 0)
    told = []
    for g in named_in_brief:
        told.append(f"{g['first'].capitalize()} stayed behind {where(g['place'])}." if g["kind"] == "brief"
                    else f"{g['first'].capitalize()} {be(g)} missing.")
    if rescued:
        told.append(f"{rescued['first'].capitalize()} {'was' if rescued['size'] == 1 else 'were'} last seen {where(rescued['place'])}.")
    rng.shuffle(told)
    named = sum(g["size"] for g in named_in_brief) + (rescued["size"] if rescued else 0)
    rest = missing - named
    brief = " ".join(["The dyke failed and the neighbourhood is under water.",
                      f"{NUMBERS[missing]} {'person is' if missing == 1 else 'people are'} missing.", *told,
                      *([f"We know nothing about the other {rest}." if named else ""] if rest else []),
                      "Find as many as you can before the battery runs out."]).replace("  ", " ")

    reports.sort(key=lambda r: r["t"])
    reports[0]["t"] = 0
    number = {r["id"]: i for i, r in enumerate(reports, 1)}
    out_reports = []
    for r in reports:
        key = r["key"]
        key["retract"] = [number[i] for i in key["retract"]]
        out_reports.append({"t": r["t"], "source": r["source"], "text": r["text"], **({"rescue": True} if r["rescue"] else {}), "key": key})
    people = [{"x": x, "y": y, "pose": rng.choice(POSES), "wearing": colour, "about": f"{g['name']} at {g['place']} ({g['kind']})",
               "group": g["name"], "mentioned": g["mentioned"]}
              for g in groups for (x, y), colour in zip(g["spots"], g["wearing"])]
    return {"title": f"Canoas, held out: {seed}", "map": MAP, "seed": seed, "missing": missing, "brief": brief,
            "brief_key": brief_key, "reports": out_reports, "people": people, "decoys": 60, "made_by": "lookout.heldout"}


def problems(mission: dict, ground: Ground) -> list[str]:
    """Everything that would make a mission unfair or impossible; an empty list for a good one."""
    out = []
    boxes, people = ground.boxes, mission["people"]
    times = [r["t"] for r in mission["reports"]]
    if not times or times != sorted(times) or times[0] != 0:
        out.append("reports are not in time order from 0")
    if not 3 <= len(people) <= 6:
        out.append(f"{len(people)} people")
    inside = lambda p, place: boxes[place][0] <= p["x"] <= boxes[place][2] and boxes[place][1] <= p["y"] <= boxes[place][3]  # noqa: E731
    for p in people:
        if not ground.ok(p["x"], p["y"]):
            out.append(f"{p['about']}: not on open dry ground the drone can reach, away from residents")
    groups = {p["group"] for p in people}
    keys = [mission["brief_key"]] + [r["key"] for r in mission["reports"]]
    for number, key in enumerate(keys):
        for i in key["retract"]:
            if not 0 < i < number:
                out.append(f"report {number} takes back report {i}, which is not earlier")
        for t in key["targets"]:
            who = [p for p in people if p["group"] == t["person"]]
            wrong = any(number in k["retract"] for k in keys)
            if who and not wrong and not all(inside(p, t["place"]) for p in who):
                out.append(f"report {number} puts {t['person']} at {t['place']}, where they are not")
            if wrong and any(inside(p, t["place"]) for p in people):
                out.append(f"report {number}'s wrong place has somebody in it")
        for c in key["cleared"]:
            if any(inside(p, c) for p in people):
                out.append(f"report {number} clears {c}, where somebody is")
        for change in key["people"]:
            if change["status"] == "safe" and (change["person"] in groups or number == 0 or not mission["reports"][number - 1].get("rescue")):
                out.append(f"report {number} makes {change['person']} safe")
            if change["wears"]:
                worn = {p["wearing"] for p in people if p["group"] == change["person"]}
                if set(change["wears"]) != worn:
                    out.append(f"report {number} gets {change['person']}'s clothes wrong")
    named = {c["person"] for k in keys for c in k["people"]}
    for p in people:
        if p["mentioned"] != any(t["person"] == p["group"] and inside(p, t["place"]) for k in keys for t in k["targets"]):
            out.append(f"{p['about']}: mentioned is wrong")
    sizes = {c["person"]: c["how_many"] for k in keys for c in k["people"] if c["how_many"]}
    if sum(sizes.values()) > mission["missing"]:
        out.append("more people named than are missing")
    if any(sizes.get(g, n) != n for g, n in ((g, sum(p["group"] == g for p in people)) for g in groups)):
        out.append("a group's size is given wrong")
    if not named <= groups | {c["person"] for k in keys for c in k["people"] if c["status"] == "safe"}:
        out.append("a name that belongs to nobody")
    for a in people:
        for b in people:
            if a is not b and a["group"] != b["group"] and math.dist((a["x"], a["y"]), (b["x"], b["y"])) < 10:
                out.append("two groups within 10 m")
    return out


def fingerprint(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.json")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def write(folder: Path, count: int, root: Path = Path(".")) -> str:
    ground = Ground(root)
    folder.mkdir(parents=True, exist_ok=True)
    for seed in range(FIRST_SEED, FIRST_SEED + count):
        mission = make(seed, ground)
        if wrong := problems(mission, ground):
            raise RuntimeError(f"seed {seed}: {wrong}")
        (folder / f"heldout-{seed}.json").write_text(json.dumps(mission, indent=1) + "\n")
    return fingerprint(folder)


@lru_cache(maxsize=1)
def ground(root: Path = Path(".")) -> Ground:
    return Ground(root)


if __name__ == "__main__":
    print(write(Path(sys.argv[1]), int(sys.argv[2])))
