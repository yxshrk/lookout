"""The same missions told five ways, from nothing to the exact spot (docs/design-log.md, section 27).

    PYTHONPATH=src python -m experiments.intel.missions       writes missions/intel-<level>/, 16 missions in each

The people, the ground and the battery of a mission are the same at every level. Only the brief changes: what the drone
is told about each group of missing people. They are made from the held-out missions 7008 to 7023.
"""

import json
import math
import random
from pathlib import Path

from lookout.geometry import Box
from lookout.search.places import Places

SEEDS = range(7008, 7024)
LEVELS = ("none", "wrong", "incomplete", "area", "exact")
AREA_M = (2042.821, 1278.822)  # the Canoas map
LEFT_OUT = {"sports field", "east end of the dyke"}  # where the held-out missions never put anybody either
FAR_M = 150.0  # a wrong place is at least this far from every missing person
NUMBERS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}
NOTHING = {"retract": [], "cleared": []}


def folder(level: str) -> Path:
    return Path("missions") / f"intel-{level}"


def away(box: Box, x: float, y: float) -> float:
    """Metres from a spot to a box, 0 inside it."""
    return math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))


def size(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def place_of(person: dict) -> str:
    """The place a missing person of a held-out mission is really in."""
    return person["about"].split(" at ", 1)[1].rsplit(" (", 1)[0]


def groups_of(mission: dict) -> dict[str, dict]:
    """Every group of missing people: the place they are really in, and where each of them is."""
    groups: dict[str, dict] = {}
    for p in mission["people"]:
        groups.setdefault(p["group"], {"place": place_of(p), "spots": []})["spots"].append((p["x"], p["y"]))
    return groups


def smallest_part(places: Places, place: str, spots: list) -> str | None:
    """The smallest part of a place that has a name and holds everybody. None if the place is too small for parts."""
    parts = {part: places.part_box(place, part) for part in places.parts_of(place)}
    fits = {part: size(box) for part, box in parts.items() if box and all(away(box, *spot) == 0 for spot in spots)}
    return min(fits, key=fits.get, default=None)


def tell(level: str, old: dict, groups: dict[str, dict], wrong: dict[str, str], told: set[str]) -> dict:
    """The mission with a brief of this level. `told` are the groups that "incomplete" has a place for."""
    targets, said, how = [], [], {}
    for name, group in groups.items():
        how[name] = ("area" if name in told else "none") if level == "incomplete" else level
        if how[name] == "none":
            said.append(f"{name.capitalize()}: missing, nobody knows where.")
            continue
        place = wrong[name] if how[name] == "wrong" else group["place"]
        part = group["part"] if how[name] == "exact" else None
        targets.append({"person": name, "place": place, "strength": "likely", **({"part": part} if part else {})})
        said.append(f"{name.capitalize()}: last seen at {place}{f', {part} part' if part else ''}.")
    start = f"The dyke failed and the neighbourhood is under water. {NUMBERS[len(old['people'])]} people are missing."
    missing = [
        {"person": name, "how_many": len(group["spots"]), "wears": [], "status": None} for name, group in groups.items()
    ]
    return {
        "title": f"Canoas, intel {level}: {old['seed']}",
        "map": old["map"],
        "seed": old["seed"],
        "missing": len(old["people"]),
        "brief": " ".join([start, *said, "Find as many as you can before the battery runs out."]),
        "brief_key": {"people": missing, "targets": targets, **NOTHING},
        # a mission needs at least one report, so there is one that says nothing about anybody
        "reports": [
            {
                "t": 0,
                "source": "Radio operator",
                "text": "The water is still rising in the lower streets.",
                "key": {"people": [], "targets": [], **NOTHING},
            }
        ],
        "people": [
            {
                **{k: p[k] for k in ("x", "y", "pose", "wearing", "group")},
                "mentioned": how[p["group"]] != "none",
                "about": f"{p['group']} at {groups[p['group']]['place']} ({how[p['group']]})",
                "told": how[p["group"]],
            }
            for p in old["people"]
        ],
        "decoys": old["decoys"],
    }


def make(seed: int) -> dict[str, dict]:
    """One mission at all five levels."""
    chart = json.loads(Path("missions/maps/canoas.json").read_text())
    boxes = {p["name"]: tuple(p["box"]) for p in chart["places"]}
    places = Places(*AREA_M)
    for name, box in boxes.items():
        places.add(name, box)
    old, rng = json.loads(Path(f"missions/heldout/heldout-{seed}.json").read_text()), random.Random(seed)
    groups = groups_of(old)
    everyone = [spot for group in groups.values() for spot in group["spots"]]
    far = [n for n, box in boxes.items() if n not in LEFT_OUT and all(away(box, *spot) >= FAR_M for spot in everyone)]
    wrong = dict(zip(groups, rng.sample(far, len(groups))))  # no two groups get the same wrong place
    told = set(rng.sample(list(groups), math.ceil(len(groups) / 2)))
    for group in groups.values():
        group["part"] = smallest_part(places, group["place"], group["spots"])
    return {level: tell(level, old, groups, wrong, told) for level in LEVELS}


def main() -> None:
    for seed in SEEDS:
        for level, mission in make(seed).items():
            folder(level).mkdir(exist_ok=True)
            (folder(level) / f"intel-{seed}.json").write_text(json.dumps(mission, indent=1) + "\n")


if __name__ == "__main__":
    main()
