"""What intel of each quality is worth, from flights.jsonl, by the rules set before the flights (docs/design-log.md,
section 27).

    python -m experiments.intel.score        prints the tables and writes them to score.txt
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from experiments.intel.missions import AREA_M, place_of
from lookout.aircraft import Camera, DroneSpec
from lookout.geometry import lawnmower

HERE = Path(__file__).parent
LEVELS = {
    "none": "nothing",
    "wrong": "a wrong place, never corrected",
    "incomplete": "the right place for half the groups",
    "area": "the right place for every group",
    "exact": "the right place and the part of it",
}
PAIRS = (("wrong", "none"), ("incomplete", "none"), ("area", "none"), ("area", "incomplete"), ("exact", "area"))
AREA_KM2 = AREA_M[0] * AREA_M[1] / 1e6
BIG_M = 400  # from this length on a place counts as big. Chosen after the flights: no place is between 165 and 420 m


def share(hits: np.ndarray, of: np.ndarray, signed: bool = False) -> str:
    """The share of people over all missions, and its 90% range from drawing the missions again 2,000 times. Drawing
    zeros again gives only zeros, which would look like certainty, so those get no range."""
    if not hits.any():
        return "equal in every mission" if signed else f"0 of {of.sum():.0f}"
    drawn = np.random.default_rng(20261225).integers(len(hits), size=(2000, len(hits)))
    low, high = np.percentile(hits[drawn].sum(1) / np.maximum(of[drawn].sum(1), 1), [5, 95])
    sign = "+" if signed else ""
    return f"{hits.sum() / of.sum():{sign}.0%} ({low:{sign}.0%} to {high:{sign}.0%})"


def counts(flights: list[dict], what: str, told: str | None = None) -> np.ndarray:
    """How many people it holds for in each mission: "photographed", "found", or "told" for all of them."""
    return np.array([sum(bool(p[what]) for p in f["people"] if told in (None, p["told"])) for f in flights], float)


def lengths(mission: str) -> list[float]:
    """For each missing person of a mission, the longer side of the place they are in, in metres."""
    chart = json.loads(Path("missions/maps/canoas.json").read_text())
    sides = {place["name"]: max(np.subtract(place["box"][2:], place["box"][:2])) for place in chart["places"]}
    people = json.loads(Path(f"missions/heldout/heldout-{mission[-4:]}.json").read_text())["people"]
    return [sides[place_of(person)] for person in people]


def by_size(flights: list[dict], big: bool) -> str:
    """How many of the people in big places, or in the others, got into a low photo and were found."""
    people = [p for f in flights for p, side in zip(f["people"], lengths(f["mission"])) if (side >= BIG_M) == big]
    photographed, found = (sum(p[what] for p in people) for what in ("photographed", "found"))
    return f"{photographed} of {len(people)} in a low photo, {found} found"


def first_seconds(flights: list[dict]) -> list[float]:
    """When each flight got the first missing person into a low photo, for the flights that did."""
    seen = [[p["first_photo_s"] for p in f["people"] if p["first_photo_s"] is not None] for f in flights]
    return [min(times) for times in seen if times]


def reported(flights: list[dict]) -> str:
    """Who the reports to the rescue team were about. A resident is neither a find nor a false alarm."""
    kinds = {
        "missing people": counts(flights, "found").sum(),
        "residents": sum(f["residents"] for f in flights),
        "nobody": sum(f["false_alarms"] for f in flights),
    }
    total = sum(kinds.values())
    return f"{total:.0f} reports: " + ", ".join(f"{n / total:.0%} {kind}" for kind, n in kinds.items())


def sweep(altitude: float) -> tuple[int, int]:
    """The photos and the flights that a plain back-and-forth search of the whole map takes from one height, with a
    tenth of overlap, the same drone, and the way out and back for every flight. Worked out, not flown."""
    chart = json.loads(Path("missions/maps/canoas.json").read_text())
    spec, home = DroneSpec(**chart["drone"]), tuple(chart["home"])
    spots = lawnmower(*AREA_M, Camera(**chart["camera"]).footprint(altitude), 0.1)
    climb, flights, left, here = altitude / spec.climb_mps, 0, 0.0, home
    for spot in spots:
        photo, back = math.dist(here, spot) / spec.speed_mps + spec.capture_s, math.dist(spot, home) / spec.speed_mps
        if photo + back + climb > left:  # home for a new battery, and out again
            flights += 1
            left = spec.battery_s - spec.reserve_s - climb
            photo = math.dist(home, spot) / spec.speed_mps + spec.capture_s
        left, here = left - photo, spot
    return len(spots), flights


def report(flights: list[dict]) -> str:
    by = {level: sorted((f for f in flights if f["level"] == level), key=lambda f: f["mission"]) for level in LEVELS}
    people = counts(by["none"], "told")
    out = [
        f"{len(flights)} flights: {len(people)} missions at {len(LEVELS)} levels, {people.sum():.0f} people in each. "
        f"Second look ${sum(f['judge_dollars'] for f in flights):.2f}.",
        "",
        f"{'the drone is told':36}{'in a low photo':22}{'found (2 m)':22}{'false alarms':>12}{'ground':>8}"
        f"{'first person':>14}",
        f"{'':36}{'':22}{'':22}{'a flight':>12}{'shown':>8}{'in a photo':>14}",
    ]
    for level, words in LEVELS.items():
        mine, first = by[level], first_seconds(by[level])
        out.append(
            f"{words:36}{share(counts(mine, 'photographed'), people):22}{share(counts(mine, 'found'), people):22}"
            f"{np.mean([f['false_alarms'] for f in mine]):>12.1f}"
            f"{np.mean([f['low_photos_km2'] for f in mine]) / AREA_KM2:>8.1%}"
            f"{f'{np.median(first):.0f} s' if first else 'never':>14}"
        )
    out += ["", "The same missions, one level minus another"]
    for a, b in PAIRS:
        gains = (
            share(counts(by[a], what) - counts(by[b], what), people, signed=True) for what in ("photographed", "found")
        )
        out.append(f"  {f'{a} - {b}':22}{'in a low photo':>14} {next(gains):24}found {next(gains)}")
    half = by["incomplete"]
    out += ["", "In the flights with the right place for half the groups"]
    for told, words in (("area", "groups with a place"), ("none", "groups with nothing")):
        of = counts(half, "told", told)
        out.append(f"  {words:22}{of.sum():.0f} people, in a low photo {share(counts(half, 'photographed', told), of)}")
    out += ["", "By the size of the place they were in (a split made after the flights)"]
    for big, words in ((False, "up to 165 m long"), (True, "420 m or longer")):
        for level in ("area", "exact"):
            out.append(f"  {words:18}{LEVELS[level]:36}{by_size(by[level], big)}")
    of_those = (f"{k} {counts(v, 'found').sum():.0f} of {counts(v, 'photographed').sum():.0f}" for k, v in by.items())
    out += [
        "",
        f"Found, of the people in a low photo: {', '.join(of_those)}",
        "",
        "Who the reports to the rescue team were about",
        *(f"  {words:36}{reported(by[level])}" for level, words in LEVELS.items()),
        f"  {'all flights':36}{reported(flights)}",
        "",
        f"A flight lasts {np.mean([f['flight_s'] for f in flights]):.0f} s and covers "
        f"{np.mean([f['km'] for f in flights]):.1f} km.",
        "A plain back-and-forth search of the whole map with the same drone, worked out and not flown:",
        *("  from {} m: {} photos, {} flights".format(altitude, *sweep(altitude)) for altitude in (33, 60)),
    ]
    return "\n".join(out) + "\n"


def score() -> None:
    text = report([json.loads(line) for line in (HERE / "flights.jsonl").read_text().splitlines()])
    (HERE / "score.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    score()
