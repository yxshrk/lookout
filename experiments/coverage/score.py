"""What each camera would gain and cost, from the dry flights (docs/design-log.md, section 23).

    PYTHONPATH=src python -m experiments.coverage.score       prints the tables and writes them to score.txt

The pass mark was set before the flights: an unreported person's chance of being spotted at least doubles, no fewer
reported people can be expected to be spotted, and at most 10 extra false alarms for each extra person.
"""

import json
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SHARP_CM = 4.5  # photos sharper than this count as taken from 33 m, the others as from 45 or 60 m
RATIO = 10  # extra false alarms allowed for each extra person, set in section 15


def alarm_rates() -> dict:
    """False alarms per square kilometre in the 36 recorded flights, kept in alarms.json because the flights
    themselves are not in the repository."""
    return json.loads((HERE / "alarms.json").read_text())


def alarms(flight: dict, rates: dict) -> float:
    return sum(area * rates["sharp" if float(cm) < SHARP_CM else "blurred"] for cm, area in flight["km2"].items())


def reported(flight: dict) -> float:
    return sum(p["chance"] for p in flight["people"] if p["mentioned"])


def spread(values: list[float]) -> tuple[float, float]:
    """90% range of a mean, from drawing the missions again 10,000 times."""
    v, rng = np.array(values), np.random.default_rng(20261225)
    return tuple(np.percentile(v[rng.integers(0, len(v), (10_000, len(v)))].mean(1), [5, 95]))


def _mean(by: dict[str, dict[str, dict]], setup: str, value: Callable[[dict], float]) -> float:
    """The mean of one number over all the flights with one set-up."""
    return float(np.mean([value(flight) for flight in by[setup].values()]))


def report(flights: list[dict]) -> str:
    rates, setups = alarm_rates(), list(dict.fromkeys(f["setup"] for f in flights))
    missions = sorted({f["mission"] for f in flights})
    crews = {f["mission"]: f["people"] for f in flights}
    # unreported people a mission
    silent = sum(not p["mentioned"] for people in crews.values() for p in people) / len(crews)
    out = [
        f"{len(flights)} dry flights: {len(missions)} missions, {missions[0]} to {missions[-1]}, {len(setups)}"
        " set-ups, two free commanders",
        f"People a mission whom no report mentions: {silent:.1f}",
        f"False alarms per square km in the recorded flights: {rates['sharp']} from 33 m, {rates['blurred']} "
        "from 45 and 60 m",
    ]
    for commander, title in (("rules", "Keyword rules"), ("perfect", "Perfect reader")):
        by = {s: {f["mission"]: f for f in flights if f["setup"] == s and f["commander"] == commander} for s in setups}
        assert all(sorted(by[s]) == missions for s in setups), "every set-up has flown every mission"
        known = sum(p["mentioned"] for f in by["today"].values() for p in f["people"])
        out += [
            "",
            f"{title}: means a flight. Reported people: {known} in all.",
            f"{'':17}{'photos':>7}{'map':>7}{'unreported person':>21}{'reported people':>19}{'false':>8}"
            f"{'extra alarms':>14}{'':>7}",
            f"{'':17}{'':>7}{'shown':>7}{'shown':>11}{'spotted':>10}{'shown':>9}{'spotted':>10}{'alarms':>8}"
            f"{'per person':>14}{'':>7}",
        ]
        mean = partial(_mean, by)
        any_now, known_now, alarms_now = (
            mean("today", v) for v in (lambda f: f["elsewhere_spotted"], reported, lambda f: alarms(f, rates))
        )
        for s in setups:
            chance, people, false = (
                mean(s, lambda f: f["elsewhere_spotted"]),
                mean(s, reported),
                mean(s, lambda f: alarms(f, rates)),
            )
            more = silent * (chance - any_now) + people - known_now
            ratio = (false - alarms_now) / more if more > 0 else float("inf")
            marks = (chance >= 2 * any_now, people >= known_now, ratio <= RATIO)
            shown = sum(p["chance"] > 0 for f in by[s].values() for p in f["people"] if p["mentioned"])
            out.append(
                f"{s:17}{mean(s, lambda f: f['photos']):>7.0f}"
                f"{mean(s, lambda f: 100 * sum(f['km2'].values()) / f['map_km2']):>6.1f}%"
                f"{100 * mean(s, lambda f: f['elsewhere_shown']):>10.1f}%{100 * chance:>9.1f}%{shown:>9}"
                f"{people * len(missions):>10.1f}{false:>8.1f}"
                + ("" if s == "today" else f"{ratio:>14.0f}" if more > 0 else f"{'no gain':>14}")
                + ("" if s == "today" else "   " + "".join("yes " if ok else "no  " for ok in marks))
            )
        out += ["", "  Against today, a flight: mean and 90% range from drawing the missions again"]
        for s in setups[1:]:
            line = f"  {s:17}"
            for value, scale, unit, what in (
                (lambda f: f["elsewhere_spotted"], 100, " points", "unreported"),
                (reported, 1, "", "reported"),
            ):
                gap = [scale * (value(by[s][m]) - value(by["today"][m])) for m in missions]
                low, high = spread(gap)
                out_text = f"{what} {np.mean(gap):+.2f}{unit} ({low:+.2f} to {high:+.2f})"
                line += f"{out_text:<44}"
            out.append(line.rstrip())
    out += [
        "",
        "The last three columns: the unreported person's chance doubles; no fewer reported people; at most "
        "10 extra alarms a person.",
    ]
    return "\n".join(out) + "\n"


def score() -> None:
    text = report([json.loads(line) for line in (HERE / "flights.jsonl").read_text().splitlines()])
    (HERE / "score.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    score()
