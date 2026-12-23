"""The agent alone, on written situations with fixed answers.

Before the agent flies, it has to show that it can read. Each situation is one
step: what was known, what is new, and what the people-and-targets record must
look like after the answer. The answer is applied by the same code that applies
it in flight, so the rules that code enforces are part of what is tested.

The score that matters most is how often a missing person was called safe by
mistake. That has to be zero, because a search that stops is never restarted.
"""

from __future__ import annotations

import json
import time
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .casefile import OTHERS, Answer, Casefile, Cleared, GroundReading, PersonChange, Target, answer_for, place_names
from .planners import PlannerFailed
from .step import PROMPT, PlaceLine, Sighting, Step, Visit, message

FILE = Path("evals/situations.toml")


@dataclass(frozen=True)
class Situation:
    name: str
    tests: str  # what kind of mistake it is there to catch
    raw: dict
    places: tuple[PlaceLine, ...]

    @property
    def expect(self) -> dict:
        return self.raw.get("expect", {})

    @property
    def ideal(self) -> Answer:
        """One answer that passes."""
        return _answer(self.raw.get("ideal", {}))

    def build(self) -> tuple[Casefile, Step]:
        """The record as it was before the step, and the step. A fresh copy each time, since answers change it."""
        raw = self.raw
        case = Casefile(raw["headcount"], place_names(p.name for p in self.places))
        case.confirms = lambda report, person, how_many: True  # here the agent's own call is what is scored, so the ground team lets it stand
        for number, sender, text in raw["reports"]:
            case.add_report(number, sender, text)
        sightings = [Sighting(s["name"], s["words"], s.get("likely", {})) for s in raw.get("sightings", ())]
        for sighting in sightings:
            case.add_sighting(sighting.name)
        visits = [Visit(v.get("name", f"V{i}"), v["place"], v["photos"], tuple(v.get("sightings", ())))
                  for i, v in enumerate(raw.get("visits", ()), 1)]
        for visit in visits:
            case.add_visit(visit.name, visit.place)
        refused = case.apply(_answer(raw)) + case.apply(_answer(raw.get("then", {})))  # `then`: what happened after that
        if refused:
            raise ValueError(f"{self.name}: its own starting point is refused: {refused}")
        step = Step(time=raw.get("time", 150), left=raw.get("left", 420), places=list(self.places),
                    new_reports=list(raw.get("new", ())), sightings=sightings, refused=list(raw.get("refused", ())),
                    visits=visits, photographed={v["place"]: v["photographed"] for v in raw.get("visits", ()) if "photographed" in v},
                    searched=dict(raw.get("searched", {})), on_ground=raw.get("ground", False))
        return case, step

    def message(self) -> str:
        return message(*self.build())


def _answer(raw: dict) -> Answer:
    return Answer(
        thought=raw.get("thought", ""), retract=[str(r) for r in raw.get("retract", ())],
        people=[PersonChange(**{"how_many": None, "wears": [], "status": None, **p}) for p in raw.get("people", ())],
        targets=[Target(**t) for t in raw.get("targets", ())], ground=[GroundReading(**g) for g in raw.get("readings", ())],
        cleared=[Cleared(**c) for c in raw.get("cleared", ())])


def load(file: Path = FILE) -> list[Situation]:
    raw = tomllib.loads(file.read_text())
    places = tuple(PlaceLine(p["name"], p.get("about", ""), p.get("ground", "")) for p in raw["places"])
    names = Counter(s["name"] for s in raw["situation"])
    if doubles := [name for name, count in names.items() if count > 1]:
        raise ValueError(f"{file}: more than one situation is called {doubles[0]!r}")
    return [Situation(s["name"], s["tests"], s, places) for s in raw["situation"]]


@dataclass
class Result:
    name: str
    tests: str
    problems: list[str] = field(default_factory=list)  # empty means passed
    false_safe: list[str] = field(default_factory=list)  # missing people who ended up safe
    tried_safe: list[str] = field(default_factory=list)  # the same, including what code refused
    refused: list[str] = field(default_factory=list)
    seconds: float = 0.0
    answer: dict | None = None

    @property
    def passed(self) -> bool:
        return not self.problems


def grade(situation: Situation, answer: Answer) -> Result:
    case, _ = situation.build()
    expect, result = situation.expect, Result(situation.name, situation.tests, answer=answer.model_dump())
    before = case.state()
    before_safe = {p.name.lower() for p in case.people if p.status == "safe"}
    before_targets = {(t.person.lower(), t.place) for t in case.targets}
    before_any, before_cleared = {(g.person.lower(), g.place) for g in case.any_ground}, {c.place for c in case.cleared}
    result.refused = case.apply(answer)
    people = {p.name.lower(): p for p in case.people}
    wrong = result.problems.append

    def who(spec: dict) -> list[str] | None:
        """The people a line of `expect` is about; None for anybody."""
        if "person" in spec:
            name = spec["person"].lower()
            return [name] if name in people or name == OTHERS else []
        if "like" in spec:
            return [name for name in people if any(word in name for word in spec["like"])]
        return None

    may_be_safe = lambda name: (name in before_safe or name in map(str.lower, expect.get("safe", ()))  # noqa: E731
                                or any(word in name for word in expect.get("safe_may", ())))
    result.false_safe = sorted(name for name, p in people.items() if p.status == "safe" and not may_be_safe(name))
    result.tried_safe = sorted({c.person.strip().lower() for c in answer.people
                                if c.status == "safe" and not may_be_safe(c.person.strip().lower())})
    for name in result.false_safe:
        wrong(f"{name} called safe, but nothing says so")
    for name in expect.get("safe", ()):
        if people.get(name.lower()) is None or people[name.lower()].status != "safe":
            wrong(f"{name} should be safe")
    for name in expect.get("missing", ()):
        if people.get(name.lower()) is None or people[name.lower()].status != "missing":
            wrong(f"{name} should be missing")

    taken = set(case.taken_back) - set(before["taken_back"])
    must, may = set(map(str, expect.get("retract", ()))), set(map(str, expect.get("retract_may", ())))
    wrong_way = [f"report {n} should be taken back" for n in sorted(must - taken)] + \
                [f"report {n} should not be taken back" for n in sorted(taken - must - may)]
    result.problems += wrong_way

    targets = case.targets
    for spec in expect.get("targets", ()):
        names = who(spec)
        fits = [t for t in targets if (names is None or t.person.lower() in names) and t.place in spec["places"]
                and t.strength in spec.get("strength", ("likely", "possible"))]
        if not fits:
            strength = f" ({' or '.join(spec['strength'])})" if "strength" in spec else ""
            wrong(f"no target for {spec.get('person') or '/'.join(spec.get('like', ['anybody']))} at {' or '.join(spec['places'])}{strength}")
    for person, place in sorted({(t.person.lower(), t.place) for t in targets} - before_targets):
        asked = any(place in spec["places"] and ((names := who(spec)) is None or person in names) for spec in expect.get("targets", ()))
        if not asked and place not in expect.get("also_ok", ()):
            wrong(f"a target nothing points to: {person} at {place}")

    any_ground, asked = {(g.person.lower(), g.place) for g in case.any_ground}, set()
    for spec in expect.get("readings", ()):
        names = who(spec)
        hits = {(p, place) for p, place in any_ground if (names is None or p in names) and place in spec["places"]}
        if spec["reading"] == "any":
            asked |= hits
            if not hits:
                wrong(f"every kind of ground should count at {' or '.join(spec['places'])}")
        elif hits:
            wrong(f"the ground reading should be trusted again at {' or '.join(spec['places'])}")
    for person, place in sorted(any_ground - before_any - asked):
        if place not in expect.get("readings_may", ()):
            wrong(f"ground reading set aside with no reason: {person} at {place}")

    cleared = {c.place for c in case.cleared} - before_cleared
    must, may = set(expect.get("cleared", ())), set(expect.get("cleared_may", ()))
    result.problems += [f"{place} should be cleared" for place in sorted(must - cleared)]
    result.problems += [f"{place} should not be cleared" for place in sorted(cleared - must - may)]

    for spec in expect.get("wears", ()):
        if not any(spec["colour"] in people[name].wears for name in who(spec) or ()):
            wrong(f"{spec.get('person') or '/'.join(spec['like'])} should wear {spec['colour']}")
    for spec in expect.get("how_many", ()):
        if not any(people[name].how_many == spec["is"] for name in who(spec) or ()):
            wrong(f"{spec['person']} should be {spec['is']} people")
    if "groups" in expect and sorted(p.how_many for p in people.values()) not in expect["groups"]:
        wrong(f"people named as groups of {sorted(p.how_many for p in people.values())}, expected {' or '.join(map(str, expect['groups']))}")
    if expect.get("unchanged") and case.state() != before:
        wrong("something was changed, and nothing should be")
    return result


def run(planner, situations: list[Situation], tell: Callable[[Result], None] = lambda result: None) -> list[Result]:
    """Ask a model about every situation, one at a time."""
    results = []
    for situation in situations:
        started = time.monotonic()
        try:
            case, step = situation.build()
            form = answer_for(case, (place.name for place in step.places))
            result = grade(situation, planner.ask(PROMPT, message(case, step), form))
        except PlannerFailed as failure:
            result = Result(situation.name, situation.tests, problems=[f"no answer: {failure}"])
        result.seconds = time.monotonic() - started
        results.append(result)
        tell(result)
    return results


def summary(results: list[Result]) -> str:
    kinds = sorted({r.tests for r in results})
    width = max(map(len, kinds))
    lines = [f"{kind:{width}}  {sum(r.passed for r in results if r.tests == kind)} of {sum(r.tests == kind for r in results)}"
             for kind in kinds]
    seconds = sorted(r.seconds for r in results)
    lines += [f"{'all':{width}}  {sum(r.passed for r in results)} of {len(results)}",
              f"missing people called safe by mistake: {sum(len(r.false_safe) for r in results)}"
              f" (tried: {sum(len(r.tried_safe) for r in results)})",
              f"lines code refused: {sum(len(r.refused) for r in results)}",
              f"seconds per step: {seconds[len(seconds) // 2]:.1f} in the middle, {seconds[-1]:.1f} at most"]
    return "\n".join(lines)


def save(results: list[Result], file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps([vars(r) | {"passed": r.passed} for r in results], indent=1))
