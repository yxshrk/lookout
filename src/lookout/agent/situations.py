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
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ..drone.news import EndedVisit, SeenPerson
from ..paths import SITUATIONS
from ..search.answer import OTHERS, Answer, Cleared, GroundReading, PersonChange, Target
from ..search.casefile import Casefile, answer_for
from ..search.places import place_names
from .commanders import CommanderFailed
from .step import PROMPT, PlaceLine, Step, message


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
        # here the agent's own call is what is scored, so the ground team lets it stand
        case = Casefile(
            raw["headcount"],
            place_names(p.name for p in self.places),
            confirms=lambda report, person, how_many: True,
        )
        for number, sender, text in raw["reports"]:
            case.sources.add_report(number, sender, text)
        sightings = [SeenPerson(s["name"], s["words"], s.get("likely", {})) for s in raw.get("sightings", ())]
        for sighting in sightings:
            case.sources.add_sighting(sighting.name)
        visits = [
            EndedVisit(case.sources.add_visit(v["place"]), v["place"], v["photos"], tuple(v.get("sightings", ())))
            for v in raw.get("visits", ())
        ]
        # `then`: what happened after that
        refused = case.apply(_answer(raw)) + case.apply(_answer(raw.get("then", {})))
        if refused:
            raise ValueError(f"{self.name}: its own starting point is refused: {refused}")
        step = Step(
            time=raw.get("time", 150),
            left=raw.get("left", 420),
            places=list(self.places),
            new_reports=list(raw.get("new", ())),
            sightings=sightings,
            refused=list(raw.get("refused", ())),
            visits=visits,
            photographed={v["place"]: v["photographed"] for v in raw.get("visits", ()) if "photographed" in v},
            searched=dict(raw.get("searched", {})),
            on_ground=raw.get("ground", False),
        )
        return case, step

    def message(self) -> str:
        return message(*self.build())


def _answer(raw: dict) -> Answer:
    return Answer(
        thought=raw.get("thought", ""),
        retract=[str(r) for r in raw.get("retract", ())],
        people=[PersonChange(**{"how_many": None, "wears": [], "status": None, **p}) for p in raw.get("people", ())],
        targets=[Target(**t) for t in raw.get("targets", ())],
        ground=[GroundReading(**g) for g in raw.get("readings", ())],
        cleared=[Cleared(**c) for c in raw.get("cleared", ())],
    )


def load(file: Path = SITUATIONS) -> list[Situation]:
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
    """Carry out an answer, and hold what came of it against what the situation expects."""
    check = _AnswerCheck(situation, answer)
    return Result(
        situation.name,
        situation.tests,
        problems=check.problems(),
        false_safe=check.false_safe,
        tried_safe=check.tried_safe,
        refused=check.refused,
        answer=answer.model_dump(),
    )


class _AnswerCheck:
    """One method for every part of the case file. Each gives a sentence for every mistake it finds."""

    def __init__(self, situation: Situation, answer: Answer) -> None:
        self.expect = situation.expect
        self.before, _ = situation.build()
        self.after, _ = situation.build()
        self.refused = self.after.apply(answer)
        self.people = {person.name.lower(): person for person in self.after.people}
        self.false_safe = self._wrongly_safe(name for name, person in self.people.items() if person.status == "safe")
        self.tried_safe = self._wrongly_safe(c.person.strip().lower() for c in answer.people if c.status == "safe")

    def problems(self) -> list[str]:
        return [
            *self._statuses(),
            *self._taken_back(),
            *self._missed_targets(),
            *self._extra_targets(),
            *self._ground_readings(),
            *self._cleared(),
            *self._descriptions(),
            *self._changed(),
        ]

    def _wrongly_safe(self, names: Iterable[str]) -> list[str]:
        """Those of these people whom neither the starting point nor any report makes safe."""
        safe = {person.name.lower() for person in self.before.people if person.status == "safe"}
        safe |= {name.lower() for name in self.expect.get("safe", ())}
        words = self.expect.get("safe_may", ())
        return sorted({name for name in names if name not in safe and not any(word in name for word in words)})

    def _who(self, line: dict) -> list[str] | None:
        """The people a line of `expect` is about; None for anybody."""
        if "person" in line:
            name = line["person"].lower()
            return [name] if name in self.people or name == OTHERS else []
        if "like" in line:
            return [name for name in self.people if any(word in name for word in line["like"])]
        return None

    def _is_about(self, line: dict, person: str) -> bool:
        who = self._who(line)
        return who is None or person in who

    # ----------------------------------------------------------- the checks

    def _statuses(self) -> Iterator[str]:
        for name in self.false_safe:
            yield f"{name} called safe, but nothing says so"
        for status in ("safe", "missing"):
            for name in self.expect.get(status, ()):
                person = self.people.get(name.lower())
                if person is None or person.status != status:
                    yield f"{name} should be {status}"

    def _taken_back(self) -> Iterator[str]:
        taken = self.after.sources.taken_back - self.before.sources.taken_back
        yield from self._compared("retract", taken, "report {} {} taken back")

    def _cleared(self) -> Iterator[str]:
        cleared = {c.place for c in self.after.cleared} - {c.place for c in self.before.cleared}
        yield from self._compared("cleared", cleared, "{} {} cleared")

    def _compared(self, key: str, done: set[str], sentence: str) -> Iterator[str]:
        """What had to be done and was not, and what was done with no reason."""
        must, may = ({str(item) for item in self.expect.get(name, ())} for name in (key, f"{key}_may"))
        for item in sorted(must - done):
            yield sentence.format(item, "should be")
        for item in sorted(done - must - may):
            yield sentence.format(item, "should not be")

    def _missed_targets(self) -> Iterator[str]:
        for line in self.expect.get("targets", ()):
            strengths = line.get("strength", ("likely", "possible"))
            if not any(
                self._is_about(line, t.person.lower()) and t.place in line["places"] and t.strength in strengths
                for t in self.after.targets
            ):
                strength = f" ({' or '.join(strengths)})" if "strength" in line else ""
                yield f"no target for {_people_in(line)} at {' or '.join(line['places'])}{strength}"

    def _extra_targets(self) -> Iterator[str]:
        asked = self.expect.get("targets", ())
        for person, place in sorted(_pairs(self.after.targets) - _pairs(self.before.targets)):
            if place not in self.expect.get("also_ok", ()) and not any(
                place in line["places"] and self._is_about(line, person) for line in asked
            ):
                yield f"a target nothing points to: {person} at {place}"

    def _ground_readings(self) -> Iterator[str]:
        set_aside, asked = _pairs(self.after.any_ground), set()
        for line in self.expect.get("readings", ()):
            hits = {
                (person, place)
                for person, place in set_aside
                if place in line["places"] and self._is_about(line, person)
            }
            places = " or ".join(line["places"])
            if line["reading"] == "any":
                asked |= hits
                if not hits:
                    yield f"every kind of ground should count at {places}"
            elif hits:
                yield f"the ground reading should be trusted again at {places}"
        for person, place in sorted(set_aside - _pairs(self.before.any_ground) - asked):
            if place not in self.expect.get("readings_may", ()):
                yield f"ground reading set aside with no reason: {person} at {place}"

    def _descriptions(self) -> Iterator[str]:
        """What people wear and how many they are."""
        for line in self.expect.get("wears", ()):
            if not any(line["colour"] in self.people[name].wears for name in self._who(line) or ()):
                yield f"{_people_in(line)} should wear {line['colour']}"
        for line in self.expect.get("how_many", ()):
            if not any(self.people[name].how_many == line["is"] for name in self._who(line) or ()):
                yield f"{_people_in(line)} should be {line['is']} people"
        groups = sorted(person.how_many for person in self.people.values())
        if "groups" in self.expect and groups not in self.expect["groups"]:
            yield f"people named as groups of {groups}, expected {' or '.join(map(str, self.expect['groups']))}"

    def _changed(self) -> Iterator[str]:
        if self.expect.get("unchanged") and self.after.state() != self.before.state():
            yield "something was changed, and nothing should be"


def _pairs(lines: Iterable[Target | GroundReading]) -> set[tuple[str, str]]:
    return {(line.person.lower(), line.place) for line in lines}


def _people_in(line: dict) -> str:
    return line.get("person") or "/".join(line.get("like", ["anybody"]))


def run(commander, situations: list[Situation], tell: Callable[[Result], None] = lambda result: None) -> list[Result]:
    """Ask a model about every situation, one at a time."""
    results = []
    for situation in situations:
        started = time.monotonic()
        try:
            case, step = situation.build()
            form = answer_for(case, (place.name for place in step.places))
            result = grade(situation, commander.ask(PROMPT, message(case, step), form))
        except CommanderFailed as failure:
            result = Result(situation.name, situation.tests, problems=[f"no answer: {failure}"])
        result.seconds = time.monotonic() - started
        results.append(result)
        tell(result)
    return results


def summary(results: list[Result]) -> str:
    asked, passed = Counter(r.tests for r in results), Counter(r.tests for r in results if r.passed)
    width = max(map(len, asked))
    lines = [f"{kind:{width}}  {passed[kind]} of {asked[kind]}" for kind in sorted(asked)]
    seconds = sorted(r.seconds for r in results)
    lines += [
        f"{'all':{width}}  {sum(r.passed for r in results)} of {len(results)}",
        f"missing people called safe by mistake: {sum(len(r.false_safe) for r in results)}"
        f" (tried: {sum(len(r.tried_safe) for r in results)})",
        f"lines code refused: {sum(len(r.refused) for r in results)}",
        f"seconds per step: {seconds[len(seconds) // 2]:.1f} in the middle, {seconds[-1]:.1f} at most",
    ]
    return "\n".join(lines)


def save(results: list[Result], file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps([vars(r) | {"passed": r.passed} for r in results], indent=1))
