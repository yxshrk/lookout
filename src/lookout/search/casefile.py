"""Who is missing, where they might be, and which report says so.

This is the part of the shared map that the agent writes. It changes it with one form at a time (answer.py). Every line
rests on a report, a sighting or a visit (sources.py), so taking a report back undoes exactly what it did, a wrong
"safe" included.

Code checks every line and refuses what it cannot use, with the reason. The rules that matter most live here and not in
a prompt: only a report can make somebody safe (roster.py) or rule a place out.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from .answer import OTHERS, WHOLE, Answer, Cleared, GroundReading, Target, form
from .places import base_of
from .roster import Person, Roster, nobody_confirms
from .sources import Sources, source_key


class Casefile:
    def __init__(
        self,
        headcount: int,
        place: Callable[[str], str | None],
        parts: Callable[[str], Iterable[str]] = lambda place: (),
        confirms: Callable[[int, str, int], bool] = nobody_confirms,
    ) -> None:
        """`headcount` is how many the rescue team says are missing. `place` gives the proper spelling of a place
        name, or None if there is no such place. `parts` gives the parts of a place, such as west, middle and east.
        `confirms` is the ground team's word on a rescue (roster.py)."""
        self._place, self._parts = place, parts
        self.sources = Sources()
        self.roster = Roster(headcount, self.sources, confirms)
        self._targets: list[Target] = []
        self._reasons: dict[tuple[str, str, str], set[str]] = {}  # target -> what has chosen its part so far
        self._ground: list[GroundReading] = []
        self._cleared: list[Cleared] = []

    # ----------------------------------------------------------- what it says now

    @property
    def people(self) -> list[Person]:
        return self.roster.people

    @property
    def others(self) -> int:
        return self.roster.others

    @property
    def targets(self) -> list[Target]:
        """Targets that still stand, for people who are still missing."""
        back = self.sources.taken_back
        missing = {p.name.lower() for p in self.people if p.status == "missing"} | ({OTHERS} if self.others else set())
        whole = {"part": None, "because": None}  # the reason for a part was taken back: the whole place again
        return [
            t.model_copy(update=whole) if t.because in back else t
            for t in self._targets
            if t.source not in back and t.person.lower() in missing
        ]

    @property
    def any_ground(self) -> list[GroundReading]:
        """Where the ground reading is not to be trusted, for whom, and who says so. The latest line that still
        stands counts, and only where that person still has a target: it says how to search a place, not that
        somebody is there."""
        latest = {(g.person.lower(), g.place): g for g in self._ground if g.source not in self.sources.taken_back}
        wanted = {(t.person.lower(), t.place) for t in self.targets}
        return [g for key, g in latest.items() if g.reading == "any" and key in wanted]

    @property
    def cleared(self) -> list[Cleared]:
        return [c for c in self._cleared if c.source not in self.sources.taken_back]

    def state(self) -> dict:
        """Everything above in one value that can be compared."""
        return {
            "people": sorted((p.name.lower(), p.how_many, tuple(sorted(p.wears)), p.status) for p in self.people),
            "targets": sorted((t.person.lower(), t.place, t.strength, t.source, t.part or "") for t in self.targets),
            "any_ground": sorted((g.person.lower(), g.place) for g in self.any_ground),
            "cleared": sorted((c.place, c.source) for c in self.cleared),
            "taken_back": sorted(self.sources.taken_back),
        }

    # ----------------------------------------------------------- how it changes

    def apply(self, answer: Answer) -> list[str]:
        """Carry out one answer: take back, then people, targets, ground readings and cleared places. Returns what
        was refused, one sentence each, for the agent to read in its next step."""
        steps = (
            (self.sources.take_back, answer.retract),
            (self.roster.change, answer.people),
            (self._aim, answer.targets),
            (self._read_ground, answer.ground),
            (self._clear, answer.cleared),
        )
        return [refusal for take_in, lines in steps for line in lines if (refusal := take_in(line))]

    def _aim(self, target: Target) -> str | None:
        """Add a target, or change the one this person has here from the same source."""
        place = self._place(target.place)
        refused = f"Target for {target.person!r} at {target.place!r} refused: "
        if problem := (
            self.sources.problem(target.source)
            or _place_problem(target.place, place)
            or self.roster.problem(target.person)
        ):
            return refused + problem
        who, source = self.roster.proper(target.person), source_key(target.source)
        key = who.lower(), place, source
        old = next((t for t in self._targets if _key(t) == key), None)

        part, because = (old.part, old.because) if old else (None, None)
        wanted = part if target.part is None else None if target.part == WHOLE else target.part
        if wanted != part:
            part, because = wanted, source_key(target.because) if target.because else None if old else source
            if problem := self._part_problem(target.part, place, because, self._reasons.get(key, ()) if old else ()):
                return refused + problem
        if not old and (problem := self._beside_problem(who, place, source)):
            return refused + problem
        if because:
            self._reasons.setdefault(key, set()).add(because)
        new = Target(person=who, place=place, strength=target.strength, source=source, part=part, because=because)
        self._targets = [t for t in self._targets if _key(t) != key] + [new]
        return None

    def _part_problem(self, part: str, place: str, because: str | None, used: Iterable[str]) -> str | None:
        """Why a target cannot move to this part of its place, if it cannot. That needs a reason which has not chosen
        this target's part before (`used`), so the search moves inside a place only on news: a report, a sighting, or a
        visit to that place."""
        parts = tuple(self._parts(place))
        if part != WHOLE and part not in parts:
            have = f"its parts are {', '.join(parts)}." if parts else "it is small enough to be searched whole."
            return f"{place} has no part {part!r}: {have}"
        if because is None:
            return (
                "changing the part needs a reason in because: a new report, a sighting, or a visit to this place "
                "such as V3."
            )
        if because in self.sources.visits:
            problem = self.sources.visit_problem(because, place)
        else:
            problem = self.sources.problem(because)
        if not problem and because in used:
            return (
                f"{because} has already chosen the part of this target. A new report, sighting or visit here can "
                "change it again."
            )
        return problem

    def _beside_problem(self, who: str, place: str, source: str) -> str | None:
        """One report gives a person one spot in a place and the ground beside it, so it cannot count twice."""
        clash = next(
            (
                t
                for t in self.targets
                if t.person.lower() == who.lower()
                and t.source == source
                and t.place != place
                and base_of(t.place) == base_of(place)
            ),
            None,
        )
        if clash is None:
            return None
        said = f"report {source}" if source.isdigit() else source
        return (
            f"{said} already puts {who} at {clash.place}. One report gives a person one spot in a place and the "
            "ground beside it. To search a part of the place first, use part."
        )

    def _read_ground(self, item: GroundReading) -> str | None:
        """Say how far to believe the map of what covers the ground, where this person is searched for."""
        place, who, source = self._place(item.place), self.roster.proper(item.person), source_key(item.source)
        problem = _place_problem(item.place, place) or self.roster.problem(item.person)
        if not problem and not any((t.person, t.place) == (who, place) for t in self.targets):
            problem = f"{who} has no target there. Add the target in the same answer, or leave the ground as it is."
        if not problem and source in self.sources.visits:
            problem = self.sources.visit_problem(source, place)
        elif not problem:
            problem = self.sources.problem(item.source, "say this, or a visit that came back empty")
        if problem:
            return f"Ground reading for {item.person!r} at {item.place!r} refused: {problem}"
        self._ground.append(GroundReading(person=who, place=place, reading=item.reading, source=source))
        return None

    def _clear(self, item: Cleared) -> str | None:
        """Rule a place out."""
        place, source = self._place(item.place), source_key(item.source)
        if problem := self.sources.problem(item.source, "rule a place out") or _place_problem(item.place, place):
            return f"{item.place!r} not cleared: {problem}"
        if (place, source) not in {(c.place, c.source) for c in self._cleared}:
            self._cleared.append(Cleared(place=place, source=source))
        return None


def _key(target: Target) -> tuple[str, str, str]:
    """What makes two target lines the same target."""
    return target.person.lower(), target.place, target.source


def _place_problem(text: str, place: str | None) -> str | None:
    return None if place else f"there is no place called {text!r}. Use a name from the list, or the ground beside one."


def answer_for(case: Casefile, places: Iterable[str]) -> type[Answer]:
    """The form for one step of this case."""
    return form(places, *case.sources.standing(), case.sources.visits)
