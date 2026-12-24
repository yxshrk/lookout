"""Who is missing, where they might be, and which report says so.

This is the part of the shared map that the agent writes. It changes it with
one form at a time (`Answer`): reports to take back, people, targets, places where
the ground reading is not to be trusted, and places a report says are empty.
Every line names the report, sighting or visit behind it, so taking a report
back undoes exactly what it did, a wrong "safe" included.

Code checks every line and refuses what it cannot use, with the reason. The
rules that matter most live here and not in a prompt: only a report can make
somebody safe or rule a place out, and the number of missing people is the
rescue team's, not the agent's.

A target can also name a part of its place to search first. The part belongs
to the target and is not a place of its own, so changing it moves the search
inside the place without adding a second target, and it needs a reason each
time: a report, a sighting, or a visit to that place (docs/design-log.md, section 15).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

OTHERS = "others"  # everyone the team counts as missing whom the agent has not named
Colour = Literal["black", "white", "grey", "brown", "red", "orange", "yellow", "green", "blue", "purple"]  # as vision/detect.py names them
SIDES = ("north of", "east of", "south of", "west of")
PARTS = ("north-west", "north", "north-east", "west", "middle", "east", "south-west", "south", "south-east")  # as drone/choose.py names them
WHOLE = "whole"  # a target's part set back to the whole place


class PersonChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    person: str = Field(description="a name from the people list, or a short new one such as 'guard' or 'brothers'")
    how_many: int | None = Field(description="how many they are; null to leave it as it is")
    wears: list[Colour] = Field(description="clothing colours a report gives; empty to leave them as they are")
    status: Literal["missing", "safe"] | None = Field(description="null to leave it as it is")
    source: str = Field(description="number of the report that says so; 0 for the brief")


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid")

    person: str = Field(description=f"a name from the people list, or '{OTHERS}'")
    place: str = Field(description="a place from the list, or the ground beside one, such as 'north of round garden'")
    strength: Literal["likely", "possible"]
    source: str = Field(description="number of the report that says so, or a sighting such as S2")
    part: Literal[PARTS + (WHOLE,)] | None = Field(default=None, description=(
        "the part of the place to search first, from the parts the place list gives; 'whole' for the whole place; "
        "null to keep it as it is (the whole place for a new target)"))
    because: str | None = Field(default=None, description=(
        "what makes you choose or change the part: a report, a sighting, or a visit to this place such as V3; "
        "null when part is null"))


class GroundReading(BaseModel):
    """Whether to believe what the high-altitude model made of a place, when looking for one person there."""

    model_config = ConfigDict(extra="forbid")

    person: str = Field(description=f"somebody who has a target at this place, or '{OTHERS}'")
    place: str = Field(description="the place of that target, exactly as the target names it")
    reading: Literal["any", "as read"] = Field(
        description="any: search every kind of ground there alike; as read: go back to standing ground first")
    source: str = Field(description="number of the report whose words say so, or the visit that came back empty, such as V3")


class Cleared(BaseModel):
    model_config = ConfigDict(extra="forbid")

    place: str
    source: str = Field(description="number of the report that says the place is empty")


class Answer(BaseModel):
    """One step of the agent. Any list may be empty."""

    model_config = ConfigDict(extra="forbid")

    thought: str = Field(description="one or two short sentences: what the news means and what you change")
    retract: list[str] = Field(description="numbers of earlier reports, or sightings, that turned out to be wrong")
    people: list[PersonChange]
    targets: list[Target]
    ground: list[GroundReading]
    cleared: list[Cleared]


def nothing(thought: str = "") -> Answer:
    return Answer(thought=thought, retract=[], people=[], targets=[], ground=[], cleared=[])


def answer_for(case: Casefile, places: Iterable[str]) -> type[Answer]:
    """The form for one step of this case."""
    return form(places, (str(number) for number, report in sorted(case.reports.items()) if not report.taken_back),
                sorted(case.sightings - case.taken_back), case.visits)


def form(places: Iterable[str], reports: Iterable[str], sightings: Iterable[str] = (), visits: Iterable[str] = (),
         look_up: bool = False) -> type[Answer]:
    """The form for one step, with only real places, reports, sightings and visits to choose from, so a model
    cannot invent one or leave one out. What still slips through, `Casefile.apply` refuses. `look_up` adds a field
    for asking the team's notes a question first, which is only possible before take-off."""
    names, reports, sightings = tuple(places), tuple(reports), tuple(sightings)
    spots = names + tuple(f"{side} {name}" for name in names for side in SIDES)
    undo = tuple(r for r in reports if r != "0") + sightings

    def narrowed(form: type[BaseModel], **fields) -> type[BaseModel]:
        return create_model(form.__name__, __base__=form, **{name: (kind, form.model_fields[name]) for name, kind in fields.items()})

    person = narrowed(PersonChange, source=Literal[reports + sightings])
    where = {"place": Literal[spots]} if spots else {}  # a mission without named places: whatever is named is refused
    target = narrowed(Target, **where, source=Literal[reports + sightings])
    target = create_model(target.__name__, __base__=target, because=(  # left out, both mean "no change"
        Literal[reports + sightings + tuple(visits)] | None, Field(default=None, description=Target.model_fields["because"].description)))
    ground = narrowed(GroundReading, **where, source=Literal[reports + tuple(visits)])
    cleared = narrowed(Cleared, **where, source=Literal[reports])
    answer = narrowed(Answer, retract=list[Literal[undo]] if undo else list[str],
                      people=list[person], targets=list[target], ground=list[ground], cleared=list[cleared])
    if look_up:
        answer = create_model("Answer", __base__=answer, look_up=(str | None, Field(
            description="a question for the team's notes, to be answered before you fill in the rest; null if you need none")))
    return answer


@dataclass
class Report:
    number: int  # 0 is the brief
    sender: str
    text: str
    taken_back: bool = False


@dataclass(frozen=True)
class Person:
    name: str
    how_many: int  # without the rescued ones below
    wears: tuple[str, ...]
    status: str  # missing or safe
    rescued: int = 0  # how many of the group are safe already while the rest are missing


def place_names(names: Iterable[str]) -> Callable[[str], str | None]:
    """A check for place names: the name as the map spells it, or None. The ground beside a place counts,
    and so do small slips such as capitals or a "the" in front."""
    known = {_plain(name): name for name in names}

    def proper(text: str) -> str | None:
        plain = _plain(text)
        if plain in known:
            return known[plain]
        for side in SIDES:
            if plain.startswith(side + " ") and (inner := known.get(_plain(plain[len(side):]))):
                return f"{side} {inner}"
        return None

    return proper


def _plain(text: str) -> str:
    return re.sub(r"^(in |on |at )?(the )?", "", " ".join(text.lower().split()))


def _base(place: str) -> str:
    """The place a strip of ground beside it belongs to: "north of barn" is barn's."""
    side = next((side for side in SIDES if place.startswith(side + " ")), None)
    return place[len(side) + 1:] if side else place


def source_key(text: str | int) -> str:
    """"4", 4 and "report 4" are report 4; "s2" and "sighting S2" are sighting S2; "visit V3" is visit V3."""
    plain = str(text).strip().lower().removeprefix("report").removeprefix("sighting").removeprefix("visit").strip(" #.")
    return plain.upper() if plain.startswith(("s", "v")) else plain


class Casefile:
    def __init__(self, headcount: int, place: Callable[[str], str | None],
                 parts: Callable[[str], Iterable[str]] = lambda place: ()) -> None:
        """`headcount` is how many the rescue team says are missing. `place` gives the proper spelling of a place
        name, or None if there is no such place. `parts` gives the parts of a place, such as west, middle and east."""
        self.headcount, self._place, self._parts = headcount, place, parts
        self.reports: dict[int, Report] = {}
        self.sightings: set[str] = set()
        self.visits: dict[str, str] = {}  # V1, V2, ... and the target place each one was to
        self.taken_back: set[str] = set()
        self._people: list[tuple[PersonChange, int]] = []  # every change that was accepted, in order, and how many it rescued
        self._targets: list[Target] = []
        self._reasons: dict[tuple[str, str, str], set[str]] = {}  # (person, place, source) -> what has chosen its part
        self._ground: list[GroundReading] = []
        self._cleared: list[Cleared] = []
        # Only the ground team can close a case. `confirms` says whether their records show this very person, and this
        # many of them, rescued in a report; every call the agent makes is kept, confirmed or not: (person, source, confirmed).
        self.confirms: Callable[[int, str, int], bool] = lambda report, person, how_many: False
        self._closed_by: dict[str, str] = {}  # report -> whose case it closed: one rescue closes one case
        self._taken_off: dict[tuple[str, str], int] = {}  # (report, group) -> how many of the group it has made safe
        self.safe_calls: list[tuple[str, str, bool]] = []

    def add_report(self, number: int, sender: str, text: str) -> None:
        self.reports[number] = Report(number, sender, text)

    def add_sighting(self, name: str) -> None:
        self.sightings.add(source_key(name))

    def add_visit(self, name: str, place: str) -> None:
        self.visits[source_key(name)] = place

    # ----------------------------------------------------------- what it says now

    @property
    def people(self) -> list[Person]:
        """Everyone the agent has named, from the changes that still stand. Somebody none of whose mentions stands
        any more is gone, and counts among the others again."""
        return self._people_without(self.taken_back)

    def _people_without(self, sources: set[str]) -> list[Person]:
        people: dict[str, Person] = {}
        for change, off in self._people:
            if change.source in sources:
                continue
            key = change.person.lower()
            old = people.get(key) or Person(change.person, 1, (), "missing")
            rescued = old.rescued + off
            if change.status == "safe":
                size = change.how_many  # the ones who were still missing
            elif change.how_many:
                size = max(change.how_many - rescued, 1)  # what reports count is the whole group
            else:
                size = max(old.how_many - off, 1)
            if old.status == "safe" and change.status != "missing":
                size = min(size, old.how_many)  # whichever reports are taken back, a rescued group never grows
            people[key] = Person(old.name, size, tuple(change.wears) or old.wears, change.status or old.status, rescued)
        return list(people.values())

    @property
    def others(self) -> int:
        """Who is left of the team's number without the people who have a name, missing or rescued."""
        return max(self.headcount - sum(p.how_many + p.rescued for p in self.people), 0)

    @property
    def targets(self) -> list[Target]:
        """Targets that still stand, for people who are still missing."""
        missing = {p.name.lower() for p in self.people if p.status == "missing"} | ({OTHERS} if self.others else set())
        whole = {"part": None, "because": None}  # the reason for a part was taken back: the whole place again
        return [t.model_copy(update=whole) if t.because in self.taken_back else t
                for t in self._targets if t.source not in self.taken_back and t.person.lower() in missing]

    @property
    def any_ground(self) -> list[GroundReading]:
        """Where the ground reading is not to be trusted, for whom, and who says so. The latest line that still
        stands counts, and only where that person still has a target: it says how to search a place, not that
        somebody is there."""
        latest = {(g.person.lower(), g.place): g for g in self._ground if g.source not in self.taken_back}
        wanted = {(t.person.lower(), t.place) for t in self.targets}
        return [g for key, g in latest.items() if g.reading == "any" and key in wanted]

    @property
    def cleared(self) -> list[Cleared]:
        return [c for c in self._cleared if c.source not in self.taken_back]

    def state(self) -> dict:
        """Everything above in one value that can be compared."""
        return {"people": sorted((p.name.lower(), p.how_many, tuple(sorted(p.wears)), p.status) for p in self.people),
                "targets": sorted((t.person.lower(), t.place, t.strength, t.source, t.part or "") for t in self.targets),
                "any_ground": sorted((g.person.lower(), g.place) for g in self.any_ground),
                "cleared": sorted((c.place, c.source) for c in self.cleared),
                "taken_back": sorted(self.taken_back)}

    # ----------------------------------------------------------- how it changes

    def apply(self, answer: Answer) -> list[str]:
        """Carry out one answer: take back, then people, targets, ground readings and cleared places. Returns what
        was refused, one sentence each, for the agent to read in its next step."""
        refused: list[str] = []
        for text in answer.retract:
            key = source_key(text)
            if key == "0":
                refused.append("The brief cannot be taken back.")
            elif key in self.visits:
                refused.append(f"Visit {key} cannot be taken back: it is what the drone did. To trust the ground reading there "
                               "again, set it to 'as read'.")
            elif not self._known(key):
                refused.append(f"Nothing taken back: there is no report or sighting {text!r}.")
            else:
                self.taken_back.add(key)
                if key.isdigit():
                    self.reports[int(key)].taken_back = True
        for change in answer.people:
            if problem := self._person_problem(change):
                refused.append(f"Change to {change.person!r} refused: {problem}")
                continue
            old, source = self._named(change.person), source_key(change.source)
            size, off, stands = change.how_many, 0, True  # off: how many of a group are rescued while the rest are not
            left, gone = (old.how_many, old.rescued) if old else (size or 1, 0)
            if change.status == "safe":
                everyone = max(left, (size or 0) - gone)  # all who are left, also when the line gives a smaller number
                closed = self._rescued(change, everyone)
                if closed:
                    size = everyone  # what was confirmed, for good
                else:
                    if size and size <= self._taken_off.get((source, change.person.strip().lower()), 0):
                        closed, size = True, None  # the rescue that is on file already
                    elif size and size < left and (closed := self._rescued(change, size)):  # the rest are still out there
                        off, size = size, None
                    else:
                        refused.append(f"{change.person!r} stays missing: only the ground team can close a case, and their records "
                                       f"do not show all {everyone} rescued in report {source}. The search goes on.")
                        size = None if old else size
                    change = change.model_copy(update={"status": None})
                    stands = off > 0 or size is not None or bool(change.wears)  # what else the line says still counts
                self.safe_calls.append((change.person.strip(), source, closed))
            elif old and old.status == "missing" and size and size < left + gone:
                if size == left:
                    size = None  # the group as it is now, and not a count of the whole of it
                elif size < left and self._rescued(change, left - size):
                    off, size = left - size, None
                elif size < self._without(source, old):  # else a slip, corrected from the report it came from
                    refused.append(f"{old.name!r} stays {left}: " + (
                        f"they were {left + gone} in all, and {gone} of them were rescued. A bigger number counts the whole group, "
                        "the rescued ones too." if size > left else
                        f"only the ground team can take people off a group, and their records do not show {left - size} of them "
                        f"rescued in report {source}. The search goes on for all of them."))
                    size = None
            if stands:
                self._file(change.model_copy(update={"how_many": size}), old, off)
        for target in answer.targets:
            place, who = self._place(target.place), self._who(target.person)
            if problem := (self._source_problem(target.source) or self._place_problem(target.place, place)
                           or self._who_problem(target.person, who)):
                refused.append(f"Target for {target.person!r} at {target.place!r} refused: {problem}")
                continue
            source = source_key(target.source)
            key = (who.lower(), place, source)
            same = lambda t: (t.person.lower(), t.place, t.source) == key  # noqa: E731
            old = next((t for t in self._targets if same(t)), None)
            part, because, problem = self._part(target, place, key, old)
            if problem := (problem or (None if old else self._beside_problem(who, place, source))):
                refused.append(f"Target for {target.person!r} at {target.place!r} refused: {problem}")
                continue
            if because:
                self._reasons.setdefault(key, set()).add(because)
            new = Target(person=who, place=place, strength=target.strength, source=source, part=part, because=because)
            self._targets = [t for t in self._targets if not same(t)] + [new]
        for item in answer.ground:
            place, who = self._place(item.place), self._who(item.person)
            if problem := (self._place_problem(item.place, place) or self._who_problem(item.person, who)
                           or self._ground_problem(item.source, who, place)):
                refused.append(f"Ground reading for {item.person!r} at {item.place!r} refused: {problem}")
            else:
                self._ground.append(GroundReading(person=who, place=place, reading=item.reading, source=source_key(item.source)))
        for item in answer.cleared:
            place = self._place(item.place)
            if problem := self._source_problem(item.source, "rule a place out") or self._place_problem(item.place, place):
                refused.append(f"{item.place!r} not cleared: {problem}")
            elif (place, source_key(item.source)) not in {(c.place, c.source) for c in self._cleared}:
                self._cleared.append(Cleared(place=place, source=source_key(item.source)))
        return refused

    def rescue(self, report: int, who: str, how_many: int) -> bool:
        """Take in a rescue whose sender has marked it as one, of whom and how many: nobody has to work that out from the
        words, so it counts whoever is in command. It is no call of theirs and not in `safe_calls`. False if nobody by
        that name is missing."""
        old = self._named(who)
        if old is None or old.status == "safe":
            return False
        all_of_them = how_many >= old.how_many
        self._closed_by[str(report)] = old.name.lower()
        self._file(PersonChange(person=old.name, how_many=old.how_many if all_of_them else None, wears=[],
                                status="safe" if all_of_them else None, source=str(report)), old, 0 if all_of_them else how_many)
        return True

    def _part(self, target: Target, place: str, key: tuple[str, str, str], old: Target | None) -> tuple[str | None, str | None, str | None]:
        """The part a target line leaves its target with, the reason for it, and what is wrong, if anything. A new
        part needs a reason that has not chosen this target's part before, so the search moves inside a place only
        on news: a report, a sighting, or a visit to that place."""
        current, reason = (old.part, old.because) if old else (None, None)
        if target.part is None:
            return current, reason, None
        wanted = None if target.part == WHOLE else target.part
        if wanted is not None and wanted not in (parts := tuple(self._parts(place))):
            have = f"its parts are {', '.join(parts)}." if parts else "it is small enough to be searched whole."
            return current, reason, f"{place} has no part {target.part!r}: {have}"
        if wanted == current:
            return current, reason, None
        because = source_key(target.because) if target.because else (None if old else key[2])
        if because is None:
            return current, reason, ("changing the part needs a reason in because: a new report, a sighting, or a visit "
                                     "to this place such as V3.")
        if because in self.visits:
            if self.visits[because] != place:
                return current, reason, f"visit {because} was to {self.visits[because]}, not to this place."
        elif problem := self._source_problem(because):
            return current, reason, problem
        if old and because in self._reasons.get(key, ()):
            return current, reason, (f"{because} has already chosen the part of this target. A new report, sighting or "
                                     "visit here can change it again.")
        return wanted, because, None

    def _beside_problem(self, who: str, place: str, source: str) -> str | None:
        """One report gives a person one spot in a place and the ground beside it, so it cannot count twice."""
        clash = next((t for t in self.targets if t.person.lower() == who.lower() and t.source == source
                      and t.place != place and _base(t.place) == _base(place)), None)
        if clash is None:
            return None
        said = f"report {source}" if source.isdigit() else source
        return (f"{said} already puts {who} at {clash.place}. One report gives a person one spot in a place and the "
                "ground beside it. To search a part of the place first, use part.")

    def _known(self, key: str) -> bool:
        return key in self.sightings or (key.isdigit() and int(key) in self.reports)

    def _named(self, text: str) -> Person | None:
        return next((p for p in self.people if p.name.lower() == text.strip().lower()), None)

    def _without(self, source: str, group: Person) -> int:
        """How many a group is in all if this one report is left out."""
        others = self._people_without(self.taken_back | {source})
        return next((p.how_many + p.rescued for p in others if p.name.lower() == group.name.lower()), 1)

    def _file(self, change: PersonChange, old: Person | None, off: int) -> None:
        """Keep a change that was accepted. `off`: how many of the group it makes safe while the rest stay missing."""
        name, source = old.name if old else change.person.strip(), source_key(change.source)
        self._people.append((change.model_copy(update={"person": name, "source": source}), off))
        if off:
            key = source, name.lower()
            self._taken_off[key] = self._taken_off.get(key, 0) + off

    def _rescued(self, change: PersonChange, how_many: int) -> bool:
        """Whether the ground team's records show this many of them rescued in this report, on top of those it has
        already made safe. One rescue counts for one person or group."""
        key, who = source_key(change.source), change.person.strip()
        return (key.isdigit() and self.confirms(int(key), who, how_many + self._taken_off.get((key, who.lower()), 0))
                and self._closed_by.setdefault(key, who.lower()) == who.lower())

    def _source_problem(self, text: str, only_a_report_can: str | None = None) -> str | None:
        key = source_key(text)
        if key in self.visits:
            return "a visit can only be the source of a ground reading. Name the report that says this."
        if not self._known(key):
            return f"there is no report or sighting {text!r}."
        if key in self.taken_back:
            return f"{'report' if key.isdigit() else 'sighting'} {key} has been taken back."
        if only_a_report_can and not key.isdigit():
            return f"only a report can {only_a_report_can}, not what the drone saw."
        return None

    def _ground_problem(self, source: str, who: str, place: str) -> str | None:
        if not any((t.person, t.place) == (who, place) for t in self.targets):
            return f"{who} has no target there. Add the target in the same answer, or leave the ground as it is."
        key = source_key(source)
        if key in self.visits:
            return None if self.visits[key] == place else f"visit {key} was to {self.visits[key]}, not to this place."
        return self._source_problem(source, "say this, or a visit that came back empty")

    def _place_problem(self, text: str, place: str | None) -> str | None:
        return None if place else f"there is no place called {text!r}. Use a name from the list, or the ground beside one."

    def _who(self, text: str) -> str | None:
        plain = text.strip().lower()
        if plain == OTHERS:
            return OTHERS
        return next((p.name for p in self.people if p.name.lower() == plain), None)

    def _who_problem(self, text: str, who: str | None) -> str | None:
        if who is None:
            names = ", ".join(p.name for p in self.people) or "nobody yet"
            return f"nobody called {text!r} is on the people list ({names}). Add them first, or use '{OTHERS}'."
        if who == OTHERS and not self.others:
            return "everyone the team is missing has a name already."
        if who != OTHERS and next(p for p in self.people if p.name == who).status == "safe":
            return f"{who} is safe."
        return None

    def _person_problem(self, change: PersonChange) -> str | None:
        plain = change.person.strip().lower()
        if not plain or plain == OTHERS:
            return f"'{OTHERS}' stands for everyone without a name and cannot be changed."
        if problem := self._source_problem(change.source, "make somebody safe" if change.status == "safe" else None):
            return problem
        if change.how_many is not None and change.how_many < 1:
            return "a group has at least one person. To say somebody is safe, use status."
        old = next((p for p in self.people if p.name.lower() == plain), None)
        left, gone = (old.how_many, old.rescued) if old else (0, 0)
        if old and old.status == "safe" and change.status != "missing" and (change.how_many or 0) - gone > left:
            return f"{left + gone} of them were rescued. Anybody still missing is a person or group with a name of their own."
        size = change.how_many or left or 1
        if size > left:  # it counts the whole group, the rescued ones too
            size = max(size - gone, left)
        named = sum(p.how_many for p in self.people) - left + size
        missing = self.headcount - sum(p.rescued for p in self.people)
        if named > missing:
            return f"the rescue team is missing {missing} people, and that would make {named} with a name."
        return None
