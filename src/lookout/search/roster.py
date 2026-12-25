"""Who is missing: the people the agent has named, and how many of them are still out there.

The number of missing people is the rescue team's, not the agent's, and only the ground team can close a case. So the
agent may say that somebody is safe, but it counts only if the team's records show the rescue in the report it names.

The agent may also name somebody the drone has photographed. That is a guess, since the person in the photo is often one
of those who have a name already, so they give way when the reports name everyone the team is missing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .answer import OTHERS, PersonChange
from .sources import Sources, source_key


@dataclass(frozen=True)
class Person:
    name: str
    how_many: int  # without the rescued ones below
    wears: tuple[str, ...]
    status: str  # missing or safe
    rescued: int = 0  # how many of the group are safe already while the rest are missing


def nobody_confirms(report: int, person: str, how_many: int) -> bool:
    """A ground team without records."""
    return False


class Roster:
    def __init__(
        self, headcount: int, sources: Sources, confirms: Callable[[int, str, int], bool] = nobody_confirms
    ) -> None:
        """`headcount` is how many the rescue team says are missing. `confirms(report, person, how_many)` says whether
        the team's records show this very person, and this many of them, rescued in that report."""
        self.headcount, self.sources, self.confirms = headcount, sources, confirms
        # each time the agent said "safe": (person, source, confirmed)
        self.safe_calls: list[tuple[str, str, bool]] = []
        self._changes: list[tuple[PersonChange, int]] = []  # every accepted one, in order, and how many it rescued
        self._closed_by: dict[str, str] = {}  # report -> whose case it closed: one rescue closes one case
        self._taken_off: dict[tuple[str, str], int] = {}  # (report, group) -> how many of the group it has made safe

    # ----------------------------------------------------------- what it says now

    @property
    def people(self) -> list[Person]:
        """Everyone the agent has named, from the changes that still stand. Somebody none of whose mentions stands
        any more is gone, and counts among the others again."""
        return self._people_without(self.sources.taken_back)

    def _people_without(self, sources: set[str]) -> list[Person]:
        people: dict[str, Person] = {}
        for change, off in self._changes:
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

        in_reports = self._in_reports(sources)
        room = self.headcount - sum(p.how_many + p.rescued for key, p in people.items() if key in in_reports)
        for key in [key for key in people if key not in in_reports]:  # known only from a photo
            if people[key].how_many <= room:
                room -= people[key].how_many
            else:
                del people[key]  # until a report is taken back and there is room again
        return list(people.values())

    def _in_reports(self, without: set[str]) -> set[str]:
        """Whoever a report has named, and not only a photo. `without`: the sources to leave out."""
        return {c.person.lower() for c, _ in self._changes if c.source.isdigit() and c.source not in without}

    @property
    def others(self) -> int:
        """Who is left of the team's number without the people who have a name, missing or rescued."""
        return max(self.headcount - sum(p.how_many + p.rescued for p in self.people), 0)

    def named(self, text: str) -> Person | None:
        return next((p for p in self.people if p.name.lower() == text.strip().lower()), None)

    def proper(self, text: str) -> str | None:
        """A name as the list spells it, or None."""
        if text.strip().lower() == OTHERS:
            return OTHERS
        person = self.named(text)
        return person.name if person else None

    def problem(self, text: str) -> str | None:
        """Why nobody of this name can be searched for, if so."""
        if text.strip().lower() == OTHERS:
            return None if self.others else "everyone the team is missing has a name already."
        person = self.named(text)
        if person is None:
            names = ", ".join(p.name for p in self.people) or "nobody yet"
            return f"nobody called {text!r} is on the people list ({names}). Add them first, or use '{OTHERS}'."
        return f"{person.name} is safe." if person.status == "safe" else None

    # ----------------------------------------------------------- how it changes

    def change(self, change: PersonChange) -> str | None:
        """Take in one line about a person or group. Returns the refusal, if part of it cannot be used; whatever else
        the line says still counts."""
        if problem := self._problem_with(change):
            return f"Change to {change.person!r} refused: {problem}"
        old = self.named(change.person)
        if change.status == "safe":
            return self._called_safe(change, old)
        if old and old.status == "missing" and change.how_many and change.how_many < old.how_many + old.rescued:
            return self._called_fewer(change, old)
        return self._file(change, old)

    def rescue(self, report: int, who: str, how_many: int) -> bool:
        """Take in a rescue whose sender has marked it as one, of whom and how many: nobody has to work that out from
        the words, so it counts whoever is in command. It is no call of theirs and not in `safe_calls`. False if nobody
        by that name is missing."""
        old = self.named(who)
        if old is None or old.status == "safe":
            return False
        everyone = how_many >= old.how_many
        self._closed_by[str(report)] = old.name.lower()
        self._file(
            PersonChange(
                person=old.name,
                how_many=old.how_many if everyone else None,
                wears=[],
                status="safe" if everyone else None,
                source=str(report),
            ),
            old,
            0 if everyone else how_many,
        )
        return True

    def _called_safe(self, change: PersonChange, old: Person | None) -> str | None:
        """The line says that somebody is safe. The records may show all of the group rescued, some of it, or nobody."""
        source, who, size = source_key(change.source), change.person.strip(), change.how_many
        left, gone = (old.how_many, old.rescued) if old else (size or 1, 0)
        everyone = max(left, (size or 0) - gone)  # all who are left, also when the line gives a smaller number
        if self._claim_rescue(change, everyone):
            self.safe_calls.append((who, source, True))
            return self._file(change.model_copy(update={"how_many": everyone}), old)

        rescued, refusal = 0, None
        still_missing = change.model_copy(update={"status": None, "how_many": None if old else size})
        if size and size <= self._taken_off.get((source, who.lower()), 0):  # the rescue that is on file already
            still_missing.how_many = None
        elif size and size < left and self._claim_rescue(change, size):  # the rest are still out there
            rescued, still_missing.how_many = size, None
        else:
            refusal = (
                f"{change.person!r} stays missing: only the ground team can close a case, and their records "
                f"do not show all {everyone} rescued in report {source}. The search goes on."
            )
        self.safe_calls.append((who, source, refusal is None))
        if rescued or still_missing.how_many or still_missing.wears:
            self._file(still_missing, old, rescued)
        return refusal

    def _called_fewer(self, change: PersonChange, old: Person) -> str | None:
        """The line gives a missing group a smaller number than it had. Some may have been rescued, or the first number
        was a slip."""
        source, size, left, gone = source_key(change.source), change.how_many, old.how_many, old.rescued
        no_number = change.model_copy(update={"how_many": None})
        if size == left:  # the group as it is now, and not a count of the whole of it
            return self._file(no_number, old)
        if size < left and self._claim_rescue(change, left - size):
            return self._file(no_number, old, left - size)
        if size >= self._size_without(source, old):  # a slip, corrected from the report it came from
            return self._file(change, old)
        self._file(no_number, old)
        if size > left:
            return (
                f"{old.name!r} stays {left}: they were {left + gone} in all, and {gone} of them were rescued. "
                "A bigger number counts the whole group, the rescued ones too."
            )
        return (
            f"{old.name!r} stays {left}: only the ground team can take people off a group, and their records do not "
            f"show {left - size} of them rescued in report {source}. The search goes on for all of them."
        )

    def _file(self, change: PersonChange, old: Person | None, rescued: int = 0) -> None:
        """Keep a change that was accepted. `rescued`: how many of the group it makes safe while the rest stay
        missing."""
        name, source = old.name if old else change.person.strip(), source_key(change.source)
        size = change.how_many or (None if old else 1)  # None leaves it as it is
        self._changes.append((change.model_copy(update={"person": name, "source": source, "how_many": size}), rescued))
        if rescued:
            key = source, name.lower()
            self._taken_off[key] = self._taken_off.get(key, 0) + rescued

    def _claim_rescue(self, change: PersonChange, how_many: int) -> bool:
        """Whether the ground team's records show this many of them rescued in this report, on top of those it has
        already made safe. If they do, the report is theirs from now on: one rescue counts for one person or group."""
        key, who = source_key(change.source), change.person.strip()
        return (
            key.isdigit()
            and self.confirms(int(key), who, how_many + self._taken_off.get((key, who.lower()), 0))
            and self._closed_by.setdefault(key, who.lower()) == who.lower()
        )

    def _size_without(self, source: str, group: Person) -> int:
        """How many a group is in all if this one report is left out."""
        others = self._people_without(self.sources.taken_back | {source})
        return next((p.how_many + p.rescued for p in others if p.name.lower() == group.name.lower()), 1)

    def _problem_with(self, change: PersonChange) -> str | None:
        plain = change.person.strip().lower()
        if not plain or plain == OTHERS:
            return f"'{OTHERS}' stands for everyone without a name and cannot be changed."
        if problem := self.sources.problem(change.source, "make somebody safe" if change.status == "safe" else None):
            return problem
        if change.how_many is not None and change.how_many < 1:
            return "a group has at least one person. To say somebody is safe, use status."
        return self._number_problem(change, self.named(change.person))

    def _number_problem(self, change: PersonChange, old: Person | None) -> str | None:
        """Whether there would be more people with a name than the rescue team is missing."""
        left, gone = (old.how_many, old.rescued) if old else (0, 0)
        if old and old.status == "safe" and change.status != "missing" and (change.how_many or 0) - gone > left:
            return (
                f"{left + gone} of them were rescued. Anybody still missing is a person or group with a name of "
                "their own."
            )
        size = change.how_many or left or 1
        if size > left:  # it counts the whole group, the rescued ones too
            size = max(size - gone, left)
        people = self.people
        if source_key(change.source).isdigit():  # a report: whoever is known only from a photo gives way
            keep = self._in_reports(self.sources.taken_back) | {change.person.strip().lower()}
            people = [p for p in people if p.name.lower() in keep]
        named = sum(p.how_many for p in people) - left + size
        missing = self.headcount - sum(p.rescued for p in people)
        if named > missing:
            return f"the rescue team is missing {missing} people, and that would make {named} with a name."
        return None
