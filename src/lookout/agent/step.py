"""One step of the agent: the message it reads, and the instructions it reads it with.

A step is one call of the language model. Code puts what is new and the state
of the search into one message, in words, and the model answers with one form
(`Answer`, in search/answer.py). The same message goes to every model, and to the written
situations the agent is tested on before it flies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..drone.news import EndedVisit, SeenPerson
from ..search.answer import OTHERS, Target
from ..search.casefile import Casefile
from ..search.places import Places
from ..search.roster import Person
from ..search.sources import Report

STANDING = "standing ground"  # roofs and dry ground: see `merged`

PROMPT = f"""\
You direct the search of a rescue drone after a flood. People are missing, and reports about them keep coming in. Some \
reports are vague, old or wrong.

You never fly the drone. It flies itself: from your targets it works out where a find is most likely for each second \
of battery, it keeps count of what it has searched, and it always gets home. Your job is the part only a reader can \
do: turn what people report into who is missing and where they might be.

Each message gives you what is new, the earlier reports, the people you are looking for, and the places on the rescue \
team's map with what the drone's cameras made of the ground from high up. You answer with one form.

The form holds changes only. What the message already shows under PEOPLE stays as it is without you repeating it, so \
never list a person or a target again that is already there. Most steps change one or two lines, and many change \
nothing.

retract: reports that turned out to be wrong, by number. Everything they changed is undone. Use it when a later \
report says an earlier one was mistaken. It is the only way to remove a target: retract the report the target came \
from. Do not use it for a report you merely doubt.

people: add a missing person, or a group that is together, or change one. Everybody the reports tell apart gets a \
short name of their own, such as "nurse" or "sisters", even when nothing says where they are. Use the names that are \
already on the list. \
Set how_many when somebody is new or the number changes. Set wears when a report gives clothing colours. Set status to \
safe only when a report says that this very person has been rescued or is safe. Somebody else being safe does not \
make them safe, and neither does the drone seeing someone. If only part of a group is safe, lower how_many instead. \
Only the ground team can close a case or take people off a group: they accept it when their own records show that \
rescue, and otherwise refuse it and the search goes on.

targets: where a person might be. The place is a name from the list exactly as it is written there, or the ground \
beside one: "north of", "east of", "south of" or "west of" followed by the name. Reports often describe a place \
instead of naming it, so match the description with the list. Use likely when a report puts the person there clearly \
and at first hand, and possible when it is vague, second-hand, old or unsure. "{OTHERS}" stands for the missing \
people nothing is known about. It is not a person you can add or change, but it can have targets: use it when a report \
is about somebody unknown. One report gives a person one spot: a place or the ground beside it, not both.

part: inside a big place, the part to search first, when the words point at it: "the far end", "by the trees", "the \
corner nearest the garden". PLACES lists the parts of every place that has them: a side, such as north, is the whole \
strip along that edge, and a corner, such as north-west, or the middle is just that corner. Choose what the words \
say: "on the east side" is east, "in the north-east corner" is north-east. Most of the drone's photos then go to \
that part, and the rest of the place keeps a little, in case the part is wrong. whole means the whole place alike, and \
null keeps what the target has (the whole place, for a new target). because: what makes you choose the part, which is \
the report itself for a new target. To move the search to another part, for example after a visit there saw nobody, \
give the same person, place, strength and source again with the new part, and that visit, such as V3, in because. Each \
report, sighting or visit can choose a target's part once.

ground: whether to trust the reading from high up inside a target. The drone photographs the standing ground of a \
place first (roofs and dry ground) and leaves its trees and water for last. The reading is rough: it misses what is \
narrow, small or half hidden. Set any, for a person and a place where they have a target, to make the drone search all \
of that place alike. There are two good reasons. One is a report that puts the person on a spot such a reading gets \
wrong, for example at the water's edge, under trees, or on something narrow like a wall or a jetty; the source is that \
report. The other is a visit that photographed most of the standing ground of a place you still believe in, and saw \
nobody who could be them; the source is that visit, such as V3. Leave it alone otherwise: for somebody on a roof or in \
a building it only wastes battery. as read undoes it.

cleared: places a report says were checked and are empty. A search by the drone that found nobody is not that: the \
drone misses most people on one pass, and it lowers the place by itself.

source: on every line, the number of the report that says so. 0 is the brief. A target may also come from a sighting, \
such as S2, and a ground line from a visit.

When a visit ends and nobody was seen, usually change nothing. Read the reports again, though: if they could have \
meant a second place, add it. If they clearly mean this one and its standing ground has been photographed, see ground.

Never invent a place, a person or a report.

thought: one or two short sentences on what the news means and what you change.
"""


@dataclass(frozen=True)
class PlaceLine:
    name: str
    about: str = ""  # what the rescue team's map says about it
    ground: str = ""  # what the high-altitude model made of it, in words
    seen: str = "satellite"  # where that reading comes from
    parts: str = ""  # its parts in words, such as "west, middle and east, each 167 x 70 m"; empty if it has none


@dataclass
class Step:
    time: float  # seconds since take-off
    left: float  # seconds of flight left
    places: list[PlaceLine]
    new_reports: list[int] = field(default_factory=list)
    visits: list[EndedVisit] = field(default_factory=list)
    sightings: list[SeenPerson] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)  # what code could not use from the last answer
    searched: dict[str, float] = field(default_factory=dict)  # place -> how well it has been searched, 0 to 1
    # place -> kind of ground -> share a low photo has shown
    photographed: dict[str, dict[str, float]] = field(default_factory=dict)
    # the same for (place, part) in use
    photographed_parts: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)
    on_ground: bool = False


def merged(kinds: dict[str, float]) -> dict[str, float]:
    """Roofs and dry ground are one thing to the agent, ground a person can stand on: the high-altitude models
    mix the two up, but are mostly right about the sum."""
    return {
        STANDING: kinds.get("buildings", 0) + kinds.get("dry ground", 0),
        "trees": kinds.get("trees", 0),
        "water": kinds.get("water", 0),
    }


def ground_in_words(shares: dict[str, float]) -> str:
    return ", ".join(
        f"{share:.0%} {name}" for name, share in sorted(merged(shares).items(), key=lambda kv: -kv[1]) if share >= 0.05
    )


def parts_in_words(places: Places, place: str) -> str:
    """The parts of a place as the agent reads them, grouped by size: "west, middle and east, each 167 x 70 m", or
    "north and south sides, each 420 x 148 m; ...; north-west, north-east, south-west, south-east corners and the
    middle, each 140 x 148 m"."""
    sizes: dict[str, list[str]] = {}
    for part in places.parts_of(place):
        x0, y0, x1, y1 = places.part_box(place, part)
        sizes.setdefault(f"{x1 - x0:.0f} x {y1 - y0:.0f} m", []).append(part)
    if len(sizes) == 1:  # a long place, cut one way only
        [(size, parts)] = sizes.items()
        return f"{', '.join(parts[:-1])} and {parts[-1]}, each {size}" if len(parts) > 1 else ""
    return "; ".join(
        f"{_sides_and_corners(parts)}, {'each ' if len(parts) > 1 else ''}{size}" for size, parts in sizes.items()
    )


def _sides_and_corners(parts: list[str]) -> str:
    sides = [part for part in parts if part in ("north", "south", "east", "west")]
    corners = [part for part in parts if "-" in part]
    named = [f"{' and '.join(sides)} side{'s' if len(sides) > 1 else ''}"] if sides else []
    named += [f"{', '.join(corners)} corners"] if corners else []
    return " and ".join(named + (["the middle"] if "middle" in parts else []))


def photographed_shares(cells: dict[str, tuple[int, int]]) -> dict[str, float]:
    """From `SearchMap.photographed`: how much of each kind of ground low photos have shown, leaving out kinds
    there is next to none of."""
    there = merged({kind: n for kind, (n, _) in cells.items()})
    shown = merged({kind: n for kind, (_, n) in cells.items()})
    return {kind: shown[kind] / n for kind, n in there.items() if n >= 0.05 * sum(there.values()) and n}


def message(case: Casefile, step: Step) -> str:
    """Everything the agent reads for one step: what is new first, and then how the search stands."""
    earlier = [
        f"{report.number}, {_quote(report)}" + ("   (taken back)" if str(n) in case.sources.taken_back else "")
        for n, report in sorted(case.sources.reports.items())
        if n not in step.new_reports
    ]
    parts = [
        [_clock(step)],
        ["NEW", *(_news(case, step) or ["Nothing."])],
        ["EARLIER REPORTS", *earlier] if earlier else [],
        ["PEOPLE", *(_people(case, step) or ["Nobody yet."])],
        ["CLEARED", *(f"{c.place} (report {c.source})" for c in case.cleared)] if case.cleared else [],
        ["PLACES", *map(_place, step.places)],
    ]
    return "\n\n".join("\n".join(lines) for lines in parts if lines)


def _clock(step: Step) -> str:
    if step.on_ground:
        return (
            "The drone is still on the ground. Thinking costs no battery yet. "
            "It takes off when you answer with nothing more to change."
        )
    return f"Time {step.time:.0f} s. {step.left:.0f} s of flight left."


def _news(case: Casefile, step: Step) -> list[str]:
    return [
        *(f"Report {n}, {_quote(case.sources.reports[n])}" for n in sorted(set(step.new_reports))),
        *(_visit(visit, step) for visit in step.visits),
        *(_sighting(sighting) for sighting in step.sightings),
        *(f"Refused: {text}" for text in step.refused),
    ]


def _quote(report: Report) -> str:
    return f'{report.sender}: "{report.text}"'


def _visit(visit: EndedVisit, step: Step) -> str:
    seen = "nobody seen"
    if visit.sightings:
        seen = (
            f"{len(visit.sightings)} sighting{'s' if len(visit.sightings) > 1 else ''} ({', '.join(visit.sightings)})"
        )
    searched = f", now {step.searched[visit.place]:.0%} searched" if visit.place in step.searched else ""
    line = (
        f"Visit {visit.name} ended: {visit.place}. {visit.photos} photo{'s' if visit.photos != 1 else ''}, "
        f"{seen}{searched}."
    )
    if shown := step.photographed.get(visit.place):
        line += f" Photographed there so far: {_shares(shown)}."
    for (place, part), shown in sorted(step.photographed_parts.items()):
        if place == visit.place and shown:
            line += f" In its {part} part: {_shares(shown)}."
    return line


def _shares(shown: dict[str, float]) -> str:
    return ", ".join(f"{share:.0%} of the {kind}" for kind, share in shown.items())


def _sighting(sighting: SeenPerson) -> str:
    who = ", ".join(f"{chance:.0%} likely to be {person}" for person, chance in sighting.likely.items())
    return f"Sighting {sighting.name}: {sighting.words}. {who or 'Probably none of the missing'}."


def _people(case: Casefile, step: Step) -> list[str]:
    """A line for everybody with a name, and one for the rest, with the targets of those who are missing."""
    people = [*case.people, *([Person(OTHERS, case.others, (), "missing")] if case.others else [])]
    targets, any_ground = case.targets, {(g.person, g.place): g.source for g in case.any_ground}
    lines = []
    for p in people:
        line = (
            f"{p.name} ({p.how_many}), {p.status}"
            + (f", {p.rescued} more of them rescued" if p.rescued else "")
            + (f", wears {' and '.join(p.wears)}" if p.wears else "")
            + "."
        )
        if p.status == "missing":
            mine = [_target(t, any_ground.get((p.name, t.place)), step) for t in targets if t.person == p.name]
            line += f" Targets: {'; '.join(mine)}" if mine else " No targets."
        lines.append(line)
    return lines


def _target(target: Target, any_ground: str | None, step: Step) -> str:
    """`any_ground`: who says that the ground reading is not to be trusted there, if anybody does."""
    return (
        f"{target.place}, {target.strength} ({_source(target.source)})"
        + (f", {target.part} part first ({_source(target.because)})" if target.part else "")
        + (f", any ground ({_source(any_ground)})" if any_ground is not None else "")
        + (f", {step.searched[target.place]:.0%} searched" if target.place in step.searched else "")
    )


def _source(key: str) -> str:
    return f"report {key}" if key.isdigit() else key


def _place(line: PlaceLine) -> str:
    return (
        f"{line.name}:"
        + (f" {line.about}" if line.about else "")
        + (f" From high up: {line.ground} ({line.seen})." if line.ground else "")
        + (f" Parts: {line.parts}." if line.parts else "")
    )
