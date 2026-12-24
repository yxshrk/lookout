"""One step of the agent: the message it reads, and the instructions it reads it with.

A step is one call of the language model. Code puts what is new and the state
of the search into one message, in words, and the model answers with one form
(`casefile.Answer`). The same message goes to every model, and to the written
situations the agent is tested on before it flies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .casefile import OTHERS, Casefile

STANDING = "standing ground"  # roofs and dry ground: see `merged`

PROMPT = f"""\
You direct the search of a rescue drone after a flood. People are missing, and reports about them keep coming in. Some \
reports are vague, old or wrong.

You never fly the drone. It flies itself: from your targets it works out where a find is most likely for each second of \
battery, it keeps count of what it has searched, and it always gets home. Your job is the part only a reader can do: \
turn what people report into who is missing and where they might be.

Each message gives you what is new, the earlier reports, the people you are looking for, and the places on the rescue \
team's map with what the drone's cameras made of the ground from high up. You answer with one form.

The form holds changes only. What the message already shows under PEOPLE stays as it is without you repeating it, so \
never list a person or a target again that is already there. Most steps change one or two lines, and many change nothing.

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


@dataclass(frozen=True)
class Visit:
    """A visit to a target that has ended."""

    name: str  # V1, V2, ...
    place: str
    photos: int
    sightings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Sighting:
    name: str  # S1, S2, ...
    words: str  # "one person, yellow clothes, white building"
    likely: dict[str, float] = field(default_factory=dict)  # person -> chance that it is them


@dataclass
class Step:
    time: float  # seconds since take-off
    left: float  # seconds of flight left
    places: list[PlaceLine]
    new_reports: list[int] = field(default_factory=list)
    visits: list[Visit] = field(default_factory=list)
    sightings: list[Sighting] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)  # what code could not use from the last answer
    searched: dict[str, float] = field(default_factory=dict)  # place -> how well it has been searched, 0 to 1
    photographed: dict[str, dict[str, float]] = field(default_factory=dict)  # place -> kind of ground -> share a low photo has shown
    photographed_parts: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)  # the same for (place, part) in use
    on_ground: bool = False
    notes: list[str] = field(default_factory=list)  # what was looked up for this step, before take-off


def merged(kinds: dict[str, float]) -> dict[str, float]:
    """Roofs and dry ground are one thing to the agent, ground a person can stand on: the high-altitude models
    mix the two up, but are mostly right about the sum."""
    return {STANDING: kinds.get("buildings", 0) + kinds.get("dry ground", 0),
            "trees": kinds.get("trees", 0), "water": kinds.get("water", 0)}


def ground_in_words(shares: dict[str, float]) -> str:
    return ", ".join(f"{share:.0%} {name}" for name, share in sorted(merged(shares).items(), key=lambda kv: -kv[1]) if share >= 0.05)


def photographed_shares(cells: dict[str, tuple[int, int]]) -> dict[str, float]:
    """From `SearchMap.photographed`: how much of each kind of ground low photos have shown, leaving out kinds
    there is next to none of."""
    there = merged({kind: n for kind, (n, _) in cells.items()})
    shown = merged({kind: n for kind, (_, n) in cells.items()})
    return {kind: shown[kind] / n for kind, n in there.items() if n >= 0.05 * sum(there.values()) and n}


def _source(key: str) -> str:
    return f"report {key}" if key.isdigit() else key


def message(case: Casefile, step: Step) -> str:
    new = set(step.new_reports)
    quote = lambda r: f'{r.sender}: "{r.text}"'  # noqa: E731
    lines = ["The drone is still on the ground. Thinking costs no battery yet. It takes off when you answer with nothing "
             "more to change." if step.on_ground else f"Time {step.time:.0f} s. {step.left:.0f} s of flight left.", "", "NEW"]
    lines += [f"Report {n}, {quote(case.reports[n])}" for n in sorted(new)]
    for visit in step.visits:
        seen = (f"{len(visit.sightings)} sighting{'s' if len(visit.sightings) > 1 else ''} ({', '.join(visit.sightings)})"
                if visit.sightings else "nobody seen")
        searched = f", now {step.searched[visit.place]:.0%} searched" if visit.place in step.searched else ""
        line = f"Visit {visit.name} ended: {visit.place}. {visit.photos} photo{'s' if visit.photos != 1 else ''}, {seen}{searched}."
        if shown := step.photographed.get(visit.place):
            line += " Photographed there so far: " + ", ".join(f"{share:.0%} of the {kind}" for kind, share in shown.items()) + "."
        for (place, part), shown in sorted(step.photographed_parts.items()):
            if place == visit.place and shown:
                line += f" In its {part} part: " + ", ".join(f"{share:.0%} of the {kind}" for kind, share in shown.items()) + "."
        lines.append(line)
    for sighting in step.sightings:
        who = ", ".join(f"{chance:.0%} likely to be {person}" for person, chance in sighting.likely.items())
        lines.append(f"Sighting {sighting.name}: {sighting.words}. {who or 'Probably none of the missing'}.")
    lines += [f"Refused: {text}" for text in step.refused]
    if len(lines) == 3:
        lines.append("Nothing.")

    earlier = [r for n, r in sorted(case.reports.items()) if n not in new]
    if earlier:
        lines += ["", "EARLIER REPORTS"]
        lines += [f"{r.number}, {quote(r)}" + ("   (taken back)" if r.taken_back else "") for r in earlier]

    lines += ["", "PEOPLE"]
    targets, any_ground = case.targets, {(g.person, g.place): g.source for g in case.any_ground}
    for name, how_many, status, wears, rescued in [(p.name, p.how_many, p.status, p.wears, p.rescued) for p in case.people] + \
            ([(OTHERS, case.others, "missing", (), 0)] if case.others else []):
        line = f"{name} ({how_many}), {status}" + (f", {rescued} more of them rescued" if rescued else "") + \
               (f", wears {' and '.join(wears)}" if wears else "") + "."
        if status == "missing":
            mine = [f"{t.place}, {t.strength} ({_source(t.source)})"
                    + (f", {t.part} part first ({_source(t.because)})" if t.part else "")
                    + (f", any ground ({_source(any_ground[name, t.place])})" if (name, t.place) in any_ground else "")
                    + (f", {step.searched[t.place]:.0%} searched" if t.place in step.searched else "")
                    for t in targets if t.person == name]
            line += " Targets: " + "; ".join(mine) if mine else " No targets."
        lines.append(line)
    if not case.people and not case.others:
        lines.append("Nobody yet.")
    if case.cleared:
        lines += ["", "CLEARED"] + [f"{c.place} (report {c.source})" for c in case.cleared]

    lines += ["", "PLACES"]
    lines += [f"{p.name}:" + (f" {p.about}" if p.about else "") + (f" From high up: {p.ground} ({p.seen})." if p.ground else "")
              + (f" Parts: {p.parts}." if p.parts else "")
              for p in step.places]
    if step.notes:
        lines += ["", "FROM THE TEAM'S NOTES", *step.notes]
    return "\n".join(lines)
