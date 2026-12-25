"""The form the agent answers with, one per step: reports to take back, people, targets, places where the ground reading
is not to be trusted, and places a report says are empty. Every line names the report, sighting or visit behind it.

A target can also name a part of its place to search first. The part belongs to the target and is not a place of its
own, so changing it moves the search inside the place without adding a second target, and it needs a reason each time:
a report, a sighting, or a visit to that place (docs/design-log.md, section 15).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from .places import PARTS, SIDES

OTHERS = "others"  # everyone the team counts as missing whom the agent has not named
# as vision/detect.py names them
Colour = Literal["black", "white", "grey", "brown", "red", "orange", "yellow", "green", "blue", "purple"]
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
    part: Literal[PARTS + (WHOLE,)] | None = Field(
        default=None,
        description=(
            "the part of the place to search first, from the parts the place list gives; 'whole' for the whole place; "
            "null to keep it as it is (the whole place for a new target)"
        ),
    )
    because: str | None = Field(
        default=None,
        description=(
            "what makes you choose or change the part: a report, a sighting, or a visit to this place such as V3; "
            "null when part is null"
        ),
    )


class GroundReading(BaseModel):
    """Whether to believe what the high-altitude model made of a place, when looking for one person there."""

    model_config = ConfigDict(extra="forbid")

    person: str = Field(description=f"somebody who has a target at this place, or '{OTHERS}'")
    place: str = Field(description="the place of that target, exactly as the target names it")
    reading: Literal["any", "as read"] = Field(
        description="any: search every kind of ground there alike; as read: go back to standing ground first"
    )
    source: str = Field(
        description="number of the report whose words say so, or the visit that came back empty, such as V3"
    )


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


def form(
    places: Iterable[str],
    reports: Iterable[str],
    sightings: Iterable[str] = (),
    visits: Iterable[str] = (),
    look_up: bool = False,
) -> type[Answer]:
    """The form for one step, with only real places, reports, sightings and visits to choose from, so a model
    cannot invent one or leave one out. What still slips through, `Casefile.apply` refuses. `look_up` adds a field
    for asking the team's notes a question first, which is only possible before take-off."""
    names, reports, sightings = tuple(places), tuple(reports), tuple(sightings)
    spots = names + tuple(f"{side} {name}" for name in names for side in SIDES)
    undo = tuple(r for r in reports if r != "0") + sightings

    def narrowed(form: type[BaseModel], **fields) -> type[BaseModel]:
        return create_model(
            form.__name__, __base__=form, **{name: (kind, form.model_fields[name]) for name, kind in fields.items()}
        )

    person = narrowed(PersonChange, source=Literal[reports + sightings])
    where = {"place": Literal[spots]} if spots else {}  # a mission without named places: whatever is named is refused
    target = narrowed(Target, **where, source=Literal[reports + sightings])
    target = create_model(
        target.__name__,
        __base__=target,
        because=(  # left out, both mean "no change"
            Literal[reports + sightings + tuple(visits)] | None,
            Field(default=None, description=Target.model_fields["because"].description),
        ),
    )
    ground = narrowed(GroundReading, **where, source=Literal[reports + tuple(visits)])
    cleared = narrowed(Cleared, **where, source=Literal[reports])
    answer = narrowed(
        Answer,
        retract=list[Literal[undo]] if undo else list[str],
        people=list[person],
        targets=list[target],
        ground=list[ground],
        cleared=list[cleared],
    )
    if look_up:
        answer = create_model(
            "Answer",
            __base__=answer,
            look_up=(
                str | None,
                Field(
                    description="a question for the team's notes, to be answered before you fill in the rest; "
                    "null if you need none"
                ),
            ),
        )
    return answer
