"""Everything that may be a person, from the first photo of it until it is settled.

A fixed rule acts on the detector's score. A low one is ignored and a high one reported. For anything between, the
drone goes down for a closer look, and for a second one if the first does not settle it. Each new photo is matched with
the leads there are, so that one person seen five times stays one lead.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

from ..aircraft import Frame
from ..vision.detect import clothing
from .rules import Rules


class Seen(NamedTuple):
    """Something the detector saw in one photo."""

    x: float  # where it is on the ground
    y: float
    score: float
    px: float  # and in the photo
    py: float
    size: float  # of its box, in pixels


@dataclass
class Lead:
    id: int
    x: float
    y: float
    score: float
    photo_id: int  # the newest photo that settled anything about it
    t: float  # when it was first seen
    status: Literal["open", "confirmed", "unsure", "rejected"] = "open"
    note: str = ""
    wearing: str | None = None  # one or two main colours of the clothes
    looks: list[float] = field(default_factory=list)  # detector score of each closer look, 0 if it saw nothing
    first_photo: int = -1  # the search photo it was first seen in


class Leads:
    def __init__(self, rules: Rules, close_m: float, changed: Callable[[Lead], None]) -> None:
        """`close_m`: photos from no higher than this count as closer looks. `changed` hears of every step of a lead."""
        self.rules, self.close_m, self.changed = rules, close_m, changed
        self.all: list[Lead] = []  # a lead's id is its place in this list

    def open(self) -> list[Lead]:
        """The ones that still need a closer look."""
        return [v for v in self.all if v.status == "open"]

    def reported(self) -> list[Lead]:
        """What the rescue team is told of: everyone confirmed, and everyone who could not be settled."""
        return [v for v in self.all if v.status in ("confirmed", "unsure")]

    def settle(self, lead: Lead, status: str, note: str) -> None:
        lead.status, lead.note = status, note
        self.changed(lead)

    def is_close(self, frame: Frame) -> bool:
        return frame.altitude <= self.close_m + 0.5

    # ----------------------------------------------------------- the detector's photos

    def take_in(self, frame: Frame, people: list[Seen]) -> None:
        """Decide about everything the detector saw in a photo."""
        close, shown = self.is_close(frame), {}  # shown: lead -> what this photo shows of it
        for seen, lead in self._who_is_who(people):
            if self._is_fresh(seen, lead, close):
                lead = self._take_up(lead, seen.x, seen.y, seen.score, frame, frame.t)
                if seen.score >= self.rules.sure_above:
                    self.settle(lead, "confirmed", f"Clear from {frame.altitude:.0f} m.")
                elif not close:
                    lead.note = f"Seen from {frame.altitude:.0f} m. Going down for a closer look."
                    self.changed(lead)
            if lead:
                shown[lead.id] = seen
        if close:
            for lead in self.all:
                if lead.status == "open" and frame.contains(lead.x, lead.y):
                    self._weigh(lead, frame, shown.get(lead.id))

    def _is_fresh(self, seen: Seen, lead: Lead | None, close: bool) -> bool:
        """Whether this starts a lead. What was ruled out is taken up again once it would be reported without another
        closer look."""
        if lead is None:
            return seen.score >= self.rules.ignore_below
        sure = seen.score >= self.rules.sure_above or (close and seen.score >= self.rules.confirm_above)
        return lead.status == "rejected" and sure

    def _who_is_who(self, people: list[Seen]) -> list[tuple[Seen, Lead | None]]:
        """The people in one photo, each with the lead it is, or None for somebody new. Boxes closer than `apart_m` are
        one person. A lead is at most one of the people, nearest first, so two side by side stay two. What was ruled
        out stands for its own spot only, not for the ground round it, and only for people who are no other lead."""
        apart: list[Seen] = []
        for seen in sorted(people, key=lambda s: -s.score):
            if all(math.dist(seen[:2], other[:2]) >= self.rules.apart_m for other in apart):
                apart.append(seen)
        pairs = sorted(
            (v.status == "rejected", math.dist(seen[:2], (v.x, v.y)), i, v.id)
            for i, seen in enumerate(apart)
            for v in self.all
        )
        found: dict[int, int] = {}  # person in the photo -> lead
        for ruled_out, far, i, lead in pairs:
            reach = self.rules.apart_m if ruled_out else self.rules.same_place_m
            if far <= reach and i not in found and lead not in found.values():
                found[i] = lead
        return [(seen, self.all[found[i]] if i in found else None) for i, seen in enumerate(apart)]

    def _take_up(self, ruled_out: Lead | None, x: float, y: float, score: float, frame: Frame, t: float) -> Lead:
        """A new lead, or one that was ruled out and is seen again: that one starts afresh from this photo."""
        lead = Lead(
            ruled_out.id if ruled_out else len(self.all),
            x,
            y,
            score,
            frame.index,
            t,
            wearing=clothing(frame, x, y),
            first_photo=frame.index,
        )
        self.all[lead.id : lead.id + 1] = [lead]
        return lead

    def _weigh(self, lead: Lead, frame: Frame, shown: Seen | None) -> None:
        """Weigh one closer look at a lead, and what it showed of it, together with any before it."""
        lead.looks.append(shown.score if shown else 0.0)
        lead.photo_id = frame.index
        if shown:
            lead.x, lead.y = shown.x, shown.y
            lead.wearing = clothing(frame, lead.x, lead.y) or lead.wearing
        average = sum(lead.looks) / len(lead.looks)
        seen = f"{'Looks' if len(lead.looks) > 1 else 'Look'} from {frame.altitude:.0f} m"
        if average >= self.rules.confirm_above:
            lead.score = average
            self.settle(lead, "confirmed", f"{seen}: still looks like a person ({average:.0%}).")
        elif average < self.rules.reject_below:
            self.settle(lead, "rejected", f"{seen}: not a person ({average:.0%}).")
        elif len(lead.looks) >= len(self.rules.look_altitudes_m):
            lead.score = average
            self.settle(lead, "unsure", f"{seen}: still not clear ({average:.0%}).")
        else:
            lead.note = f"{seen}: not settled ({average:.0%}). Looking again."
            self.changed(lead)

    # ----------------------------------------------------------- the second look

    def not_known(self, doubtful: list[Seen], clear: list[Seen], frame: Frame) -> list[Seen]:
        """The doubtful spots of a photo that are worth a second look. One near a lead, or near someone clear in the
        same photo, is the same person seen again. But a lead that was ruled out, or that this closer look may rule
        out, hides nobody."""
        close = self.is_close(frame)
        known = [v for v in self.all if v.status in ("confirmed", "unsure") or (v.status == "open" and not close)]
        return [
            d
            for d in doubtful
            if self._nearest(known, d.x, d.y) is None
            and all(math.dist(d[:2], c[:2]) > self.rules.same_place_m for c in clear)
        ]

    def add_judged(self, frame: Frame, x: float, y: float, score: float, t: float) -> None:
        """The second look says that there is a person. They stay unsure, as the detector's own unsure ones do."""
        if self._nearest([v for v in self.all if v.status != "rejected"], x, y) is None:
            lead = self._take_up(self._nearest(self.all, x, y), x, y, score, frame, t)
            self.settle(lead, "unsure", f"Second look at a cut-out from {frame.altitude:.0f} m: a person.")

    def _nearest(self, leads: list[Lead], x: float, y: float) -> Lead | None:
        """The one of these leads that stands for this spot, if any does."""
        best = min(leads, key=lambda v: math.dist((v.x, v.y), (x, y)), default=None)
        return best if best and math.dist((best.x, best.y), (x, y)) <= self.rules.same_place_m else None
