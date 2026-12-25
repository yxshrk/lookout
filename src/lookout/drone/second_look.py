"""Doubtful spots, sent out for a second look while the drone flies on (what is asked is in vision/judge.py).

Each photo's doubtful spots go out in one call, in the background. The drone never waits for an answer; `answered`
gives the ones that have come back.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from ..aircraft import Frame
from ..vision.judge import Answer, Judge, Spot, sheet
from .leads import Seen

AT_ONCE = 4  # calls out at the same time


@dataclass
class Call:
    """The cut-outs of one photo, sent out."""

    answers: Future
    photo: int
    spots: list[tuple[float, float, float]]  # where each cut-out is on the ground, and its score, in sheet order
    places: set[str]  # target places whose visit waits for the answers


@dataclass(frozen=True)
class SecondLook:
    """What came back for one photo."""

    photo: int
    answers: list[Answer]  # one for each cut-out, in sheet order
    people: list[tuple[float, float, float]]  # where the spots that are a person are, and their scores
    failed: str | None = None  # why there is no answer, if there is none


class SecondLooks:
    def __init__(self, judge: Judge | None) -> None:
        """Without a judge no spot is worth asking about, so nothing is ever sent."""
        self.judge = judge
        self.floor = judge.floor if judge else math.inf  # the lowest detector score worth a second look
        self.out: list[Call] = []  # sent, no answers yet
        self._pool = ThreadPoolExecutor(max_workers=AT_ONCE)

    def ask(self, frame: Frame, doubtful: list[Seen], places_at: Callable[[float, float], list[str]]) -> Call:
        """Send the spots out, or the highest scores of them if there are too many for one sheet."""
        picture, chosen = sheet(frame.image, frame.gsd, [Spot(d.px, d.py, d.score) for d in doubtful])
        spots = [(*frame.to_world(spot.x, spot.y), spot.score) for spot in chosen]
        places = {place for x, y, *_ in [(frame.x, frame.y), *spots] for place in places_at(x, y)}
        call = Call(self._pool.submit(self.judge.judge, picture, len(chosen)), frame.index, spots, places)
        self.out.append(call)
        return call

    def answered(self) -> list[SecondLook]:
        """The ones that have come back since the last time."""
        back = [call for call in self.out if call.answers.done()]
        self.out = [call for call in self.out if call not in back]
        return [_look(call) for call in back]

    def waits_for(self, place: str) -> bool:
        """Whether an answer about a photo of this place is still out."""
        return any(place in call.places for call in self.out)

    @property
    def answered_by(self) -> list[str]:
        """The model that really answered each call."""
        return self.judge.answered_by if self.judge else []

    def close(self) -> None:
        """No more photos will come. The calls that are out still get their answers."""
        self._pool.shutdown(wait=False)


def _look(call: Call) -> SecondLook:
    try:
        answers = call.answers.result()
    except Exception as error:  # noqa: BLE001 - whatever went wrong, the drone flies on without this answer
        return SecondLook(call.photo, [], [], failed=str(error)[:200])
    people = [spot for spot, answer in zip(call.spots, answers) if answer == "person"]
    return SecondLook(call.photo, list(answers), people)
