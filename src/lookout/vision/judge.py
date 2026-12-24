"""The second look (docs/design-log.md, section 15, part D): spots the detector was unsure about, cut out and judged.

The detector has already looked at the whole photo. Each spot it scored between the judge's floor and 0.62 is cut out,
4 x 4 m of ground round it, and up to 24 of them, highest scores first, go on one numbered sheet. A model that can see
answers each number with person, not a person, or cannot tell. It never sees the whole photo, a score, a report, the
people list or the map. Only the cut-outs leave the drone.
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from ..agent.planners import claude_failed
from ..drone.belief import Sight

SIDE_M = 4.0  # each cut-out shows 4 x 4 m of ground
MOST = 24  # at most this many cut-outs a photo, highest scores first
TILE = 230  # pixels a cut-out is shown at on the sheet
ACROSS = 6  # cut-outs in a row

Answer = Literal["person", "not a person", "cannot tell"]

INSTRUCTIONS = """You are the second look of a search-and-rescue drone flying over a flooded city. The drone's person \
detector has already looked at a photo and was unsure about some spots. Each numbered picture on the sheet is a \
cut-out of 4 x 4 m of ground round one such spot, seen from straight above, with the spot at its centre.

For each number, answer:
- person: there is a person at or near the centre, standing, sitting, lying, wading or in a boat;
- not a person: it is something else;
- cannot tell: you cannot decide.

From straight above a standing person is mostly head and shoulders, and a person lying down is up to about 1.8 m \
long, so less than half the cut-out's width. Many things look a little like a person: posts, bins, bushes, heaps of \
rubbish, shadows, and parts of cars, roofs and walls. A wrong "person" sends a ground team to check, while a person \
missed here can still be found in another photo, so answer person only when you can see a person. Answer every \
number once."""


class Verdict(BaseModel):
    number: int = Field(description="The number written above the cut-out")
    answer: Answer


class Verdicts(BaseModel):
    verdicts: list[Verdict]


@dataclass(frozen=True)
class Spot:
    """A doubtful spot: its pixel in the photo and the detector's score."""

    x: float
    y: float
    score: float


class JudgeFailed(Exception):
    """The judge gave no usable answer, so the photo's doubtful spots are dropped, as with no judge."""


def sheet(image: np.ndarray, gsd: float, spots: list[Spot]) -> tuple[Image.Image, list[Spot]]:
    """The cut-outs of the doubtful spots, numbered from 1 on one sheet, highest scores first and at most MOST, and the
    spots in the order of their numbers. Past the photo's edge a cut-out repeats the edge's pixels."""
    chosen = sorted(spots, key=lambda spot: -spot.score)[:MOST]
    half = max(1, round(SIDE_M / gsd / 2))
    padded = np.pad(np.asarray(image)[..., :3], ((half, half), (half, half), (0, 0)), mode="edge")
    rows = max(1, -(-len(chosen) // ACROSS))
    out = Image.new("RGB", (ACROSS * (TILE + 10), rows * (TILE + 32)), "white")
    draw = ImageDraw.Draw(out)
    for i, spot in enumerate(chosen):
        x, y = int(round(spot.x)), int(round(spot.y))  # the spot is at the centre of padded[y:y+2h, x:x+2h]
        tile = Image.fromarray(padded[y:y + 2 * half, x:x + 2 * half]).resize((TILE, TILE), Image.Resampling.LANCZOS)
        u, v = (i % ACROSS) * (TILE + 10) + 5, (i // ACROSS) * (TILE + 32) + 26
        out.paste(tile, (u, v))
        draw.text((u + 2, v - 23), str(i + 1), fill="black", font_size=18)
    return out, chosen


class ClaudeJudge:
    """Claude looks at the sheet. Needs `ant auth login` or ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-sonnet-5-5", effort: str = "low", client=None, floor: float = 0.20,
                 sight: Sight = Sight(), others_in: float = 5.0) -> None:
        """`floor`: the lowest detector score worth a second look. `sight`: the share of people spotted in one photo
        with this judge, and `others_in`: one sighting of somebody who is not missing in this many photos with it,
        both measured (models.toml says where). The search maths plans with them."""
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=300.0, max_retries=1)  # no deadline; one retry, then no judge
        self.client, self.model, self.effort = client, model, effort
        self.floor, self.sight, self.others_in = floor, sight, others_in
        self.answered_by: list[str] = []  # the model that really answered each call: a fallback can be another one

    def judge(self, picture: Image.Image, count: int) -> tuple[list[Answer], object]:
        """One answer for each number on the sheet, in order, and the call's token usage. A number left unanswered
        counts as cannot tell."""
        import anthropic

        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=92)
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.b64encode(buffer.getvalue()).decode()}},
                   {"type": "text", "text": f"The sheet has {count} cut-outs, numbered 1 to {count}."}]
        try:
            response = self.client.beta.messages.parse(
                model=self.model, max_tokens=8000, system=INSTRUCTIONS, messages=[{"role": "user", "content": content}],
                output_format=Verdicts, output_config={"effort": self.effort},
                # if a safety filter declines, the API retries on another Claude model instead of failing
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
        except anthropic.AnthropicError as error:
            raise JudgeFailed(claude_failed(error)) from error
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise JudgeFailed(f"Claude stopped without an answer ({response.stop_reason})")
        self.answered_by.append(getattr(response, "model", self.model))
        answers = {v.number: v.answer for v in response.parsed_output.verdicts}
        return [answers.get(n, "cannot tell") for n in range(1, count + 1)], response.usage


class StandInJudge:
    """For tests: gives the same answer to every cut-out after `seconds` of real time, or fails."""

    def __init__(self, answer: Answer = "person", seconds: float = 0.0, fail: bool = False, floor: float = 0.20,
                 sight: Sight = Sight(), others_in: float = 5.0) -> None:
        self.answer, self.seconds, self.fail = answer, seconds, fail
        self.floor, self.sight, self.others_in = floor, sight, others_in
        self.sheets: list[int] = []  # how many cut-outs each call had

    def judge(self, picture: Image.Image, count: int) -> tuple[list[Answer], object]:
        time.sleep(self.seconds)
        self.sheets.append(count)
        if self.fail:
            raise JudgeFailed("the stand-in judge fails on purpose")
        return [self.answer] * count, None

