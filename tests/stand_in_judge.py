"""A judge for the tests, in place of Claude."""

import time

from PIL import Image

from lookout.vision.judge import Answer, JudgeFailed
from lookout.vision.sight import Sight


class StandInJudge:
    """Gives the same answer to every cut-out after `seconds` of real time, or fails."""

    def __init__(
        self,
        answer: Answer = "person",
        seconds: float = 0.0,
        fail: bool = False,
        floor: float = 0.20,
        sight: Sight = Sight(),
        others_in: float = 5.0,
    ) -> None:
        self.answer, self.seconds, self.fail = answer, seconds, fail
        self.floor, self.sight, self.others_in = floor, sight, others_in
        self.sheets: list[int] = []  # how many cut-outs each call had
        self.answered_by: list[str] = []

    def judge(self, picture: Image.Image, count: int) -> list[Answer]:
        time.sleep(self.seconds)
        self.sheets.append(count)
        if self.fail:
            raise JudgeFailed("the stand-in judge fails on purpose")
        return [self.answer] * count
