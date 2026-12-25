"""Scoring a mission's reports against where the people really were."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..drone.news import ReportedPerson
from ..simulator.scene import Placed


@dataclass
class Score:
    total: int  # people in the scene
    found: int  # people with a report within the match radius
    false_alarms: int  # reports that matched nobody
    matches: list[tuple[int, int]]  # (report index, person index)
    bystanders: list[int]  # reports of real people who are in the map but not missing, neither found nor false

    @property
    def recall(self) -> float:
        return self.found / self.total if self.total else 1.0

    @property
    def precision(self) -> float:
        reported = self.found + self.false_alarms
        return self.found / reported if reported else 1.0


# a report this close lands on the person: a drawn person is about 0.5 x 1.7 m, a report is where the box was
FIND_M = 2.0


def score_reports(
    reports: list[ReportedPerson],
    persons: list[Placed],
    radius_m: float = FIND_M,
    bystanders: Sequence[tuple[float, float]] = (),
    bystander_m: float = 2.0,
) -> Score:
    """Match reports to people one-to-one, closest pairs first. A report counts
    only if it is within `radius_m` of a person, which by default means the
    drone's box was on them: a looser rule would credit a box on the shrub
    beside them. A second report of an already-found
    person is a false alarm, because it would send a team for nothing.

    `bystanders` are people who happened to be there when the map was
    photographed. Seeing them is right, but they are not who is missing. A
    report must land within `bystander_m` of one: in a busy street, anything
    looser would excuse real mistakes."""
    pairs = sorted(
        (math.hypot(r.x - p.x, r.y - p.y), ri, pi) for ri, r in enumerate(reports) for pi, p in enumerate(persons)
    )
    used_r, used_p, matches = set(), set(), []
    for dist, ri, pi in pairs:
        if dist > radius_m:
            break
        if ri in used_r or pi in used_p:
            continue
        used_r.add(ri)
        used_p.add(pi)
        matches.append((ri, pi))
    others = [
        ri
        for ri, r in enumerate(reports)
        if ri not in used_r and any(math.dist((r.x, r.y), b) <= bystander_m for b in bystanders)
    ]
    return Score(
        total=len(persons),
        found=len(matches),
        false_alarms=len(reports) - len(matches) - len(others),
        matches=sorted(matches),
        bystanders=others,
    )
