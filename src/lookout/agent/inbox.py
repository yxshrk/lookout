"""What the agent has not dealt with yet."""

from __future__ import annotations

from ..drone.news import EndedVisit, SeenPerson, Unread

BRIEF = 0  # the number of the brief among the reports


class Inbox:
    """New reports, what the drone has to tell, and the lines of the last answer that were refused. News counts as read
    only once the agent has answered: a step that got no answer leaves all of it to the next one."""

    def __init__(self, from_drone: Unread) -> None:
        self._from_drone = from_drone
        self._new_reports = [BRIEF]  # in no step so far
        self._reports: list[int] = []  # what the last step held, until it is answered
        self._items: list[EndedVisit | SeenPerson] = []
        self._refused: list[str] = []
        self._to_correct = False  # the refused lines are worth a step of their own
        self._corrected = False  # the answer before had refused lines too

    def add_report(self, number: int) -> None:
        self._new_reports.append(number)

    def has_new_reports(self) -> bool:
        return bool(self._new_reports)

    def has_news(self) -> bool:
        return self.has_new_reports() or self._from_drone.wake or self._to_correct

    def has_unanswered_reports(self) -> bool:
        return bool(self._reports)

    def read(self) -> tuple[list[int], list[EndedVisit | SeenPerson], list[str]]:
        """Everything for one step: the reports, what the drone has to tell, and the refused lines."""
        self._reports = sorted({*self._reports, *self._new_reports})
        self._items = [*self._items, *self._from_drone.take()]
        refused, self._refused = self._refused, []
        self._new_reports, self._to_correct = [], False
        return self._reports, self._items, refused

    def answered(self, refused: list[str]) -> None:
        self._reports, self._items, self._refused = [], [], refused
        self._to_correct = bool(refused) and not self._corrected  # one step to correct them, not a loop
        self._corrected = bool(refused)
