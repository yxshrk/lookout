"""What an answer of the agent can rest on: reports, sightings and the drone's own visits.

Every line the agent writes names one of them. Taking a report or a sighting back undoes whatever rests on it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Report:
    number: int  # 0 is the brief
    sender: str
    text: str


def source_key(text: str | int) -> str:
    """The short name of a source: "4", 4 and "report 4" are report 4; "s2" and "sighting S2" are sighting S2; "visit
    V3" is visit V3, and "03" is report 3."""
    plain = str(text).strip().lower().removeprefix("report").removeprefix("sighting").removeprefix("visit").strip(" #.")
    if plain.isascii() and plain.isdigit():
        return str(int(plain))
    return plain.upper() if plain.startswith(("s", "v")) else plain


class Sources:
    def __init__(self) -> None:
        self.reports: dict[int, Report] = {}
        self.sightings: set[str] = set()
        self.visits: dict[str, str] = {}  # V1, V2, ... and the target place each one was to
        self.taken_back: set[str] = set()

    def add_report(self, number: int, sender: str, text: str) -> None:
        self.reports[number] = Report(number, sender, text)

    def add_sighting(self, name: str) -> None:
        self.sightings.add(source_key(name))

    def add_visit(self, place: str) -> str:
        """Returns the name the visit goes by from now on: V1, V2, ..."""
        name = f"V{len(self.visits) + 1}"
        self.visits[name] = place
        return name

    def standing(self) -> tuple[list[str], list[str]]:
        """The reports and the sightings that have not been taken back."""
        return (
            [str(number) for number in sorted(self.reports) if str(number) not in self.taken_back],
            sorted(self.sightings - self.taken_back),
        )

    def take_back(self, text: str) -> str | None:
        """Take back a report or a sighting. Returns the refusal, if it cannot be done."""
        key = source_key(text)
        if key == "0":
            return "The brief cannot be taken back."
        if key in self.visits:
            return (
                f"Visit {key} cannot be taken back: it is what the drone did. To trust the ground reading there "
                "again, set it to 'as read'."
            )
        if not self._known(key):
            return f"Nothing taken back: there is no report or sighting {text!r}."
        self.taken_back.add(key)
        return None

    def problem(self, text: str, only_a_report_can: str | None = None) -> str | None:
        """Why this cannot be the source of a line, if it cannot. `only_a_report_can`: what the line says, where the
        drone's own sightings are not enough."""
        key = source_key(text)
        if key in self.visits:
            return "a visit can only be the source of a ground reading. Name the report that says this."
        if not self._known(key):
            return f"there is no report or sighting {text!r}."
        if key in self.taken_back:
            return f"{'report' if key.isdigit() else 'sighting'} {key} has been taken back."
        if only_a_report_can and not key.isdigit():
            return f"only a report can {only_a_report_can}, not what the drone saw."
        return None

    def visit_problem(self, key: str, place: str) -> str | None:
        """Why a visit says nothing about this place, if it does not."""
        return None if self.visits[key] == place else f"visit {key} was to {self.visits[key]}, not to this place."

    def _known(self, key: str) -> bool:
        return key in self.sightings or (key.isascii() and key.isdigit() and int(key) in self.reports)  # not "²"
