"""What the people on the ground know: field reports, named places and guidance.

Reports arrive while the drone is flying, each at its own time. They are
written by people, so some are vague, out of date or wrong, and a later one
may cancel an earlier one. Nothing here judges them. That is the agent's job.

Search is plain keyword ranking (BM25). With a few dozen short files it needs
no embeddings and no vector database, and a report typed in mid-flight can be
found the moment it arrives.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

STOPWORDS = frozenset("a an and are as at be been but by for from had has have he her his if in into is it its may near "
                      "not of on or our she so that the their them then there they this to was we were what when where "
                      "which who will with you your".split())


@dataclass(frozen=True)
class Place:
    """A named spot on the team's map: a rectangle in metres."""

    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    about: str = ""

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


@dataclass(frozen=True)
class FieldReport:
    id: int
    t: float  # mission time it arrived, seconds; 0 means known before take-off
    source: str
    text: str


@dataclass(frozen=True)
class Document:
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    title: str
    text: str
    score: float


def words(text: str) -> list[str]:
    """Lower-case words with plural and common verb endings cut off, so "tracks" finds "track"."""
    out = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        for ending in ("ing", "ers", "er", "ed", "es", "s"):
            if word.endswith(ending) and len(word) - len(ending) >= 4:
                word = word[:-len(ending)]
                break
        out.append(word)
    return out


@dataclass
class Intel:
    brief: str
    places: list[Place] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)
    scheduled: list[FieldReport] = field(default_factory=list)  # still to come; never shown to the agent
    reports: list[FieldReport] = field(default_factory=list)

    def deliver(self, now: float) -> list[FieldReport]:
        """Move every report that is due by `now` into the feed and return the new ones."""
        due = sorted((r for r in self.scheduled if r.t <= now), key=lambda r: (r.t, r.id))
        self.scheduled = [r for r in self.scheduled if r.t > now]
        self.reports += due
        return due

    def add(self, now: float, source: str, text: str) -> FieldReport:
        """A report typed in by someone during the mission."""
        number = 1 + max((r.id for r in [*self.reports, *self.scheduled]), default=0)
        report = FieldReport(number, now, source, text)
        self.reports.append(report)
        return report

    def search(self, query: str, limit: int = 4) -> list[Hit]:
        """The sections and reports that best match the query, best first."""
        entries = [(d.title, part) for d in self.documents for part in _sections(d.text)]
        entries += [(f"Report {r.id}, {r.source}, at {r.t:.0f} s", r.text) for r in self.reports]
        entries += [(f"Place: {p.name}", f"{p.about} x {p.x0:.0f}-{p.x1:.0f}, y {p.y0:.0f}-{p.y1:.0f}") for p in self.places]
        return _rank(query, entries, limit)


def _sections(text: str) -> list[str]:
    """Split a document at blank lines, keeping each heading with the text under it."""
    out, heading = [], ""
    for block in (b.strip() for b in re.split(r"\n\s*\n", text)):
        if not block:
            continue
        if block.startswith("#") and "\n" not in block:
            heading = block.lstrip("# ").strip()
        else:
            out.append(f"{heading}: {block}" if heading else block)
    return out


def _rank(query: str, entries: list[tuple[str, str]], limit: int, k1: float = 1.5, b: float = 0.75) -> list[Hit]:
    wanted = set(words(query))
    bags = [Counter(words(f"{title} {text}")) for title, text in entries]
    if not wanted or not bags:
        return []
    lengths = [sum(bag.values()) for bag in bags]
    average = sum(lengths) / len(lengths) or 1
    rarity = {w: math.log(1 + (len(bags) - n + 0.5) / (n + 0.5))
              for w in wanted if (n := sum(w in bag for bag in bags))}
    hits = []
    for (title, text), bag, length in zip(entries, bags, lengths):
        score = sum(idf * bag[w] * (k1 + 1) / (bag[w] + k1 * (1 - b + b * length / average)) for w, idf in rarity.items())
        if score > 0:
            hits.append(Hit(title, text, round(score, 3)))
    return sorted(hits, key=lambda h: -h.score)[:limit]
