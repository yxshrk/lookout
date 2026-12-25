"""Scores the held-out benchmark from flights.jsonl, by the rules set before any flight (docs/design-log.md, section
19).

    python -m experiments.benchmark.score        prints the tables and writes them to score.txt

The table and the comparisons use only the missions that every one of the five commanders has flown. All fifty missions,
with three commanders, are scored by score_fifty.py.
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MAIN = ("sonnet", "perfect", "rules", "qwen", "alone")
PAIRS = [
    ("sonnet", "qwen"),
    ("sonnet", "rules"),
    ("sonnet", "alone"),
    ("qwen", "rules"),
    ("qwen", "alone"),
    ("perfect", "sonnet"),
]
# failed tries: three steps in a row, two tries each. On the code of these flights the drone was then on its own
GIVEN_UP = 6
NUMBER = {3: "three", 5: "five"}
CLUES = ("clear", "late", "brief", "corrected", "hearsay", "clothes", "unknown")


def count(flight: dict, what: str, mentioned: bool | None = None) -> int:
    return sum(p[what] for p in flight["people"] if mentioned is None or p["mentioned"] == mentioned)


def near(person: dict) -> bool:
    """A report within 5 m of them. A flight that reported nobody has no nearest one."""
    return person["nearest_m"] is not None and person["nearest_m"] <= 5


def share(flight: dict) -> float:
    """The main figure: of the missing people whose place a report or the brief gives, the share in a low photo."""
    return count(flight, "photographed", True) / count(flight, "mentioned")


def paired(first: list[float], second: list[float], rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean difference a mission, and its 90% range from drawing the missions again 10,000 times."""
    difference = np.array(first) - np.array(second)
    draws = difference[rng.integers(0, len(difference), (10_000, len(difference)))].mean(1)
    return float(difference.mean()), *map(float, np.percentile(draws, [5, 95]))


def report(flights: list[dict], arms: Sequence[str] = MAIN, pairs: Sequence[tuple[str, str]] = PAIRS) -> str:
    by = {arm: {f["mission"]: f for f in flights if f["arm"] == arm} for arm in arms}
    common = sorted(set.intersection(*(set(by[arm]) for arm in arms)))
    codes = sorted({f["code"] for f in flights})
    out = [
        f"{len(flights)} flights; {len(common)} missions flown by all {NUMBER[len(arms)]} commanders: "
        f"{common[0]} to {common[-1]}",
        f"code: {', '.join(codes)}" + ("   WARNING: not all flown on the same code" if len(codes) > 1 else ""),
        "",
    ]
    out.append(
        f"{'':9}{'mentioned, in':>15}{'found':>10}{'within':>8}{'not mentioned,':>16}{'false alarms':>14}"
        f"{'refused':>12}{'failed':>8}"
        f"{'wrong':>7}{'s a':>7}{'$ a':>8}"
    )
    out.append(
        f"{'':9}{'a low photo':>15}{'(2 m)':>10}{'5 m':>8}{'in a low photo':>16}{'a flight':>14}{'lines':>12}"
        f"{'tries':>8}"
        f"{'safe':>7}{'step':>7}{'flight':>8}"
    )
    for arm in arms:
        mine = [by[arm][m] for m in common]
        people = [p for f in mine for p in f["people"]]
        silent = [p for p in people if not p["mentioned"]]
        steps = [s for f in mine for s in f["step_seconds"]]
        out.append(
            f"{arm:9}{sum(count(f, 'photographed', True) for f in mine):>9} of {len(people) - len(silent):<3}"
            f"{sum(p['found'] for p in people):>4} of {len(people):<3}{sum(near(p) for p in people):>6}"
            f"{sum(p['photographed'] for p in silent):>11} of {len(silent):<2}"
            f"{np.mean([f['false_alarms'] for f in mine]):>14.1f}"
            f"{sum(len(f['refused']) for f in mine):>6} of {sum(f['lines'] for f in mine):<3}"
            f"{sum(f['failed_steps'] for f in mine):>7}"
            f"{sum(not ok for f in mine for _, _, ok in f['safe_calls']):>7}{np.mean(steps) if steps else 0:>7.1f}"
            f"{np.mean([f['dollars'] + f['judge_dollars'] for f in mine]):>8.2f}"
        )
    out += ["", "Missing people in a low photo, by kind of clue", f"{'':9}" + "".join(f"{c:>11}" for c in CLUES)]
    for arm in arms:
        people = [p for m in common for p in by[arm][m]["people"]]
        out.append(
            f"{arm:9}"
            + "".join(
                f"{sum(p['photographed'] for p in people if p['clue'] == c):>5} of "
                f"{sum(p['clue'] == c for p in people):<2}"
                for c in CLUES
            ).rstrip()
        )
    out += [
        "",
        "Lines that take something out of the search, against the mission's key, each counted once a flight "
        "(added after the flights)",
        f"{'':9}{'a place called empty':>28}{'a report taken back':>28}",
    ]
    for arm in arms:
        cleared, back = (
            [right for m in common for *_, right in {tuple(line) for line in by[arm][m][kind]}]
            for kind in ("cleared", "taken_back")
        )
        out.append(
            f"{arm:9}{f'{len(cleared) - sum(cleared)} of {len(cleared)} wrong':>28}"
            f"{f'{len(back) - sum(back)} of {len(back)} wrong':>28}"
        )
    rng = np.random.default_rng(20261222)
    out += ["", "First commander minus second, a mission: mean and 90% range. Shown only if the range leaves out zero."]
    for title, value, scale, unit in (
        ("share of mentioned people in a low photo", share, 100, "%"),
        ("people found", lambda f: count(f, "found"), 1, ""),
    ):
        out.append(f"  {title}")
        for a, b in pairs:
            mean, low, high = paired([value(by[a][m]) for m in common], [value(by[b][m]) for m in common], rng)
            out.append(
                f"    {a + ' - ' + b:18}{mean * scale:+7.2f}{unit}  ({low * scale:+.2f} to {high * scale:+.2f}{unit})  "
                f"{'shown' if low > 0 or high < 0 else 'not shown'}"
            )
    # not one of the rules set before the flights: added when one commander turned out to have been lost before take-off
    lost = {m: arm for arm in arms for m in common if by[arm][m]["failed_steps"] >= GIVEN_UP}
    if lost:
        kept = [m for m in common if m not in lost]
        out += [
            "",
            "Added after the flights. The drone was left on its own after three steps without an answer on "
            + ", ".join(f"{m} ({arm})" for m, arm in lost.items())
            + ". Without that:",
        ]
        for arm in arms:
            mine = [by[arm][m] for m in kept]
            out.append(
                f"  {arm:9}{sum(count(f, 'photographed', True) for f in mine):>3} of "
                f"{sum(count(f, 'mentioned') for f in mine)} mentioned, in a low photo"
                f"{sum(count(f, 'found') for f in mine):>5} of {sum(len(f['people']) for f in mine)} found"
            )
        without_them = ("share of mentioned", share, 100, "%"), ("people found", lambda f: count(f, "found"), 1, "")
        for title, value, scale, unit in without_them if "qwen" in arms else ():
            mean, low, high = paired([value(by["sonnet"][m]) for m in kept], [value(by["qwen"][m]) for m in kept], rng)
            out.append(
                f"  sonnet - qwen, {title}: {mean * scale:+.2f}{unit}  ({low * scale:+.2f} to "
                f"{high * scale:+.2f}{unit})"
            )
    out += [
        "",
        f"Claude cost ${sum(f['dollars'] + f['judge_dollars'] for f in flights):.2f} for all {len(flights)} flights.",
    ]
    return "\n".join(out) + "\n"


def score() -> None:
    text = report([json.loads(line) for line in (HERE / "flights.jsonl").read_text().splitlines()])
    (HERE / "score.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    score()
