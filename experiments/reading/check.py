"""From a caller's own words, does the commander name the right place, and the right part of it?

reports.json holds 30 calls written from pictures of the map by a model that never saw the team's place names, the
design or the answers; spots.json is where each person really is. Claude Sonnet reads each call alone, three times, in
the message and the form it gets in flight, and its answer goes through the real case file.

    PYTHONPATH=src python -m experiments.reading.check ask 3    asks Claude, about $0.60
    python -m experiments.reading.check score                   prints the shares and writes them to check.txt
"""

import asyncio
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
MISSING, BRIEF = 4, "The rescue team is missing four people. Nothing else is known yet."
NEAR_M = 25  # metres round the ground an answer names that still count as near


def setting(base, report: dict, chosen: dict):
    """A Canoas mission holding only the brief and this one call, and what the agent reads at its first step."""
    from lookout.agent.intel import FieldReport
    from lookout.flight import Flight

    only = (FieldReport(1, 0.0, report["sender"], report["text"]),)
    flight = Flight(replace(base, brief=BRIEF, reports=only, missing=MISSING), chosen, math.inf)
    flight.control.deliver()  # what a flight does first: reports due before take-off reach the agent
    return flight, asyncio.run(flight.control.wait())


def ask(client, news):
    from lookout.agent.step import PROMPT
    from lookout.search.answer import form

    return client.beta.messages.parse(
        model="claude-sonnet-5-5",
        max_tokens=8000,
        system=[{"type": "text", "text": PROMPT, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": news.message}],
        output_format=form(news.places, news.reports, news.sightings, news.visits),
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ).parsed_output


def widened(box, metres: float):
    return box[0] - metres, box[1] - metres, box[2] + metres, box[3] + metres


def marked(flight, report: dict, answer, spot: dict) -> dict:
    """Every place the answer names for the person, and whether they are in it."""
    from lookout.geometry import area, inside
    from lookout.search.casefile import Casefile

    onboard, x, y = flight.onboard, spot["x"], spot["y"]
    case = Casefile(MISSING, onboard.search.places.proper, onboard.search.places.parts_of)
    case.sources.add_report(0, "brief", BRIEF)
    case.sources.add_report(1, report["sender"], report["text"])
    refused, lines = case.apply(answer), []
    for t in case.targets:
        place, part = onboard.search.places.box(t.place), onboard.search.places.part_box(t.place, t.part)
        named = part or place
        lines.append(
            {
                "place": t.place,
                "part": t.part,
                "strength": t.strength,
                "in_place": inside(place, x, y),
                "in_part": inside(part, x, y) if part else None,
                "near": inside(widened(named, NEAR_M), x, y),
                "area": area(place),
                "named": area(named),
            }
        )
    return {"id": report["id"], "lines": lines, "refused": refused}


def run(repeats: int) -> None:
    import anthropic

    from lookout import models
    from lookout.missions import scenarios

    offered, client = models.read(), anthropic.Anthropic(timeout=120.0, max_retries=2)
    chosen = {
        "commander": offered["commander"]["rules"],
        "high": offered["high"]["colour"],
        "low": offered["low"]["rfdetr"],
        "judge": offered["judge"]["none"],
    }
    base = scenarios.load("canoas-few-clues")
    reports = json.loads((HERE / "reports.json").read_text())
    spots = {s["id"]: s for s in json.loads((HERE / "spots.json").read_text())}
    settings = {r["id"]: setting(base, r, chosen) for r in reports}

    def one(report: dict) -> dict:
        flight, news = settings[report["id"]]
        return marked(flight, report, ask(client, news), spots[report["id"]])

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, reports * repeats))
    (HERE / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def score() -> None:
    rows = [json.loads(line) for line in (HERE / "answers.jsonl").read_text().splitlines()]

    def named(what: str) -> float:
        """The share of answers with a line that has this."""
        return mean(any(line[what] for line in r["lines"]) for r in rows)

    parts = [line["in_part"] for r in rows for line in r["lines"] if line["part"] and line["in_place"]]
    text = (
        f"{len(rows)} answers to {len({r['id'] for r in rows})} calls\n"
        f"  the person is in a place the agent named:       {named('in_place'):.0%}\n"
        f"  the person is within 25 m of the ground named:  {named('near'):.0%}\n"
        f"  a part of the place was named:                  {named('part'):.0%}\n"
        f"  when the place was right, so was the part:      {mean(parts):.0%} of {len(parts)}\n"
    )
    (HERE / "check.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "ask" else score()
