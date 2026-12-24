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

HERE = Path(__file__).parent
MISSING, BRIEF = 4, "The rescue team is missing four people. Nothing else is known yet."


def setting(base, report: dict, chosen: dict):
    """A Canoas mission holding only the brief and this one call, and what the agent reads at its first step."""
    from lookout.agent.intel import FieldReport
    from lookout.web.live import Flight

    only = (FieldReport(1, 0.0, report["sender"], report["text"]),)
    flight = Flight(replace(base, brief=BRIEF, reports=only, missing=MISSING), chosen, math.inf)
    flight.control._deliver()  # what a flight does first: reports due before take-off reach the agent
    return flight, asyncio.run(flight.control.wait())


def ask(client, news):
    from lookout.agent.casefile import form
    from lookout.agent.step import PROMPT

    return client.beta.messages.parse(
        model="claude-sonnet-5-5", max_tokens=8000, system=[{"type": "text", "text": PROMPT, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": news.message}], output_format=form(news.places, news.reports, news.sightings, news.visits),
        output_config={"effort": "low"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default").parsed_output


def marked(flight, report: dict, answer, spot: dict) -> dict:
    """Every place the answer names for the person, and whether they are in it."""
    from lookout.agent.casefile import Casefile

    onboard, x, y = flight.onboard, spot["x"], spot["y"]
    case = Casefile(MISSING, onboard._proper, onboard.parts_of)
    case.add_report(0, "brief", BRIEF)
    case.add_report(1, report["sender"], report["text"])
    refused, lines = case.apply(answer), []
    inside = lambda box, metres=0: box[0] - metres <= x <= box[2] + metres and box[1] - metres <= y <= box[3] + metres  # noqa: E731
    size = lambda box: (box[2] - box[0]) * (box[3] - box[1])  # noqa: E731
    for t in case.targets:
        place, part = onboard.choose.box(t.place), onboard.part_box(t.place, t.part)
        lines.append({"place": t.place, "part": t.part, "strength": t.strength, "in_place": inside(place),
                      "in_part": inside(part) if part else None, "near": inside(part or place, 25), "area": size(place), "named": size(part or place)})
    return {"id": report["id"], "lines": lines, "refused": refused}


def run(repeats: int) -> None:
    import anthropic

    from lookout import models
    from lookout.simulator import scenarios

    offered, client = models.read(), anthropic.Anthropic(timeout=120.0, max_retries=2)
    chosen = {"commander": offered["commander"]["rules"], "high": offered["high"]["colour"], "low": offered["low"]["rfdetr"], "judge": offered["judge"]["none"]}
    base = scenarios.load("canoas-few-clues")
    reports = json.loads((HERE / "reports.json").read_text())
    spots = {s["id"]: s for s in json.loads((HERE / "spots.json").read_text())}
    settings = {r["id"]: setting(base, r, chosen) for r in reports}
    one = lambda r: marked(settings[r["id"]][0], r, ask(client, settings[r["id"]][1]), spots[r["id"]])  # noqa: E731
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, reports * repeats))
    (HERE / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def score() -> None:
    rows = [json.loads(line) for line in (HERE / "answers.jsonl").read_text().splitlines()]
    share = lambda values: sum(values) / len(values)  # noqa: E731
    parts = [line["in_part"] for r in rows for line in r["lines"] if line["part"] and line["in_place"]]
    text = (f"{len(rows)} answers to {len({r['id'] for r in rows})} calls\n"
            f"  the person is in a place the agent named:       {share([any(line['in_place'] for line in r['lines']) for r in rows]):.0%}\n"
            f"  the person is within 25 m of the ground named:  {share([any(line['near'] for line in r['lines']) for r in rows]):.0%}\n"
            f"  a part of the place was named:                  {share([any(line['part'] for line in r['lines']) for r in rows]):.0%}\n"
            f"  when the place was right, so was the part:      {share(parts):.0%} of {len(parts)}\n")
    (HERE / "check.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "ask" else score()
