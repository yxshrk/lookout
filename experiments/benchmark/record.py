"""One line of flights.jsonl from the events of one flight: everything score.py needs, without the 300 KB of events."""

import json
from pathlib import Path

LINES = ("retract", "people", "targets", "ground", "cleared")  # the parts of the agent's answer


def against_key(steps: list[dict], mission: dict) -> dict:
    """The two kinds of line that take ground or a report out of the search, and whether the mission's key says the
    same: [place, by which report, right] for a place called empty, [report, right] for a report taken back. A place
    that code refused to call empty is left out: that line changed nothing."""
    keys = {str(i): r["key"] for i, r in enumerate(mission["reports"], 1)}
    empty = {(place, source) for source, key in keys.items() for place in key.get("cleared", ())}
    wrong = {str(number) for key in keys.values() for number in key.get("retract", ())}
    return {
        "cleared": [
            [c["place"], c["source"], (c["place"], c["source"]) in empty]
            for s in steps
            for c in s["cleared"]
            if not _refused(s, c["place"])
        ],
        "taken_back": [[number, str(number) in wrong] for s in steps for number in s["retract"]],
    }


def _refused(step: dict, place: str) -> bool:
    return any(line.startswith(f"{place!r} not cleared: ") for line in step.get("refused") or ())


def by_the_model(events: list[dict]) -> list[dict]:
    """The steps the model answered itself, without those the keyword rules took while it was away (agent/loop.py)."""
    steps, away = [], False
    for e in events:
        away = e["kind"] == "handed_over" or (away and e["kind"] != "handed_back")
        if e["kind"] == "decision" and not away:
            steps.append(e)
    return steps


def row(events: list[dict], mission: str, folder: str = "missions", commander_model: str = "") -> dict:
    debrief = next(e for e in reversed(events) if e["kind"] == "debrief")
    steps = [e for e in events if e["kind"] == "decision"]
    judged = [e for e in events if e["kind"] == "judged"]
    written = json.loads((Path(folder) / f"{mission}.json").read_text())
    truth = written["people"]
    people = [
        {
            "found": p["found"],
            "photographed": p["photographed"],
            "mentioned": p["mentioned"],
            "nearest_m": p["nearest_m"],
            # held-out missions name the kind of clue in brackets at the end of `about`
            "clue": t["about"].rsplit("(", 1)[1][:-1] if folder.endswith("heldout") else None,
        }
        for p, t in zip(debrief["people"], truth, strict=True)
    ]
    return {
        "mission": mission,
        "code": next(e for e in events if e["kind"] == "start")["code"]["code"],
        "people": people,
        "false_alarms": debrief["false_alarms"],
        "residents": debrief["bystanders"],
        "photos": debrief["photos"],
        "km": round(debrief["distance"] / 1000, 2),
        "reports": debrief["reports"],
        "safe_calls": debrief["safe_calls"],  # [who, by which report, whether the ground team's records agree]
        "steps": len(steps),
        "step_seconds": [
            s["seconds"] for s in by_the_model(events) if s.get("seconds") is not None and not s.get("on_ground")
        ],
        "lines": sum(len(s.get(k) or []) for s in steps for k in LINES),
        "refused": [r for s in steps for r in s.get("refused") or []],
        # only those missions have a key for every report
        **(against_key(steps, written) if folder.endswith("heldout") else {}),
        "handed_over": any(e["kind"] == "handed_over" for e in events),
        "failed_steps": sum(e["kind"] in ("no_answer", "agent_lost") for e in events),
        "judge_calls": sum(e["kind"] == "judge_asked" for e in events),
        "judge_failed": sum("failed" in e for e in judged),
        "fallbacks": sum(m != commander_model for m in debrief["answered_by"]["commander"])
        + sum(m != "claude-sonnet-5-5" for m in debrief["answered_by"]["judge"]),
    }
