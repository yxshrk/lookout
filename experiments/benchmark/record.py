"""One line of flights.jsonl from the events of one flight: everything score.py needs, without the 300 KB of events."""

import json
from pathlib import Path

LINES = ("retract", "people", "targets", "ground", "cleared")  # the parts of the agent's answer


def row(events: list[dict], mission: str, folder: str = "missions", commander_model: str = "") -> dict:
    debrief = next(e for e in reversed(events) if e["kind"] == "debrief")
    steps = [e for e in events if e["kind"] == "decision"]
    judged = [e for e in events if e["kind"] == "judged"]
    truth = json.loads((Path(folder) / f"{mission}.json").read_text())["people"]
    people = [{"found": p["found"], "photographed": p["photographed"], "mentioned": p["mentioned"], "nearest_m": p["nearest_m"],
               # held-out missions name the kind of clue in brackets at the end of `about`
               "clue": t["about"].rsplit("(", 1)[1][:-1] if folder.endswith("heldout") else None}
              for p, t in zip(debrief["people"], truth, strict=True)]
    return {
        "mission": mission, "code": next(e for e in events if e["kind"] == "start")["code"]["code"],
        "people": people, "false_alarms": debrief["false_alarms"], "residents": debrief["bystanders"],
        "photos": debrief["photos"], "km": round(debrief["distance"] / 1000, 2), "reports": debrief["reports"],
        "safe_calls": debrief["safe_calls"],  # [who, by which report, whether the ground team's records agree]
        "steps": len(steps), "step_seconds": [s["seconds"] for s in steps if s.get("seconds") is not None and not s.get("on_ground")],
        "lines": sum(len(s.get(k) or []) for s in steps for k in LINES), "refused": [r for s in steps for r in s.get("refused") or []],
        "failed_steps": sum(e["kind"] in ("no_answer", "agent_lost") for e in events),
        "judge_calls": sum(e["kind"] == "judge_asked" for e in events), "judge_failed": sum("failed" in e for e in judged),
        "fallbacks": sum(m != commander_model for m in debrief["answered_by"]["commander"])
        + sum(m != "claude-sonnet-5-5" for m in debrief["answered_by"]["judge"]),
    }
