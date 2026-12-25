"""The held-out benchmark, one flight at a time. The rules were set before any flight: docs/design-log.md, section 19.

    PYTHONPATH=src python -m experiments.benchmark.run --missions 7

It adds a line to flights.jsonl for every flight and skips flights already there, so it can be stopped and run again. A
flight that crashed, or lost its connection to Claude or to the local model server, is flown again. A commander that
answers badly, too late or not at all counts as it is, whichever model it is. With all five commanders a mission costs
about $0.50 and takes about 15 minutes, most of it Qwen. A line keeps the fingerprint of the code it was flown on, and
score.py says so if there is more than one."""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLIGHTS = Path(__file__).with_name("flights.jsonl")
FOLDER = "missions/heldout"
ARMS = {
    "sonnet": ("claude-sonnet", "claude-sonnet"),
    "qwen": ("qwen-4b", "claude-sonnet"),
    "rules": ("rules", "claude-sonnet"),
    "alone": ("none", "claude-sonnet"),
    "perfect": ("perfect", "claude-sonnet"),
    "qwen-nojudge": ("qwen-4b", "none"),
    "alone-nojudge": ("none", "none"),
}  # arm -> commander and judge, entries of models.toml
BROKEN = (
    "No connection to Claude",
    "APIConnectionError",
    "ConnectError",
    "ConnectionError",
    "URLError",
    "ConnectionRefused",
)
# the line, not the model. An answer that came too late is not here: it counts against Claude and the local model alike


def done() -> set[tuple[str, str]]:
    lines = FLIGHTS.read_text().splitlines() if FLIGHTS.exists() else []
    return {(r["arm"], r["mission"]) for r in map(json.loads, lines)}


def online() -> bool:
    try:
        urllib.request.urlopen("https://api.anthropic.com/v1/models", timeout=8)
    except urllib.error.HTTPError:
        return True  # it answered, if only to ask who is calling
    except (urllib.error.URLError, OSError):
        return False
    return True


def broken(events: Path) -> str | None:
    """What in this flight's events says that it crashed or that the line to a model broke, if anything."""
    happened = json.loads(events.read_text())
    if not any(e["kind"] == "landed" for e in happened):
        return next(
            (f"crashed: {e['why'][:120]}" for e in happened if e["kind"] == "crashed"), "the drone never landed"
        )
    for e in happened:
        if e["kind"] == "crashed":
            return f"crashed: {e['why'][:120]}"
        text = f"{e.get('why', '')}{e.get('failed', '')}"
        if e["kind"] in ("no_answer", "agent_lost", "judged") and any(word in text for word in BROKEN):
            return f"{e['kind']}: {text[:120]}"
    return None


def fly(arm: str, mission: str) -> bool:
    commander, judge = ARMS[arm]
    out = ROOT / "runs/flights/benchmark" / arm / f"{mission}-{time.strftime('%m%d-%H%M%S')}"
    run = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "-m",
            "experiments.benchmark.fly",
            commander,
            mission,
            "--folder",
            FOLDER,
            "--judge",
            judge,
            "--out",
            str(out),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("{")]
    problem = broken(out / "events.json") if lines else (run.stderr.strip().splitlines() or ["no output"])[-1]
    if problem:
        print(f"{arm} {mission}: not counted, will fly again ({problem})", flush=True)
        return False
    with FLIGHTS.open("a") as f:
        f.write(json.dumps({"arm": arm, **json.loads(lines[0]), "folder": str(out.relative_to(ROOT))}) + "\n")
    print(f"{arm} {mission}: done", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--missions", type=int, default=7, help="how many of the 50, from the first")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["sonnet", "qwen", "rules", "alone", "perfect"])
    args = parser.parse_args()
    missions = sorted(p.stem for p in (ROOT / FOLDER).glob("*.json"))[: args.missions]
    for mission in missions:  # every arm in turn, so a slow hour falls on all of them alike
        for arm in args.arms:
            for _ in range(4):
                if (arm, mission) in done():
                    break
                while "claude" in "".join(ARMS[arm]) and not online():
                    print("no internet: waiting", flush=True)
                    time.sleep(60)
                fly(arm, mission)


if __name__ == "__main__":
    main()
