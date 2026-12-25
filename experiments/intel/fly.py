"""How good does the intel have to be? 16 missions, each flown five times (docs/design-log.md, section 27).

    PYTHONPATH=src python -m experiments.intel.missions
    PYTHONPATH=src python -m experiments.intel.fly

The reader is the perfect one, which passes on exactly what the brief says, so a bad result is never a reading mistake.
A line goes to flights.jsonl for every flight, and flights already there are skipped, so it can be stopped and run
again. It needs the trained weights, the Canoas map and a sign-in to Claude for the second look: about $0.05 and 80
seconds a flight.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.benchmark.run import ROOT, broken, online
from experiments.coverage.fly import ground_shown
from experiments.intel.missions import AREA_M, LEVELS, SEEDS, folder

FLIGHTS = Path(__file__).with_name("flights.jsonl")
LOW_M = 60  # photos from this height or lower are searched for people


def done() -> set[tuple[str, str]]:
    lines = FLIGHTS.read_text().splitlines() if FLIGHTS.exists() else []
    return {(r["level"], r["mission"]) for r in map(json.loads, lines)}


def line(level: str, flown: dict, events: list[dict]) -> dict:
    """What score.py needs: the benchmark's line for a flight, with what the drone was told about each person, when
    they first got into a low photo, and how much ground those photos showed."""
    people = json.loads((folder(level) / f"{flown['mission']}.json").read_text())["people"]
    photos = [e for e in events if e["kind"] == "photo" and e["altitude"] <= LOW_M]
    for person, truth in zip(flown["people"], people, strict=True):
        shown = [
            e["t"] for e in photos if abs(truth["x"] - e["x"]) <= e["w"] / 2 and abs(truth["y"] - e["y"]) <= e["h"] / 2
        ]
        person |= {"told": truth["told"], "first_photo_s": min(shown, default=None)}
    ground = ground_shown([(e["x"], e["y"], e["w"], e["h"], 1.0) for e in photos], *AREA_M)
    kept = ("mission", "code", "people", "residents", "false_alarms", "photos", "km", "judge_failed", "judge_dollars")
    return {
        "level": level,
        **{k: flown[k] for k in kept},
        "flight_s": next(e["t"] for e in events if e["kind"] == "landed"),
        "low_photos_km2": sum(ground.values()),
    }


def fly(level: str, mission: str) -> bool:
    out = ROOT / "runs/flights/intel" / level / f"{mission}-{time.strftime('%m%d-%H%M%S')}"
    command = ["-m", "experiments.benchmark.fly", "perfect", mission, "--folder", str(folder(level)), "--out", str(out)]
    run = subprocess.run(
        [sys.executable, "-W", "ignore", *command],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )
    lines = [text for text in run.stdout.splitlines() if text.startswith("{")]
    problem = broken(out / "events.json") if lines else (run.stderr.strip().splitlines() or ["no output"])[-1]
    if problem:
        print(f"{level} {mission}: not counted, will fly again ({problem})", flush=True)
        return False
    flown = line(level, json.loads(lines[0]), json.loads((out / "events.json").read_text()))
    with FLIGHTS.open("a") as f:
        f.write(json.dumps(flown) + "\n")
    print(f"{level} {mission}: done", flush=True)
    return True


def main() -> None:
    for mission in (f"intel-{seed}" for seed in SEEDS):
        for level in LEVELS:  # in turn, so a slow hour falls on all of them alike
            for _ in range(4):
                if (level, mission) in done():
                    break
                while not online():
                    print("no internet: waiting", flush=True)
                    time.sleep(60)
                fly(level, mission)


if __name__ == "__main__":
    main()
