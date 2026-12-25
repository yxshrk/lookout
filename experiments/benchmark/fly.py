"""Fly one mission with the same flight code the live page uses, without the page.

    PYTHONPATH=src python -m experiments.benchmark.fly rules canoas-rooftops
    PYTHONPATH=src python -m experiments.benchmark.fly claude-sonnet heldout-7001 --folder missions/heldout

The commander and the judge are entries of models.toml. It prints one JSON line (see record.py) and keeps every event in
runs/flights/. Claude as commander costs about $0.20 a flight and as judge about $0.05.
"""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

from experiments.benchmark.record import row
from lookout import models
from lookout.flight import Flight
from lookout.missions import scenarios

# $ a million: input, output, cache read, cache write
PRICE = {"claude-opus-5-5": (4, 20, 0.2, 5), "claude-sonnet-5-5": (2, 10, 0.1, 2.5)}


def dollars(model: str, usage: list) -> float:
    parts = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return (
        sum(
            (getattr(u, part, 0) or 0) * price
            for u in usage
            if u is not None
            for part, price in zip(parts, PRICE[model])
        )
        / 1e6
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commander")
    parser.add_argument("mission")
    parser.add_argument("--folder", default="missions")
    parser.add_argument("--judge", default="claude-sonnet")
    parser.add_argument("--high", default="ground")
    parser.add_argument("--low", default="rfdetr")
    parser.add_argument("--out", type=Path, help="where the events go")
    args = parser.parse_args()

    started = time.time()
    offered = models.read()
    chosen = {role: offered[role][getattr(args, role)] for role in models.ROLES}
    model = chosen["commander"].get("model", "")
    flight = Flight(scenarios.load(args.mission, Path(args.folder)), chosen, math.inf)
    asyncio.run(flight.run())
    flight.save(args.out or Path("runs/flights") / f"{args.commander}-judge-{args.judge}" / args.mission)
    line = row(flight.events, args.mission, args.folder, model)
    line["seconds"] = round(time.time() - started)
    judge = flight.onboard.second_looks.judge
    line["dollars"] = round(dollars(model, flight.commander.claude.usage), 3) if model in PRICE else 0.0
    line["judge_dollars"] = round(dollars(judge.claude.model, judge.claude.usage), 3) if judge else 0.0
    print(json.dumps(line))


if __name__ == "__main__":
    main()
