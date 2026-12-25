"""Scores all fifty held-out missions from fifty.jsonl: Claude, the answer key and the keyword rules, by the rules set
before the last 43 were flown (docs/design-log.md, section 31).

    python -m experiments.benchmark.score_fifty        prints the tables and writes them to score_fifty.txt
"""

import json
import sys

from experiments.benchmark.score import HERE, report

COMMANDERS = ("sonnet", "perfect", "rules")
PAIRS = [("sonnet", "rules"), ("perfect", "sonnet")]
FIRST_NEW = "heldout-7008"  # the results of the seven before it were known when the rules for the rest were set


def score() -> None:
    flights = [json.loads(line) for line in (HERE / "fifty.jsonl").read_text().splitlines()]
    new = [f for f in flights if f["mission"] >= FIRST_NEW]
    text = (
        "ALL FIFTY MISSIONS\n"
        + report(flights, COMMANDERS, PAIRS)
        + "\nTHE 43 FLOWN AFTER THE RULES OF SECTION 31 WERE SET\n"
        + report(new, COMMANDERS, PAIRS)
    )
    (HERE / "score_fifty.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    score()
