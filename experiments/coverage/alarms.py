"""False alarms per square kilometre in the recorded flights, for score.py (docs/design-log.md, section 23).

    PYTHONPATH=src python -m experiments.coverage.alarms      # writes alarms.json; needs the recorded flights in runs/

Ground counts by the sharpest search photo that shows it, as in the dry flights, and a false alarm counts by the ground
it lies on. Closer looks at a spot are left out of both: a dry flight has none."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SHARP_M = 40  # search photos from below this height are the ones from 33 m
CELL_M = 2.0


def sharpest(photos: list[dict], x: float, y: float) -> str | None:
    kinds = {kind(p) for p in photos if abs(x - p["x"]) <= p["w"] / 2 and abs(y - p["y"]) <= p["h"] / 2}
    return "sharp" if "sharp" in kinds else "blurred" if kinds else None


def kind(photo: dict) -> str:
    return "sharp" if photo["altitude"] < SHARP_M else "blurred"


def ground(photos: list[dict]) -> dict[str, float]:
    """Square kilometres at each sharpness, every spot once."""
    if not photos:
        return {"sharp": 0.0, "blurred": 0.0}
    x0, y0 = (min(p[a] - p[s] / 2 for p in photos) for a, s in (("x", "w"), ("y", "h")))
    x1, y1 = (max(p[a] + p[s] / 2 for p in photos) for a, s in (("x", "w"), ("y", "h")))
    best = np.zeros((round((y1 - y0) / CELL_M) + 1, round((x1 - x0) / CELL_M) + 1), int)
    for p in photos:
        rows, columns = (
            slice(round((p[a] - p[s] / 2 - start) / CELL_M), round((p[a] + p[s] / 2 - start) / CELL_M))
            for a, s, start in (("y", "h", y0), ("x", "w", x0))
        )
        best[rows, columns] = np.maximum(best[rows, columns], 2 if kind(p) == "sharp" else 1)
    return {"sharp": float((best == 2).sum()) * CELL_M**2 / 1e6, "blurred": float((best == 1).sum()) * CELL_M**2 / 1e6}


def count(events: list[dict]) -> tuple[dict[str, int], dict[str, float]]:
    """The false alarms and the ground of one flight, at each sharpness."""
    photos = [e for e in events if e["kind"] == "photo" and e["why"] not in ("wide", "check")]
    wrong = next(e for e in reversed(events) if e["kind"] == "debrief")["wrong"]
    at = {e["id"]: (e["x"], e["y"]) for e in reversed(events) if e["kind"] == "lead"}  # where each spot was first put
    lies = [sharpest(photos, *at[i]) for i in wrong]
    return {k: lies.count(k) for k in ("sharp", "blurred")}, ground(photos)


def main() -> None:
    rows = [json.loads(line) for line in (HERE.parent / "benchmark" / "flights.jsonl").read_text().splitlines()]
    counts = [count(json.loads((Path(r["folder"]) / "events.json").read_text())) for r in rows]
    spots, area = ({k: sum(c[i][k] for c in counts) for k in ("sharp", "blurred")} for i in (0, 1))
    rates = {k: round(spots[k] / area[k], 1) for k in spots}
    came = (
        f"the {len(rows)} recorded flights of experiments/benchmark: {spots['sharp']} false alarms on "
        f"{area['sharp']:.3f} square km shown "
        f"from 33 m, and {spots['blurred']} on {area['blurred']:.3f} shown only from 45 or 60 m"
    )
    (HERE / "alarms.json").write_text(json.dumps({**rates, "from": came}) + "\n")
    print(rates, came)


if __name__ == "__main__":
    main()
