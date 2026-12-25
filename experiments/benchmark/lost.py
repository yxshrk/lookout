"""Why was a missing person who was in a low photo not found? Added after the flights, to see what a further look could
win.

    python -m experiments.benchmark.lost score     prints the table from lost.json
    PYTHONPATH=src python -m experiments.benchmark.lost record     makes lost.json again, in seconds

`record` needs the flights' own photos (under runs/, not in this repository; each line of flights.jsonl says where) and
the trained detector. It runs the detector again on every low photo that shows somebody who was not found, and keeps its
best score within 2 m of them. The photos were saved as JPEG, so a score can differ a little from the one in flight."""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
# a spot under the floor is dropped, one from the cut-off up is a sighting, one between goes to the judge
FLOOR, CUT = 0.20, 0.62
WEIGHTS = "runs/detector-mixed/checkpoint_best_total.pth"


def record() -> None:
    import numpy as np
    from PIL import Image

    from lookout.vision.trained_detector import TrainedDetector

    detector, out = TrainedDetector(WEIGHTS, 0.05), []
    for flight in map(json.loads, (HERE / "flights.jsonl").read_text().splitlines()):
        folder = Path(flight["folder"])
        events = json.loads((folder / "events.json").read_text())
        people = next(e for e in reversed(events) if e["kind"] == "debrief")["people"]
        for who, p in enumerate(people):
            if not p["photographed"] or p["found"]:
                continue
            scores = []
            for e in events:
                if (
                    e["kind"] != "photo"
                    or e["altitude"] > 70
                    or abs(e["x"] - p["x"]) > e["w"] / 2
                    or abs(e["y"] - p["y"]) > e["h"] / 2
                ):
                    continue
                image = np.asarray(Image.open(folder / f"{e['id']:03d}.jpg").convert("RGB"))
                boxes, found = detector.boxes(image, 0.05)
                metre = image.shape[1] / e["w"]
                px, py = (p["x"] - e["x"] + e["w"] / 2) * metre, (p["y"] - e["y"] + e["h"] / 2) * metre
                near = [
                    float(s)
                    for (x0, y0, x1, y1), s in zip(boxes, found)
                    if math.dist(((x0 + x1) / 2, (y0 + y1) / 2), (px, py)) <= 2 * metre
                ]
                scores.append([round(e["altitude"]), round(max(near, default=0.0), 2)])
            out.append(
                {
                    "arm": flight["arm"],
                    "mission": flight["mission"],
                    "person": who,
                    "nearest_m": p["nearest_m"],
                    "photos": scores,
                }
            )
    (HERE / "lost.json").write_text("[\n" + ",\n".join(map(json.dumps, out)) + "\n]\n")


def why(person: dict) -> str:
    best = max(score for _, score in person["photos"])
    return "never a spot" if best < FLOOR else "judge said no" if best < CUT else "taken for the person beside them"


def score() -> None:
    lost = json.loads((HERE / "lost.json").read_text())
    kinds = ("never a spot", "judge said no", "taken for the person beside them")
    out = [
        f"{len(lost)} times somebody was in a low photo and not found, over all 36 flights. "
        "The detector's best score on them, in any low photo:",
        "",
    ]
    for p in lost:
        out.append(
            f"  {p['arm']:8}{p['mission']}  {max(s for _, s in p['photos']):.2f} in {len(p['photos'])} "
            f"photo{'s' * (len(p['photos']) != 1):1}  {why(p)}"
        )
    out += [""] + [f"{sum(why(p) == kind for p in lost):3}  {kind}" for kind in kinds]
    out += ["", f"Under {FLOOR:.2f} the detector's box is dropped, so there is no spot for anybody to look at again."]
    text = "\n".join(out) + "\n"
    (HERE / "lost.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    record() if sys.argv[1:] == ["record"] else score()
