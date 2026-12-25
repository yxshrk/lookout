"""The second look without flying: which half-sure spots does Claude Sonnet 5.5 call a person?

Photos of the Canoas map from 33, 45 and 60 m. In each, every spot the detector scores from 0.20 to 0.62, and that is
not within 3 m of a surer one, is cut out and judged exactly as in flight (src/lookout/vision/judge.py).

    PYTHONPATH=src python -m experiments.judge.spots ask map      22 squares a person has marked, and the drawn groups,
    about $0.70 PYTHONPATH=src python -m experiments.judge.spots ask drawn    the drawn people of experiments/drawn,
    about $0.55 python -m experiments.judge.spots score

map.jsonl was recorded on 22 December 2026, before the drawn people were redrawn that day; drawn.jsonl after. The spots
in map.jsonl that are on nobody known were then checked by Claude Fable 5.2: see key.py.
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.common import CHART, DETECTOR, HEIGHTS, SEEDS, bare_map, groups, shoot

HERE = Path(__file__).parent
FLOOR, HIGH, SAME = 0.20, 0.62, 3.0
FLOORS = (0.20, 0.30, 0.40)


def label(at, figures, squares, residents) -> str:
    def near(points, metres: float) -> bool:
        return len(points) > 0 and np.hypot(*(np.asarray(points, float)[:, :2] - at).T).min() < metres

    if near(figures, 1.0):
        return "figure"
    for square in squares:
        x0, y0, x1, y1 = square["box"]
        if x0 <= at[0] < x1 and y0 <= at[1] < y1:
            return (
                "marked person"
                if near(square["people"], 1.5)
                else "marked unsure"
                if near(square["unsure"], 1.5)
                else "marked other"
            )
    return "AI resident" if near(residents, 2.0) else "other"


def photos(kind: str, squares: list[dict]):
    """(name, seed or None for the bare map, x, y, height)"""
    if kind == "map":
        for square in squares:
            x0, y0, x1, y1 = square["box"]
            for h in HEIGHTS:
                yield f"marked-{square['id']:03d}-{h}", None, (x0 + x1) / 2, (y0 + y1) / 2, h
    for seed in SEEDS:
        for g, (_, middle) in enumerate(groups(seed)):
            for h in HEIGHTS:
                yield f"{'figures' if kind == 'map' else 'new'}-{seed}-{g:02d}-{h}", seed, *middle, h


def ask(kind: str) -> None:
    from experiments.drawn.measure import people_for, scene_with
    from lookout.vision.judge import ClaudeJudge, JudgeFailed, Spot, sheet
    from lookout.vision.trained_detector import TrainedDetector

    out = HERE / f"{kind}.jsonl"
    done = {json.loads(line)["photo"] for line in out.read_text().splitlines()} if out.exists() else set()
    eyes, claude = TrainedDetector(DETECTOR, 0.10), ClaudeJudge()
    squares = json.loads((HERE / "marked-squares.json").read_text()) if kind == "map" else []
    residents = json.loads(CHART.read_text())["bystanders"] if kind == "map" else []
    settings, bare = bare_map()
    scenes = {None: (bare, [])}
    for name, seed, x, y, h in photos(kind, squares):
        if name in done:
            continue
        if seed not in scenes:
            people = people_for(seed)
            scenes[seed] = scene_with(people, seed), [(p["x"], p["y"]) for p in people]
        scene, figures = scenes[seed]
        frame = shoot(scene, settings, x, y, h)
        boxes, scores = eyes.boxes(frame.image)
        middles = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in boxes]
        world = [np.array(frame.to_world(*c)) for c in middles]
        sure = [w for w, q in zip(world, scores) if q >= HIGH]
        labels = {
            Spot(*c, float(q)): label(w, figures, squares, residents)
            for c, w, q in zip(middles, world, scores)
            if FLOOR <= q < HIGH and not any(np.hypot(*(w - v)) < SAME for v in sure)
        }
        row = {"photo": name, "h": h, "sure": len(sure), "band": len(labels), "spots": []}
        if labels:
            picture, chosen = sheet(frame.image, frame.gsd, list(labels))
            try:
                answers = claude.judge(picture, len(chosen))
            except JudgeFailed as error:
                print(name, "failed:", error)
                continue
            row["spots"] = [
                {
                    "n": n + 1,
                    "score": round(s.score, 3),
                    "label": labels[s],
                    "answer": answer,
                    "at": [round(float(v), 2) for v in frame.to_world(s.x, s.y)],
                }
                for n, (s, answer) in enumerate(zip(chosen, answers))
            ]
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")


def score() -> None:
    text = "Cut-outs Claude Sonnet called a person, of all it was shown, by what is really there\n"
    for kind, title in (("map", "The map, and the people as first drawn"), ("drawn", "The people as drawn now")):
        rows = [json.loads(line) for line in (HERE / f"{kind}.jsonl").read_text().splitlines()]
        spots = [s for r in rows for s in r["spots"]]
        text += f"\n{title}: {len(rows)} photos, {sum(bool(r['spots']) for r in rows)} with a half-sure spot\n"
        for floor in FLOORS:
            text += f"  from {floor:.2f}"
            for what in ("figure", "marked person", "AI resident", "marked other", "other"):
                mine = [s["answer"] == "person" for s in spots if s["label"] == what and s["score"] >= floor]
                if mine:
                    text += f"   {what} {sum(mine)} of {len(mine)} ({np.mean(mine):.0%})"
            text += "\n"
    (HERE / "spots.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    ask(sys.argv[2]) if sys.argv[1] == "ask" else score()
