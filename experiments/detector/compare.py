"""The person detector before and after fine-tuning, on the same test photos and at equal false alarms.

    PYTHONPATH=src python -m experiments.detector.compare run <published|final> <heridal|visdrone>    slow, needs a GPU
    PYTHONPATH=src python -m experiments.detector.compare score      prints the table and writes it to compare.txt

run needs the two datasets and both sets of weights (README, "The detector") and keeps its boxes in
runs/detector-compare/. Ranges are 95%, from drawing whole places again (whole camera sequences in the city), not single
photos."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

from experiments.detector.shared_ground import MAYBE
from lookout.training.evaluate import evaluate

HERE, OUT = Path(__file__).parent, Path("runs/detector-compare")
CUT = 0.62  # the cut-off the drone flies with


def run(which: str, name: str) -> None:
    from experiments.detector_versions import version
    from lookout.cli import HERIDAL, VISDRONE
    from lookout.training import heridal, visdrone

    data, root, splits = (
        (heridal, HERIDAL, "data/heridal/splits.json")
        if name == "heridal"
        else (visdrone, VISDRONE, "data/mixed/splits.json")
    )
    eyes, out = version(which, 0.05), {}
    for photo_id in json.loads(Path(splits).read_text())["test"]:
        photo, people = data.load(root, photo_id)
        boxes, scores = eyes.boxes(np.asarray(photo))
        out[photo_id] = (
            np.asarray(boxes, np.float32),
            np.asarray(scores, np.float32),
            np.array(people, np.float32).reshape(-1, 4),
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{which}-{name}.pkl").write_bytes(pickle.dumps(out))


def found_at(result, photos: int, alarms: float) -> float:
    """Share of the people found with the cut-off that lets this many false alarms a photo through."""
    wrong = np.sort(result.scores[~result.correct])[::-1]
    allowed = round(alarms * photos)
    cut = wrong[allowed] if allowed < len(wrong) else 0
    return (result.correct & (result.scores > cut)).sum() / max(result.people, 1)


def row(title: str, before: dict, after: dict, photos: list[str], place, rng) -> str:
    by = {}
    for photo in photos:
        by.setdefault(place(photo), []).append(photo)
    places = sorted(by)

    def numbers(chosen):
        a, b = evaluate([before[i] for i in chosen], 0.5), evaluate([after[i] for i in chosen], 0.5)
        at = b.at(CUT)
        alarms = at["false_alarms_per_photo"]
        return np.array(
            [a.ap(), b.ap(), found_at(a, len(chosen), alarms), at["recall"], at["precision"], alarms]
        ), b.people

    mean, people = numbers(photos)
    draws = np.array([numbers([i for p in rng.choice(places, len(places)) for i in by[p]])[0] for _ in range(300)])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    gain = np.percentile(draws[:, 3] - draws[:, 2], [2.5, 97.5])

    def share(j: int) -> str:
        return f"{mean[j]:.0%} ({low[j]:.0%} to {high[j]:.0%})"

    return (
        f"{title}: {len(photos)} photos, {len(places)} places, {people} people\n"
        f"    AP50 before {mean[0]:.2f} ({low[0]:.2f} to {high[0]:.2f}), after {mean[1]:.2f} ({low[1]:.2f} to "
        f"{high[1]:.2f})\n"
        f"    found at the same {mean[5]:.2f} false alarms a photo: before {share(2)}, after {share(3)}, gain "
        f"{gain[0]:+.0%} to {gain[1]:+.0%}\n"
        f"    of what it reports, right: {share(4)}\n"
    )


def load(which: str, name: str) -> dict:
    return pickle.loads((OUT / f"{which}-{name}.pkl").read_bytes())  # our own files, from run


def score() -> None:
    shared, rng = json.loads((HERE / "shared-ground.json").read_text()), np.random.default_rng(0)
    before, after = load("published", "heridal"), load("final", "heridal")

    def location(photo: str) -> str:
        return photo.split("_")[1]

    clean = [i for i in after if shared[i]["train"][0] < MAYBE and shared[i]["val"][0] < MAYBE]
    text = row(
        "Countryside, all test photos (LEAKS: many show ground that is also in a training photo)",
        before,
        after,
        list(after),
        location,
        rng,
    )
    text += row(
        "Countryside, photos that share no ground with training or validation", before, after, clean, location, rng
    )
    before, after = load("published", "visdrone"), load("final", "visdrone")
    text += row("City", before, after, list(after), lambda photo: photo.split("_")[0], rng)
    (HERE / "compare.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    run(*sys.argv[2:4]) if sys.argv[1] == "run" else score()
