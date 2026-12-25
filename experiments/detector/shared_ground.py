"""Which HERIDAL test photos show ground that is also in a training or validation photo, even shifted or turned?

Points are matched between every test photo and every other photo. From 12 that agree on one flat-ground mapping, two
photos may show the same ground, and compare.py leaves the test photo out; from 30 it is certain.

    PYTHONPATH=src python -m experiments.detector.shared_ground      about 20 minutes; writes shared-ground.json
    python -m experiments.detector.shared_ground score
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MAYBE, SURE = 12, 30  # points that agree
store = {}  # photo -> its points, in every worker


def points(photo: str):
    import cv2

    cv2.setNumThreads(1)
    path = next(Path("data/heridal/heridal_keras_retinanet_voc").rglob(f"JPEGImages/{photo}.jpg"))
    small = cv2.resize(cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4), (1000, 750))
    keys, descriptions = cv2.ORB_create(900, fastThreshold=10).detectAndCompute(small, None)
    return np.float32([k.pt for k in keys]), descriptions


def closest(job):
    """The photo of `others` with the most points that agree with this one: (how many, which)."""
    import cv2

    photo, others = job
    (here, mine), matcher, best = points(photo), cv2.BFMatcher(cv2.NORM_HAMMING), (0, None)
    for other in others:
        there, theirs = store[other]
        good = [a for a, b in matcher.knnMatch(mine, theirs, k=2) if a.distance < 0.75 * b.distance]
        if len(good) >= 12:
            _, agree = cv2.findHomography(
                here[[g.queryIdx for g in good]], there[[g.trainIdx for g in good]], cv2.RANSAC, 4.0
            )
            if agree is not None and agree.sum() > best[0]:
                best = int(agree.sum()), other
    return best


def measure() -> None:
    splits = json.loads(Path("data/heridal/splits.json").read_text())
    with ProcessPoolExecutor(5) as pool:
        others = splits["train"] + splits["val"]
        known = dict(zip(others, pool.map(points, others, chunksize=16)))
    with ProcessPoolExecutor(5, initializer=store.update, initargs=(known,)) as pool:
        found = {
            split: list(pool.map(closest, [(i, splits[split]) for i in splits["test"]])) for split in ("train", "val")
        }
    out = {i: {"train": found["train"][n], "val": found["val"][n]} for n, i in enumerate(splits["test"])}
    (HERE / "shared-ground.json").write_text(json.dumps(out))


def score() -> None:
    shared = json.loads((HERE / "shared-ground.json").read_text()).values()
    for word, least in (("may share", MAYBE), ("certainly share", SURE)):
        train = sum(s["train"][0] >= least for s in shared)
        either = sum(max(s["train"][0], s["val"][0]) >= least for s in shared)
        print(
            f"of {len(shared)} test photos, {train} {word} ground with a training photo and {either - train} "
            "more with a validation photo"
        )


if __name__ == "__main__":
    if sys.argv[1:] != ["score"]:
        measure()
    score()
