"""Training data for the high-altitude model: FloodNet, drone photos taken after Hurricane Harvey flooded Texas in 2017.

Every pixel is labelled. Three things need care:

* The photos were taken from about 60 m, and the drone's wide photos from 120 m
  are far blurrier. Photos and labels are shrunk to what the drone would see.
* The labels follow damage, not cover. A flooded road is water here, and a
  flooded building is still a roof somebody can stand on.
* Neighbouring photos overlap, the published split puts them on both sides, and
  some places were flown twice under different numbers. Whole places are held
  out instead, going by the position stored in each photo.

The photos stay in the zip file they came in.
"""

from __future__ import annotations

import io
import math
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from ..vision.scout import CLASSES, UNKNOWN

PHOTO_GSD = 0.02  # metres per pixel in the original photos: most were taken from 60 m with a 79 degree lens
SMALL_GSD = 0.12  # and after shrinking: a little sharper than a wide photo from 120 m
WATER, BUILDINGS, TREES, DRY = range(len(CLASSES))
# background, flooded building, building, flooded road, road, water, tree, vehicle, pool, grass
MEANS = np.array([UNKNOWN, BUILDINGS, BUILDINGS, WATER, DRY, WATER, TREES, UNKNOWN, UNKNOWN, DRY], np.uint8)
SAME_PLACE_M = 200.0  # photos closer than this, directly or through others, show one place
PARTS = ("train", "train", "test", "valid", "test", "valid", "test", "valid")  # by size of the place; the rest train


def photos(archive: Path) -> dict[int, tuple[str, str]]:
    """Photo number -> where the photo and its labels are in the zip file."""
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if "FloodNet-Supervised" in n and "__MACOSX" not in n]
    labels = {Path(n).stem.removesuffix("_lab"): n for n in names if n.endswith("_lab.png")}
    return {
        int(Path(n).stem): (n, labels[Path(n).stem])
        for n in sorted(names)
        if n.lower().endswith(".jpg") and Path(n).stem in labels
    }


def position(jpeg: bytes) -> tuple[float, float] | None:
    """Degrees north and east, from the photo's own notes. Some have none."""
    gps = Image.open(io.BytesIO(jpeg)).getexif().get_ifd(0x8825)
    if not gps.get(2) or not gps.get(4):
        return None
    north, east = (float(d) + float(m) / 60 + float(s) / 3600 for d, m, s in (gps[2], gps[4]))
    return north * (-1 if gps.get(1) == "S" else 1), east * (-1 if gps.get(3) == "W" else 1)


def metres_apart(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Good for the few kilometres between two flood photos."""
    return math.hypot(a[0] - b[0], (a[1] - b[1]) * math.cos(math.radians(a[0]))) * 111_200


def split(positions: dict[int, tuple[float, float] | None]) -> dict[int, str]:
    """Photo number -> train, valid or test, keeping each place in one part. Photos without a position are for
    training."""
    left, places = {n: p for n, p in sorted(positions.items()) if p}, []
    while left:
        number, spot = left.popitem()
        place, edge = [number], [spot]
        while edge:
            spot = edge.pop()
            for n in [n for n, p in left.items() if metres_apart(p, spot) < SAME_PLACE_M]:
                place.append(n)
                edge.append(left.pop(n))
        places.append(place)
    parts = dict.fromkeys(positions, "train")
    for part, place in zip(PARTS, sorted(places, key=lambda p: (-len(p), min(p)))):
        parts |= dict.fromkeys(place, part)
    return parts


def shrink_labels(labels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The commonest cover in each pixel of a smaller picture of (width, height). Unknown where nothing we use is
    there."""
    cover = MEANS[np.minimum(labels, len(MEANS) - 1)]
    shares = np.stack(
        [
            np.asarray(Image.fromarray((cover == k).astype(np.uint8) * 255).resize(size, Image.Resampling.BOX))
            for k in range(len(CLASSES))
        ]
    )
    return np.where(shares.max(0) >= 100, shares.argmax(0), UNKNOWN).astype(np.uint8)


def _shrink(archive: Path, item: tuple[str, str, Path, int]) -> None:
    photo, labels, folder, number = item
    with zipfile.ZipFile(archive) as z:
        image = Image.open(io.BytesIO(z.read(photo))).convert("RGB")
        cover = np.asarray(Image.open(io.BytesIO(z.read(labels))))
    size = tuple(round(v * PHOTO_GSD / SMALL_GSD) for v in image.size)
    image.resize(size, Image.Resampling.BOX).save(folder / f"{number}.jpg", quality=95)
    Image.fromarray(shrink_labels(cover, size)).save(folder / f"{number}.png")


def prepare(archive: Path, out: Path, workers: int = 5) -> dict[str, int]:
    """Shrink every photo and sort it into train, valid or test. Returns how many went where."""
    found = photos(archive)
    with zipfile.ZipFile(archive) as z:
        parts = split({n: position(z.open(photo).read(150_000)) for n, (photo, _) in found.items()})
    for part in set(PARTS):
        (out / part).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(partial(_shrink, archive), [(*found[n], out / part, n) for n, part in parts.items()], chunksize=8)
        )
    return {part: list(parts.values()).count(part) for part in ("train", "valid", "test")}
