"""Add people in cities to the training data: VisDrone-DET, drone photos of streets in 14 Chinese cities.

HERIDAL is open countryside. A detector trained on it alone takes air
conditioners, street furniture and rubbish for people as soon as it flies over
a town. VisDrone brings thousands of people on streets, and crops of streets
with nobody in them.

Three things need care:

* Some areas are marked "ignored": there are people in them that nobody
  labelled. They are painted over, or the detector would be punished for being
  right.
* Photos from one place look alike, and some places were filmed twice under
  different numbers. Whole places are held out, look-alikes together.
* Crowds. Every photo gives one crop with people and one without, so that a few
  busy squares do not fill the training set.

Most of these photos look at an angle, not straight down as our drone does.
"""

from __future__ import annotations

import os
import shutil
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..vision.tiles import CROP
from .heridal import Box, boxes_in_crop, choose_crops, read_coco, thumbnail, write_coco

PEOPLE = (1, 2)  # "pedestrian" is someone standing or walking, "people" someone in any other position
IGNORED = 0
GREY = (114, 114, 114)
LOOK_ALIKE = 0.9  # photos this similar show the same place


def place(photo_id: str) -> str:
    """'0000002_00005_d_0000014' -> '0000002'."""
    return photo_id.split("_")[0]


def photo_path(root: Path, photo_id: str) -> Path:
    return root / "images" / f"{photo_id}.jpg"


def read_labels(root: Path, photo_id: str) -> tuple[list[Box], list[Box]]:
    """The people in a photo, and the areas nobody labelled."""
    people, ignored = [], []
    for line in (root / "annotations" / f"{photo_id}.txt").read_text().split():
        x, y, w, h, _, kind = (int(v) for v in line.split(",")[:6])
        if w > 0 and h > 0 and kind in (*PEOPLE, IGNORED):
            (ignored if kind == IGNORED else people).append((float(x), float(y), float(x + w), float(y + h)))
    return people, ignored


def load(root: Path, photo_id: str) -> tuple[Image.Image, list[Box]]:
    """A photo with the unlabelled areas painted over, and the people that are left in it."""
    people, ignored = read_labels(root, photo_id)
    with Image.open(photo_path(root, photo_id)) as im:
        photo = im.convert("RGB")
    draw = ImageDraw.Draw(photo)
    for area in ignored:
        draw.rectangle(area, fill=GREY)
    middles = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in people]
    return photo, [
        p for p, (x, y) in zip(people, middles) if not any(a <= x <= c and b <= y <= d for a, b, c, d in ignored)
    ]


def make_splits(root: Path, val_share: float = 0.05, test_share: float = 0.08, seed: int = 0) -> dict[str, list[str]]:
    """Photo ids for train, val and test, with no place in more than one of them."""
    photos = sorted(p.stem for p in (root / "images").glob("*.jpg"))
    with ThreadPoolExecutor(6) as pool:
        thumbs = np.stack(list(pool.map(lambda i: thumbnail(photo_path(root, i)), photos)))
    places = [place(i) for i in photos]
    group = {p: p for p in places}

    def top(p: str) -> str:
        while group[p] != p:
            p = group[p]
        return p

    for i, j in zip(*np.nonzero(np.triu(thumbs @ thumbs.T > LOOK_ALIKE, 1))):
        group[top(places[i])] = top(places[j])
    members: dict[str, list[str]] = {}
    for photo, p in zip(photos, places):
        members.setdefault(top(p), []).append(photo)

    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    wanted = {"test": test_share * len(photos), "val": val_share * len(photos)}
    order = sorted(members)
    np.random.default_rng(seed).shuffle(order)
    for name in order:  # a place goes to the first held-out set it still fits in, and otherwise to training
        split = next((s for s, size in wanted.items() if len(out[s]) + len(members[name]) <= size), "train")
        out[split] += members[name]
    return {split: sorted(ids) for split, ids in out.items()}


def _crop_photo(photo_id: str, root: Path, out: Path, size: int) -> list[tuple[str, list[Box]]]:
    rng = np.random.default_rng(zlib.crc32(photo_id.encode()))  # same crops on every run
    photo, people = load(root, photo_id)
    written = []
    for n, (x, y) in enumerate(choose_crops(*photo.size, people, size, rng, empties=1, most=1)):
        name = f"visdrone_{photo_id}_{n}.jpg"
        photo.crop((x, y, x + size, y + size)).save(out / name, quality=92)
        written.append((name, boxes_in_crop(people, x, y, size)))
    return written


def export_mixed(
    root: Path, splits: dict[str, list[str]], heridal_crops: Path, out: Path, size: int = CROP, workers: int = 4
) -> dict[str, dict[str, int]]:
    """HERIDAL's crops and new VisDrone crops in one COCO folder. HERIDAL's files are linked, not copied."""
    stats = {}
    for split, folder in (("train", "train"), ("val", "valid")):
        target = out / folder
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        country = read_coco(heridal_crops / folder)
        for name, _ in country:
            os.link(heridal_crops / folder / name, target / name)
        job = partial(_crop_photo, root=root, out=target, size=size)
        with ProcessPoolExecutor(min(workers, os.cpu_count() or 1)) as pool:
            city = [c for photo in pool.map(job, splits[split], chunksize=16) for c in photo]
        write_coco(
            target, country + city, size, "HERIDAL crops (CC BY 3.0, doi:10.5281/zenodo.5662351) and VisDrone-DET crops"
        )
        for name, crops in (("countryside", country), ("city", city)):
            stats[f"{split}, {name}"] = {
                "crops": len(crops),
                "people": sum(len(b) for _, b in crops),
                "empty_crops": sum(not b for _, b in crops),
            }
    return stats
