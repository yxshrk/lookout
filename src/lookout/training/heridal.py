"""Turn HERIDAL (people in aerial photos of wilderness) into training data.

Two things make the dataset awkward to train on as shipped:

* Its test split leaks. 75 of the 101 test photos are also in the training or
  validation lists, some of them with different labels. Consecutive photos also
  overlap, so a random validation split leaks too. `make_splits` keeps the test
  photos, drops their copies from the training side, and holds out whole
  locations for validation.
* People are tiny: about 72 px in a 4000 px photo, so shrinking a photo to a
  detector's input size erases them. `export_coco` cuts model-sized crops
  instead. It cuts them at several scales, because a person gets smaller in the
  frame as the drone climbs and the detector has to work at every altitude.
"""

from __future__ import annotations

import json
import os
import shutil
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from defusedxml import ElementTree as ET
from PIL import Image

from ..vision.tiles import CROP

VAL_LOCATIONS = ("RAK", "BRS", "SB")
SCALES = (1, 2, 4, 8)  # shrink factors: a median person is 72, 36, 18 and 9 px
MIN_VISIBLE = 0.4  # a person cut by the crop edge is labelled if this much shows

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


def location(photo_id: str) -> str:
    """'train_BRK_2018' -> 'BRK'."""
    return photo_id.split("_")[1]


def photo_path(root: Path, photo_id: str) -> Path:
    return root / "JPEGImages" / f"{photo_id}.jpg"


def read_boxes(root: Path, photo_id: str) -> list[Box]:
    tree = ET.parse(root / "Annotations" / f"{photo_id}.xml").getroot()
    return [
        tuple(float(o.find("bndbox").findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        for o in tree.iter("object")
    ]


# --- splits ---------------------------------------------------------------


def thumbnail(path: Path) -> np.ndarray:
    """A small normalised grey thumbnail; the dot product of two is their correlation."""
    with Image.open(path) as im:
        im.draft("L", (500, 375))
        x = np.asarray(im.convert("L").resize((64, 48)), np.float32).ravel()
    x = x - x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


def make_splits(
    root: Path, val_locations: tuple[str, ...] = VAL_LOCATIONS, copy_threshold: float = 0.95
) -> dict[str, list[str]]:
    """Leak-free train/val/test photo ids, plus the copies that were dropped."""
    listed = {s: (root / "ImageSets/Main" / f"{s}.txt").read_text().split() for s in ("train", "val", "test")}
    test, rest = sorted(listed["test"]), sorted(listed["train"] + listed["val"])
    with ThreadPoolExecutor(6) as pool:
        thumbs = np.stack(list(pool.map(lambda i: thumbnail(photo_path(root, i)), test + rest)))
    similarity = thumbs[len(test) :] @ thumbs[: len(test)].T
    is_copy = similarity.max(axis=1) > copy_threshold
    kept = [i for i, c in zip(rest, is_copy) if not c]
    return {
        "train": [i for i in kept if location(i) not in val_locations],
        "val": [i for i in kept if location(i) in val_locations],
        "test": test,
        "dropped_copies": [i for i, c in zip(rest, is_copy) if c],
    }


# --- crops ----------------------------------------------------------------


def boxes_in_crop(boxes: list[Box], x: int, y: int, size: int) -> list[Box]:
    """Boxes clipped to the crop and moved into its coordinates. Those with less
    than MIN_VISIBLE of their area inside are left out."""
    out = []
    for x0, y0, x1, y1 in boxes:
        cx0, cy0, cx1, cy1 = max(x0, x), max(y0, y), min(x1, x + size), min(y1, y + size)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        if (cx1 - cx0) * (cy1 - cy0) >= MIN_VISIBLE * (x1 - x0) * (y1 - y0):
            out.append((cx0 - x, cy0 - y, cx1 - x, cy1 - y))
    return out


def choose_crops(
    width: int,
    height: int,
    boxes: list[Box],
    size: int,
    rng: np.random.Generator,
    empties: int = 1,
    most: int | None = None,
) -> list[tuple[int, int]]:
    """Top-left corners of crops that together show every person at a random
    position, plus up to `empties` crops with nobody in them. `most` limits the
    crops with people, for photos of crowds."""
    max_x, max_y = max(0, width - size), max(0, height - size)

    def corner(lo: float, hi: float, limit: int) -> int:
        lo, hi = int(np.clip(np.ceil(lo), 0, limit)), int(np.clip(np.floor(hi), 0, limit))
        return int(rng.integers(lo, max(lo, hi) + 1))

    crops, todo = [], list(boxes)
    while todo and (most is None or len(crops) < most):
        x0, y0, x1, y1 = todo[int(rng.integers(len(todo)))]
        x, y = corner(x1 - size, x0, max_x), corner(y1 - size, y0, max_y)
        crops.append((x, y))
        seen = [b for b in todo if b[0] >= x and b[1] >= y and b[2] <= x + size and b[3] <= y + size]
        todo = [b for b in todo if b not in seen and b != (x0, y0, x1, y1)]

    for _ in range(20 * empties):  # a crowded or tiny photo may have no empty crop
        if empties == 0:
            break
        x, y = int(rng.integers(max_x + 1)), int(rng.integers(max_y + 1))
        if not any(b[2] > x and b[0] < x + size and b[3] > y and b[1] < y + size for b in boxes):
            crops.append((x, y))
            empties -= 1
    return crops


def _crop_photo(
    photo_id: str, root: Path, out: Path, size: int, scales: tuple[int, ...]
) -> list[tuple[str, list[Box]]]:
    rng = np.random.default_rng(zlib.crc32(photo_id.encode()))  # same crops on every run
    boxes = read_boxes(root, photo_id)
    with Image.open(photo_path(root, photo_id)) as im:
        photo = im.convert("RGB")
    written = []
    for scale in scales:
        view = photo.reduce(scale) if scale > 1 else photo
        small = [tuple(v / scale for v in b) for b in boxes]
        for n, (x, y) in enumerate(choose_crops(*view.size, small, size, rng)):
            name = f"{photo_id}_s{scale}_{n}.jpg"
            view.crop((x, y, x + size, y + size)).save(out / name, quality=92)  # pads with black past the edge
            written.append((name, boxes_in_crop(small, x, y, size)))
    return written


def export_coco(
    root: Path,
    splits: dict[str, list[str]],
    out: Path,
    size: int = CROP,
    scales: tuple[int, ...] = SCALES,
    workers: int = 6,
) -> dict[str, dict[str, int]]:
    """Write crops in the COCO folder layout RF-DETR trains on:
    out/{train,valid}/*.jpg with an _annotations.coco.json in each. The test
    photos are never cropped; they are scored whole."""
    stats = {}
    for split, folder in (("train", "train"), ("val", "valid")):
        target = out / folder
        shutil.rmtree(target, ignore_errors=True)  # stale crops would be trained on with no label
        target.mkdir(parents=True)
        job = partial(_crop_photo, root=root, out=target, size=size, scales=scales)
        with ProcessPoolExecutor(min(workers, os.cpu_count() or 1)) as pool:
            crops = [c for photo in pool.map(job, splits[split], chunksize=8) for c in photo]
        write_coco(target, crops, size, "HERIDAL crops (CC BY 3.0, doi:10.5281/zenodo.5662351)")
        stats[split] = {
            "photos": len(splits[split]),
            "crops": len(crops),
            "people": sum(len(b) for _, b in crops),
            "empty_crops": sum(not b for _, b in crops),
        }
    return stats


def write_coco(folder: Path, crops: list[tuple[str, list[Box]]], size: int, description: str) -> None:
    images, annotations = [], []
    for image_id, (name, boxes) in enumerate(crops):
        images.append({"id": image_id, "file_name": name, "width": size, "height": size})
        for x0, y0, x1, y1 in boxes:
            w, h = x1 - x0, y1 - y0
            annotations.append(
                {
                    "id": len(annotations),
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [round(v, 2) for v in (x0, y0, w, h)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
    (folder / "_annotations.coco.json").write_text(
        json.dumps(
            {
                "info": {"description": description},
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 1, "name": "person", "supercategory": "none"}],
            }
        )
    )


def read_coco(folder: Path) -> list[tuple[str, list[Box]]]:
    """What `write_coco` wrote: each crop's file name and the people in it."""
    data = json.loads((folder / "_annotations.coco.json").read_text())
    boxes: dict[int, list[Box]] = {image["id"]: [] for image in data["images"]}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        boxes[a["image_id"]].append((x, y, x + w, y + h))
    return [(image["file_name"], boxes[image["id"]]) for image in data["images"]]


def load(root: Path, photo_id: str) -> tuple[Image.Image, list[Box]]:
    with Image.open(photo_path(root, photo_id)) as im:
        return im.convert("RGB"), read_boxes(root, photo_id)
