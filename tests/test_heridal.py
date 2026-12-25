"""Splitting and cropping, on a tiny made-up dataset in HERIDAL's layout."""

import json

import numpy as np
import pytest
from PIL import Image

from lookout.training.heridal import boxes_in_crop, choose_crops, export_coco, location, make_splits, read_boxes

RED = (255, 0, 0)


def _photo(seed):
    """Smooth random terrain, so different seeds look different even as thumbnails."""
    coarse = np.random.default_rng(seed).integers(0, 200, (6, 8, 3), np.uint8)
    return Image.fromarray(coarse).resize((1600, 1200), Image.Resampling.BICUBIC)


@pytest.fixture
def heridal(tmp_path):
    root = tmp_path / "voc"
    for d in ("JPEGImages", "Annotations", "ImageSets/Main"):
        (root / d).mkdir(parents=True)

    def add(photo_id, seed, boxes):
        im = _photo(seed)
        for b in boxes:
            im.paste(RED, b)
        im.save(root / "JPEGImages" / f"{photo_id}.jpg", quality=95)
        objects = "".join(
            f"<object><name>person</name><bndbox><xmin>{a}</xmin><xmax>{c}</xmax><ymin>{b}</ymin>"
            f"<ymax>{d}</ymax></bndbox></object>"
            for a, b, c, d in boxes
        )
        (root / "Annotations" / f"{photo_id}.xml").write_text(f"<annotation>{objects}</annotation>")

    add("test_AAA_0001", 1, [(100, 100, 164, 164)])
    add("train_AAA_0001", 1, [])  # the same photo, labelled empty
    add("train_AAA_0002", 2, [(800, 600, 864, 664), (40, 40, 104, 104)])
    add("train_BBB_0001", 3, [(1500, 1100, 1564, 1164)])
    add("train_BBB_0002", 4, [])
    (root / "ImageSets/Main/train.txt").write_text("train_AAA_0001\ntrain_AAA_0002\ntrain_BBB_0001\n")
    (root / "ImageSets/Main/val.txt").write_text("train_BBB_0002\n")
    (root / "ImageSets/Main/test.txt").write_text("test_AAA_0001\n")
    return root


def test_split_drops_copies_of_test_photos_and_holds_out_locations(heridal):
    s = make_splits(heridal, val_locations=("BBB",))
    assert s == {
        "train": ["train_AAA_0002"],
        "val": ["train_BBB_0001", "train_BBB_0002"],
        "test": ["test_AAA_0001"],
        "dropped_copies": ["train_AAA_0001"],
    }
    assert not {location(i) for i in s["train"]} & {location(i) for i in s["val"]}


def test_box_clipping():
    assert boxes_in_crop([(10, 20, 30, 40)], 5, 5, 100) == [(5, 15, 25, 35)]
    assert boxes_in_crop([(-10, 0, 10, 20)], 0, 0, 100) == [(0, 0, 10, 20)]  # half visible: kept, clipped
    assert boxes_in_crop([(-16, 0, 4, 20)], 0, 0, 100) == []  # a fifth visible: dropped
    assert boxes_in_crop([(200, 200, 220, 220)], 0, 0, 100) == []


def test_every_person_is_shown_whole_and_empty_crops_are_empty():
    rng = np.random.default_rng(0)
    for _ in range(50):
        corners = rng.uniform(0, [3900, 2900], (12, 2))
        boxes = [(x, y, x + 80, y + 60) for x, y in corners]
        crops = choose_crops(4000, 3000, boxes, 512, rng, empties=2)
        assert all(0 <= x <= 4000 - 512 and 0 <= y <= 3000 - 512 for x, y in crops)
        whole = {b for b in boxes for x, y in crops if b[0] >= x and b[1] >= y and b[2] <= x + 512 and b[3] <= y + 512}
        assert whole == set(boxes)
        assert all(
            not any(b[2] > x and b[0] < x + 512 and b[3] > y and b[1] < y + 512 for b in boxes) for x, y in crops[-2:]
        )


def test_exported_boxes_sit_on_the_people(heridal, tmp_path):
    splits = make_splits(heridal, val_locations=("BBB",))
    stats = export_coco(heridal, splits, tmp_path / "coco", size=256, scales=(1, 2, 4, 8), workers=2)
    assert stats["train"]["photos"] == 1 and stats["val"]["photos"] == 2
    checked = 0
    for folder in ("train", "valid"):
        data = json.loads((tmp_path / "coco" / folder / "_annotations.coco.json").read_text())
        files = {i["id"]: i["file_name"] for i in data["images"]}
        assert len(files) == len(list((tmp_path / "coco" / folder).glob("*.jpg")))
        for a in data["annotations"]:
            im = np.asarray(Image.open(tmp_path / "coco" / folder / files[a["image_id"]]), int)
            assert im.shape == (256, 256, 3)
            x, y, w, h = a["bbox"]
            inside = im[int(y + h / 4) : int(y + 3 * h / 4) + 1, int(x + w / 4) : int(x + 3 * w / 4) + 1]
            assert inside[..., 0].mean() > 190 and inside[..., 1].mean() < 60
            checked += 1
    assert checked >= 12  # 3 people at 4 scales


def test_export_is_repeatable_and_clears_old_crops(heridal, tmp_path):
    splits = make_splits(heridal, val_locations=("BBB",))
    out = tmp_path / "coco"
    export_coco(heridal, splits, out, size=256, workers=2)
    first = (out / "train/_annotations.coco.json").read_text()
    (out / "train/stale.jpg").write_bytes(b"old")
    export_coco(heridal, splits, out, size=256, workers=2)
    assert (out / "train/_annotations.coco.json").read_text() == first
    assert not (out / "train/stale.jpg").exists()


def test_empty_label_file(heridal):
    assert read_boxes(heridal, "train_BBB_0002") == []
