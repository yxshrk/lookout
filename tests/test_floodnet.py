"""Shrinking and splitting the flood photos, on a tiny made-up zip file in FloodNet's layout."""

import io
import zipfile

import numpy as np
from PIL import Image

from lookout.training.floodnet import (
    BUILDINGS,
    DRY,
    TREES,
    WATER,
    metres_apart,
    photos,
    position,
    prepare,
    shrink_labels,
    split,
)
from lookout.vision.scout import UNKNOWN


def _bytes(array, kind, **options):
    out = io.BytesIO()
    Image.fromarray(array).save(out, kind, **options)
    return out.getvalue()


def _taken_at(north, west):
    """Photo notes with a position, in whole minutes and seconds."""
    exif = Image.Exif()
    exif.get_ifd(0x8825).update({1: "N", 2: (29.0, 30.0, north), 3: "W", 4: (95.0, 40.0, west)})
    return exif.tobytes()


def _archive(path, numbers):
    labels = np.full((240, 320), 5, np.uint8)  # water
    labels[:, :160] = 2  # a building on the left
    with zipfile.ZipFile(path, "w") as z:
        for i, number in enumerate(numbers):
            folder = "FloodNet-Supervised_v1.0/" + ("train/train" if i % 2 else "val/val")
            z.writestr(
                f"{folder}-org-img/{number}.jpg",
                _bytes(np.full((240, 320, 3), 120, np.uint8), "JPEG", exif=_taken_at(0, 0)),
            )
            z.writestr(f"{folder}-label-img/{number}_lab.png", _bytes(labels, "PNG"))
            z.writestr(f"ColorMasks-FloodNetv1.0/ColorMasks-ValSet/{number}_lab.png", b"not used")
        z.writestr("FloodNet-Supervised_v1.0/val/val-org-img/99999.jpg", b"a photo without labels")
    return path


def test_labels_become_what_covers_the_ground():
    flooded_building, flooded_road, road, tree, car = 1, 3, 4, 6, 7
    for label, cover in (
        (flooded_building, BUILDINGS),
        (flooded_road, WATER),
        (road, DRY),
        (tree, TREES),
        (car, UNKNOWN),
    ):
        assert (shrink_labels(np.full((80, 80), label, np.uint8), (10, 10)) == cover).all()


def test_each_small_pixel_takes_the_commonest_cover():
    labels = np.full((80, 80), 6, np.uint8)
    labels[:, :30] = 9
    small = shrink_labels(labels, (4, 4))
    assert (small[:, 0] == DRY).all() and (small[:, 1:] == TREES).all()


def test_photos_are_shrunk_and_those_of_one_place_stay_together(tmp_path):
    numbers = [10, 11, 500]
    archive = _archive(tmp_path / "flood.zip", numbers)
    assert sorted(photos(archive)) == numbers
    assert prepare(archive, tmp_path / "small", workers=1) == {"train": 3, "valid": 0, "test": 0}
    photo, cover = Image.open(tmp_path / "small/train/10.jpg"), np.asarray(Image.open(tmp_path / "small/train/10.png"))
    assert photo.size == (53, 40) and cover.shape == (40, 53)
    assert (cover[:, :26] == BUILDINGS).all() and (cover[:, 27:] == WATER).all()


def test_distances_come_from_the_positions_in_the_photos():
    here, north, west = (
        position(_bytes(np.zeros((8, 8, 3), np.uint8), "JPEG", exif=_taken_at(*at)))
        for at in ((0, 0), (10, 0), (0, 10))
    )
    assert here[0] > 0 > here[1]
    assert 305 < metres_apart(here, north) < 312  # ten seconds of latitude
    assert 265 < metres_apart(here, west) < 272  # and of longitude, which is shorter this far north
    assert position(_bytes(np.zeros((8, 8, 3), np.uint8), "JPEG")) is None


def test_a_place_flown_twice_is_never_on_both_sides():
    step = 150 / 111_200  # each photo is near the next one, so all of them are one place
    chain = {n: (29 + step * n, -95.0) for n in range(9)}
    again = {n + 5000: (29.0001 + step * n, -95.0003) for n in range(9)}
    others = {100 * k + n: (29.0, -95 + k / 10 + step * n / 3) for k in range(1, 8) for n in range(9 - k)}
    parts = split({**chain, **again, **others, 9999: None})
    assert len({parts[n] for n in (*chain, *again)}) == 1 and parts[9999] == "train"
    assert all(len({parts[n] for n in others if n // 100 == k}) == 1 for k in range(1, 8))
    assert set(parts.values()) == {"train", "valid", "test"}
