"""Splitting and cropping the city photos, on a tiny made-up dataset in VisDrone's layout."""

import json

import numpy as np
import pytest
from PIL import Image

from lookout.training import heridal, visdrone
from lookout.training.visdrone import GREY, export_mixed, load, make_splits, place, read_labels

RED, BLUE = (255, 0, 0), (0, 0, 255)


def _photo(seed, size=(1200, 900)):
    coarse = np.random.default_rng(seed).integers(0, 200, (6, 8, 3), np.uint8)
    return Image.fromarray(coarse).resize(size, Image.Resampling.BICUBIC)


@pytest.fixture
def city(tmp_path):
    root = tmp_path / "VisDrone"
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir()

    def add(photo_id, seed, rows):
        im = _photo(seed)
        for x, y, w, h, kind in rows:
            im.paste({1: RED, 2: RED, 4: BLUE}.get(kind, (90, 200, 90)), (x, y, x + w, y + h))
        im.save(root / "images" / f"{photo_id}.jpg", quality=95)
        # some of the real files end their lines with a comma
        (root / "annotations" / f"{photo_id}.txt").write_text(
            "".join(f"{x},{y},{w},{h},{int(kind > 0)},{kind},0,0,\n" for x, y, w, h, kind in rows)
        )

    add("0000001_00001_d_0000001", 1, [(100, 100, 40, 80, 1), (700, 500, 60, 60, 4)])
    add("0000001_00002_d_0000002", 1, [(600, 400, 40, 80, 2)])
    add("0000002_00001_d_0000003", 1, [])  # the same street filmed again under another number
    add("0000003_00001_d_0000004", 2, [(300, 300, 40, 80, 1), (800, 100, 300, 300, 0), (900, 200, 40, 80, 1)])
    for n in range(4, 24):
        add(f"{n:07d}_00001_d_{n:07d}", n, [(500, 400, 40, 80, 1)])
    return root


def test_only_people_are_read_and_unlabelled_areas_are_kept_apart(city):
    assert read_labels(city, "0000001_00001_d_0000001") == ([(100, 100, 140, 180)], [])
    people, ignored = read_labels(city, "0000003_00001_d_0000004")
    assert len(people) == 2 and ignored == [(800, 100, 1100, 400)]


def test_unlabelled_areas_are_painted_over_with_the_people_in_them(city):
    photo, people = load(city, "0000003_00001_d_0000004")
    assert people == [(300, 300, 340, 380)]
    assert photo.getpixel((920, 240)) == GREY and photo.getpixel((320, 340)) != GREY


def test_no_place_is_in_two_splits(city):
    s = make_splits(city, val_share=0.15, test_share=0.2)
    assert sum(map(len, s.values())) == 24 and all(s.values())
    split_of = {place(i): name for name, ids in s.items() for i in ids}
    assert all(split_of[place(i)] == name for name, ids in s.items() for i in ids)
    assert split_of["0000001"] == split_of["0000002"]  # look-alikes stay together
    assert s == make_splits(city, val_share=0.15, test_share=0.2)


def test_mixed_crops_keep_the_countryside_ones_and_add_labelled_city_ones(city, tmp_path):
    country = tmp_path / "country"
    for folder in ("train", "valid"):
        (country / folder).mkdir(parents=True)
        crop = Image.new("RGB", (256, 256), (40, 120, 40))
        crop.paste(RED, (20, 30, 40, 60))
        crop.save(country / folder / "field.jpg", quality=95)
        heridal.write_coco(country / folder, [("field.jpg", [(20.0, 30.0, 40.0, 60.0)])], 256, "made up")
    splits = make_splits(city, val_share=0.15, test_share=0.2)
    stats = export_mixed(city, splits, country, tmp_path / "mixed", size=256, workers=2)
    assert stats["train, countryside"] == {"crops": 1, "people": 1, "empty_crops": 0}
    assert stats["train, city"]["people"] and stats["train, city"]["empty_crops"]
    for folder, split in (("train", "train"), ("valid", "val")):
        target = tmp_path / "mixed" / folder
        crops = heridal.read_coco(target)
        assert {name for name, _ in crops} == {p.name for p in target.glob("*.jpg")}
        used = {name.removeprefix("visdrone_").rsplit("_", 1)[0] for name, _ in crops if name != "field.jpg"}
        assert used == set(splits[split])
        data = json.loads((target / "_annotations.coco.json").read_text())
        assert len({a["id"] for a in data["annotations"]}) == len(data["annotations"])
        for name, boxes in crops:
            im = np.asarray(Image.open(target / name), int)
            assert im.shape == (256, 256, 3)
            for x0, y0, x1, y1 in boxes:
                middle = im[int((y0 + y1) / 2), int((x0 + x1) / 2)]
                assert middle[0] > 190 and middle[1] < 60
    assert (country / "train/field.jpg").exists()


def test_a_crowd_gives_one_crop_with_people(city):
    rng = np.random.default_rng(0)
    crowd = [(x, y, x + 10, y + 20) for x in range(0, 1150, 60) for y in range(0, 850, 60)]
    assert len(heridal.choose_crops(1200, 900, crowd, 256, rng, empties=1, most=1)) == 1
    assert visdrone.PEOPLE == (1, 2)
