"""Tiling and scoring, with a detector that finds pure red."""

import numpy as np
import pytest

from lookout.training.evaluate import Evaluation, evaluate, iou, pool
from lookout.vision.tiles import detect_tiled, nms, tile_corners


def red_detector(tiles):
    out = []
    for t in tiles:
        ys, xs = np.where((t[..., 0] > 200) & (t[..., 1] < 50))
        out.append(
            (np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], float), np.array([0.9]))
            if len(xs)
            else (np.zeros((0, 4)), np.zeros(0))
        )
    return out


def test_iou():
    assert iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]) == pytest.approx(
        np.array([[1, 1 / 3, 0]])
    )


@pytest.mark.parametrize("w,h", [(4000, 3000), (640, 480), (500, 375), (512, 512), (513, 900)])
def test_tiles_cover_every_pixel(w, h):
    seen = np.zeros((h, w), bool)
    for x, y in tile_corners(w, h, 512, 128):
        assert x >= 0 and y >= 0
        seen[y : y + 512, x : x + 512] = True
    assert seen.all()


def test_tiled_detection_finds_each_person_once_in_the_right_place():
    # one on a tile seam, one in a corner: several tiles see each of them, some only in part
    for box in [(380, 380, 440, 430), (490, 100, 530, 160), (960, 720, 1000, 760)]:
        image = np.full((760, 1000, 3), 90, np.uint8)
        x0, y0, x1, y1 = box
        image[y0:y1, x0:x1] = (255, 0, 0)
        boxes, scores = detect_tiled(red_detector, image, batch=3)
        assert boxes.tolist() == [list(box)]


def test_nms_removes_repeats_and_fragments_but_keeps_neighbours():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 5, 10], [12, 0, 22, 10]], float)
    assert nms(boxes, np.array([0.9, 0.8, 0.7, 0.6])).tolist() == [0, 3]
    assert nms(np.zeros((0, 4)), np.zeros(0)).tolist() == []


def test_evaluation_counts():
    person, other, empty = [0, 0, 10, 10], [50, 50, 60, 60], np.zeros((0, 4))
    e = evaluate(
        [
            (
                np.array([person, person, [80, 80, 90, 90]], float),
                np.array([0.9, 0.8, 0.3]),
                np.array([person, other], float),
            ),
            (np.array([person], float), np.array([0.7]), empty),
            (empty, np.zeros(0), empty),
        ]
    )
    assert e.people == 2 and e.photos == 3
    assert e.correct.tolist() == [True, False, False, False]  # the repeat is a false alarm
    assert e.at(0.5) == pytest.approx({"recall": 0.5, "precision": 1 / 3, "false_alarms_per_photo": 2 / 3})
    assert e.ap() == pytest.approx(0.5)
    assert e.best_threshold() == 0.9


def test_pooling_matches_scoring_everything_at_once():
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    first, second = (b, np.array([0.9, 0.4]), b[:1]), (b, np.array([0.6, 0.5]), b)
    together, pooled = evaluate([first, second]), pool([evaluate([first]), evaluate([second])])
    assert pooled.ap() == pytest.approx(together.ap()) and pooled.best_threshold() == together.best_threshold()
    assert (pooled.people, pooled.photos) == (3, 2)


def test_perfect_and_empty_evaluations():
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    assert evaluate([(b, np.array([0.9, 0.8]), b)]).ap() == pytest.approx(1.0)
    nothing = Evaluation(np.zeros(0), np.zeros(0, bool), 3, 1)
    assert nothing.ap() == 0 and nothing.at(0.5)["recall"] == 0


def test_average_precision_matches_the_coco_tools():
    coco = pytest.importorskip("pycocotools.coco")
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(0)
    results, images, truth, found = [], [], [], []
    for i in range(40):
        c = rng.uniform(0, 900, (rng.integers(0, 5), 2))
        t = np.hstack([c, c + rng.uniform(20, 60, (len(c), 2))])
        d = np.vstack(
            [
                t[rng.random(len(t)) < 0.8] + rng.normal(0, 3, 4),
                np.tile(rng.uniform(0, 900, (2, 1)), 4) + [0, 0, 30, 30],
            ]
        )
        s = rng.random(len(d))
        results.append((d, s, t))
        images.append({"id": i, "width": 1000, "height": 1000})
        for b in t:
            truth.append(
                {
                    "id": len(truth) + 1,
                    "image_id": i,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                    "area": (b[2] - b[0]) * (b[3] - b[1]),
                }
            )
        found += [
            {"image_id": i, "category_id": 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(v)}
            for b, v in zip(d, s)
        ]
    gt = coco.COCO()
    gt.dataset = {"info": {}, "images": images, "annotations": truth, "categories": [{"id": 1, "name": "person"}]}
    gt.createIndex()
    ev = COCOeval(gt, gt.loadRes(found), "bbox")
    ev.evaluate(), ev.accumulate(), ev.summarize()
    assert evaluate(results).ap() == pytest.approx(ev.stats[1], abs=0.01)
