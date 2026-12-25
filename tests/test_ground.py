"""The trained high-altitude model, with a stand-in backbone so that no weights are needed."""

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("rfdetr")

from lookout.training import ground  # noqa: E402
from lookout.training.ground import Photos, confusion, mean_overlap, overlaps, repainted  # noqa: E402
from lookout.vision.ground import BLURRIEST, TILE, GroundScout  # noqa: E402
from lookout.vision.scout import CLASSES, UNKNOWN  # noqa: E402


class Backbone(torch.nn.Module):
    """Four levels of 384 numbers for every 16 pixels, like the real one."""

    def __init__(self):
        super().__init__()
        self.look = torch.nn.Conv2d(3, 384, 16, 16)

    def forward(self, x):
        return [self.look(x)] * 4


class ByBrightness(torch.nn.Module):
    """Dark is class 0, bright is the last class."""

    def __init__(self):
        super().__init__()
        self.anything = torch.nn.Parameter(torch.zeros(1))

    def forward(self, pictures):
        level = torch.nn.functional.avg_pool2d(pictures.mean(1, keepdim=True), 4)
        return -50 * (level - torch.linspace(0, 1, len(CLASSES)).view(1, -1, 1, 1)) ** 2


@pytest.mark.parametrize("shape, gsd", [((960, 1280), 0.131), ((300, 700), 0.79), ((50, 70), 2.0), ((200, 1000), 0.05)])
def test_a_picture_of_any_size_gives_the_same_picture_in_classes(shape, gsd):
    picture = np.zeros((*shape, 3), np.uint8)
    picture[:, shape[1] // 2 :] = 255
    cover = GroundScout(ByBrightness()).analyse(picture, gsd)
    assert (
        cover.dtype == np.uint8
        and abs(cover.shape[1] / cover.shape[0] - shape[1] / shape[0]) < 0.1 * shape[1] / shape[0]
    )
    middle = cover.shape[1] // 2
    assert (cover[:, : middle - 2] == 0).all() and (cover[:, middle + 2 :] == len(CLASSES) - 1).all()


def test_a_blurry_picture_is_enlarged_to_what_the_model_works_at():
    assert GroundScout(ByBrightness()).analyse(np.zeros((100, 200, 3), np.uint8), 4 * BLURRIEST).shape == (100, 200)


def test_the_model_answers_every_four_pixels_and_learns_without_touching_the_backbone(tmp_path, monkeypatch):
    for module in ("training", "vision"):  # the one that trains the model, and the one that loads it
        monkeypatch.setattr(
            f"lookout.{module}.ground.detector_backbone", lambda checkpoint: torch.manual_seed(1) and Backbone()
        )
    for part, count in (("train", 3), ("valid", 2)):
        (tmp_path / part).mkdir()
        for i in range(count):
            cover = np.zeros((90, 120), np.uint8)
            cover[:, 60:] = 1
            Image.fromarray(np.stack([cover * 200 + 20] * 3, -1)).save(tmp_path / part / f"{i}.jpg")
            Image.fromarray(cover).save(tmp_path / part / f"{i}.png")
    best = ground.train(
        tmp_path, tmp_path / "detector.pth", tmp_path / "out", steps=10, batch=2, device="cpu", workers=0
    )
    saved = torch.load(best, weights_only=True)
    assert not any(name.startswith("backbone.") for name in saved["net"]), "the detector's weights are not stored twice"
    scout = GroundScout.load(best, "cpu")
    assert scout.net(torch.zeros(1, 3, TILE, TILE)).shape == (1, len(CLASSES), TILE // 4, TILE // 4)


def test_training_squares_are_the_same_every_time_and_never_invent_labels(tmp_path):
    Image.fromarray(np.full((90, 120, 3), 90, np.uint8)).save(tmp_path / "1.jpg")
    Image.fromarray(np.full((90, 120), 2, np.uint8)).save(tmp_path / "1.png")
    photos = Photos(tmp_path, 5)
    picture, cover = photos[3]
    assert picture.shape == (3, TILE, TILE) and cover.shape == (TILE // 4, TILE // 4)
    assert 0 <= picture.min() and picture.max() <= 1 and set(cover.unique().tolist()) <= {2, UNKNOWN}
    assert torch.equal(picture, photos[3][0]) and not torch.equal(picture, photos[4][0])


def test_scores_count_agreement_and_skip_unknown_ground(tmp_path):
    cover = np.zeros((40, 160), np.uint8)
    cover[:, 80:] = len(CLASSES) - 1
    Image.fromarray(np.stack([(cover > 0) * np.uint8(255)] * 3, -1)).save(tmp_path / "5.jpg", quality=100)
    cover[:10] = UNKNOWN
    Image.fromarray(cover).save(tmp_path / "5.png")
    counts = confusion(GroundScout(ByBrightness()), tmp_path)
    assert counts.sum() == 30 * 160 and np.trace(counts) >= 0.95 * counts.sum()
    assert overlaps(np.array([[8, 2], [0, 10]])) == pytest.approx([0.8, 10 / 12])
    assert mean_overlap(np.eye(4)) == 1


def test_repainting_changes_water_and_roofs_and_nothing_else():
    cover = np.full((60, 60), 3, np.uint8)
    cover[:20], cover[30:50, 10:40] = ground.WATER, ground.BUILDINGS
    picture = np.full((60, 60, 3), 120, np.uint8)
    changed = np.zeros((60, 60), bool)
    for seed in range(8):
        new = repainted(picture, cover, np.random.default_rng(seed))
        changed |= (new != picture).any(2)
    assert (
        (changed[cover == 3] == 0).all()
        and changed[cover == ground.WATER].mean() > 0.9
        and changed[cover == ground.BUILDINGS].mean() > 0.9
    )
