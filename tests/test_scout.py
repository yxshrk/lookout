"""The high-altitude model: what covers the ground."""

import numpy as np

from lookout.vision.scout import CLASSES, ByDetail, ColourScout


def share(image, name, gsd=0.3):
    return float((ColourScout().analyse(image, gsd) == CLASSES.index(name)).mean())


def test_flat_dull_ground_is_water_and_green_is_trees():
    rng = np.random.default_rng(0)
    water = np.full((300, 400, 3), (105, 88, 72), np.uint8)
    plants = np.clip(np.array([60, 95, 45]) + rng.normal(0, 18, (300, 400, 1)), 0, 255).astype(np.uint8)
    assert share(water, "water") > 0.95 and share(plants, "trees") > 0.9


def test_roofs_stand_out_from_the_water_around_them():
    town = np.full((300, 400, 3), (105, 88, 72), np.uint8)
    for y in range(20, 280, 60):
        for x in range(20, 380, 60):
            town[y : y + 40, x : x + 40] = (205, 200, 195)
    classes = ColourScout().analyse(town, 0.3)
    k = classes.shape[0] / 300
    assert classes[round(40 * k), round(40 * k)] == CLASSES.index("buildings")
    assert classes[round(130 * k), round(10 * k)] == CLASSES.index("water")


def test_any_size_of_picture_gives_whole_numbers_of_classes():
    for shape, gsd in (((960, 1280, 3), 0.13), ((50, 70, 3), 2.0)):
        classes = ColourScout().analyse(np.zeros(shape, np.uint8), gsd)
        assert classes.ndim == 2 and classes.dtype == np.uint8 and classes.max() < len(CLASSES)


def test_sharp_and_blurry_pictures_can_go_to_different_models():
    class Always:
        def __init__(self, k):
            self.k = k

        def analyse(self, image, gsd):
            return np.full((2, 2), self.k, np.uint8)

    scout, picture = ByDetail(Always(1), Always(2), 0.5), np.zeros((8, 8, 3), np.uint8)
    assert scout.analyse(picture, 0.13)[0, 0] == 1 and scout.analyse(picture, 0.79)[0, 0] == 2
