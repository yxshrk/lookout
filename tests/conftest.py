import numpy as np
import pytest

from lookout.simulator.scene import Scene, Target


def blank_scene(width_m=120.0, height_m=90.0, gsd=0.04, persons=(), decoys=()) -> Scene:
    h, w = round(height_m / gsd), round(width_m / gsd)
    image = np.full((h, w, 3), 100, np.uint8)
    return Scene("blank", image, gsd, list(persons), list(decoys))


@pytest.fixture
def scene() -> Scene:
    return blank_scene(persons=[Target(30, 20, 1.7, 0.5), Target(90, 70, 0.6, 0.5)])
