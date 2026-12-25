"""Real map imagery: loading orthophotos and painting people onto them.

These use small fake orthophotos built in the test, so they run without
downloading anything."""

import numpy as np
import pytest
from PIL import Image

from lookout.missions.sweeps import Sweep, coverage, run_mission
from lookout.simulator.detector import SimulatedDetector
from lookout.simulator.people import place_people
from lookout.simulator.scene import load_orthophoto

tifffile = pytest.importorskip("tifffile")

SOURCE_GSD = 0.0125  # 1.25 cm per pixel, like real drone orthophotos


def fake_ortho() -> np.ndarray:
    """An 80 × 60 m RGBA orthophoto: sandy ground, a dark stand of trees in
    the middle, and a transparent strip on the left outside the mapped area."""
    h, w = 4800, 6400
    rng = np.random.default_rng(0)
    img = np.empty((h, w, 4), np.uint8)
    img[..., :3] = (180, 165, 130)
    img[..., :3] += rng.integers(0, 12, (h, w, 1), dtype=np.uint8)
    img[..., 3] = 255
    img[1600:3200, 2800:4000, :3] = (40, 60, 35)  # trees: 15 × 20 m
    img[:, :800, 3] = 0  # 10 m strip with no data
    return img


@pytest.fixture(scope="module")
def ortho_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("ortho") / "site.tif"
    full = fake_ortho()
    with tifffile.TiffWriter(path) as tw:  # a pyramid, as cloud-optimised GeoTIFFs have
        options = dict(photometric="rgb", tile=(256, 256), extrasamples=["unassalpha"])
        tw.write(full, subifds=2, **options)
        tw.write(full[::2, ::2], subfiletype=1, **options)
        tw.write(full[::4, ::4], subfiletype=1, **options)
    return path


def test_geotiff_is_resampled_to_working_resolution(ortho_path):
    s = load_orthophoto(ortho_path, gsd=SOURCE_GSD, target_gsd=0.05)
    assert s.gsd == 0.05
    assert s.image.shape == (1200, 1600, 3)  # 60 × 80 m at 5 cm
    assert s.width_m == pytest.approx(80) and s.height_m == pytest.approx(60)
    assert not s.valid[:, :199].any()  # the no-data strip, 10 m wide
    assert s.valid[:, 201:].all()
    assert (s.image[~s.valid] == 0).all()  # outside the map is black, as the camera shows it
    assert s.persons == []


def test_people_go_on_open_mapped_ground(ortho_path):
    base = load_orthophoto(ortho_path, gsd=SOURCE_GSD)
    for seed in range(15):
        s = place_people(base, seed, persons=(4, 4), decoys=(8, 8))
        assert len(s.persons) == 4 and len(s.decoys) == 8
        for t in s.persons + s.decoys:
            assert t.x >= 10 + 5 - 1  # past the no-data strip, plus the margin
            assert 5 - 1 <= t.y <= 60 - 5 + 1 and t.x <= 80 - 5 + 1
            assert not (35 - 0.99 <= t.x <= 50 + 0.99 and 20 - 0.99 <= t.y <= 40 + 0.99)  # 1 m clear of the trees
        assert not s.persons[0].occluded


def test_placement_paints_the_image_and_keeps_the_background(ortho_path):
    base = load_orthophoto(ortho_path, gsd=SOURCE_GSD)
    s = place_people(base, 3)
    assert s.image is not base.image and not np.array_equal(s.image, base.image)
    assert place_people(base, 3).persons == s.persons  # reproducible
    p = s.persons[0]
    py, px = round(p.y / s.gsd), round(p.x / s.gsd)
    assert not np.array_equal(s.image[py, px], base.image[py, px])  # someone is actually drawn there


def test_plain_image_without_alpha_treats_black_as_no_data(tmp_path):
    img = np.full((600, 800, 3), 150, np.uint8)
    img[:, :100] = 0
    Image.fromarray(img).save(tmp_path / "ortho.png")
    s = load_orthophoto(tmp_path / "ortho.png", gsd=0.05)
    assert s.image.shape == (600, 800, 3)
    assert not s.valid[:, :100].any() and s.valid[:, 100:].all()


def test_coverage_counts_only_mapped_ground(ortho_path):
    s = load_orthophoto(ortho_path, gsd=SOURCE_GSD)
    # one photo over exactly the mapped part of the left half: 10–40 m of x
    events = [{"type": "capture", "x": 25, "y": 30, "width_m": 30, "height_m": 60}]
    assert coverage(s, events) == pytest.approx(30 / 70, abs=0.02)


def test_mission_over_real_ground(ortho_path):
    base = load_orthophoto(ortho_path, gsd=SOURCE_GSD)
    s = place_people(base, 1, persons=(3, 3))
    perfect = SimulatedDetector(s, size50_px=0.1, slope_px=0.01, decoy_rate=0, clutter_per_frame=0)
    result = run_mission(s, Sweep(altitude=40), perfect)
    assert result.score.found == 3 and result.score.false_alarms == 0
    assert result.coverage == pytest.approx(1.0)
