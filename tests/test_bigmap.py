"""Maps read piece by piece, and the satellite picture lined up with them."""

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
from lookout.simulator.bigmap import TiledGround, satellite_view, to_utm  # noqa: E402

WEST, NORTH, STEP = -51.2, -29.9, 4e-6  # degrees; about 0.4 m per pixel


def save(path, image, geo):
    """A tiled GeoTIFF with the few tags that say where it is."""
    kind, scale, tie = geo
    keys = (
        (1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326)
        if kind == "degrees"
        else (1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, kind)
    )
    tifffile.imwrite(
        path,
        image,
        tile=(64, 64),
        photometric="rgb",
        extratags=[
            (33550, "d", 3, (*scale, 0.0), True),
            (33922, "d", 6, (0.0, 0.0, 0.0, *tie, 0.0), True),
            (34735, "H", len(keys), keys, True),
        ],
    )


@pytest.fixture
def ground(tmp_path):
    pixels = np.random.default_rng(0).integers(1, 255, (300, 500, 3), np.uint8)
    save(tmp_path / "map.tif", pixels, ("degrees", (STEP, STEP), (WEST, NORTH)))
    return TiledGround(tmp_path / "map.tif"), pixels


def test_any_window_is_the_same_as_from_the_whole_picture(ground):
    tiled, pixels = ground
    assert tiled.shape == pixels.shape
    for y0, y1, x0, x1 in ((0, 300, 0, 500), (60, 70, 60, 200), (250, 400, 450, 600), (5, 5, 3, 9)):
        assert np.array_equal(tiled[y0:y1, x0:x1], pixels[y0:y1, x0:x1])


def test_paint_stays_on_its_own_copy(ground):
    tiled, pixels = ground
    copy = tiled.copy()
    copy[100:110, 120:140] = np.full((10, 20, 3), 7, np.uint8)
    assert (copy[90:120, 110:150][10:20, 10:30] == 7).all() and np.array_equal(copy[0:90, 0:500], pixels[:90])
    assert np.array_equal(tiled[:300, :500], pixels)


def test_scale_comes_from_the_file(ground):
    assert ground[0].gsd == pytest.approx(0.414, abs=0.005)


def test_utm_agrees_with_what_is_known_without_it():
    """The centre of a zone is at 500 km on the equator, and the length of a degree of latitude at 30.5 degrees
    follows from the usual series: 111132.95 - 559.82 cos 2a + 1.18 cos 4a."""
    assert to_utm(np.array(-51.0), np.array(0.0), 22, False) == pytest.approx((500000, 0))
    assert to_utm(np.array(-51.0), np.array(0.0), 22, True) == pytest.approx((500000, 10_000_000))
    _, one = to_utm(np.array(-51.0), np.array(-30.0), 22, True)
    _, two = to_utm(np.array(-51.0), np.array(-31.0), 22, True)
    assert (one - two) / 0.9996 == pytest.approx(110_861, abs=15)


def test_the_satellite_picture_lines_up_with_the_map(ground, tmp_path):
    tiled, _ = ground
    east, north = to_utm(np.array(WEST), np.array(NORTH), 22, True)
    step, size = 0.5, 700
    # a picture whose colours say where each pixel is: red counts columns, green counts rows
    rows, columns = np.mgrid[0:size, 0:size]
    picture = np.stack([columns // 4, rows // 4, np.zeros_like(rows)], 2).astype(np.uint8)
    save(tmp_path / "sat.tif", picture, (32722, (step, step), (float(east) - 50, float(north) + 50)))
    view = satellite_view(tmp_path / "sat.tif", tiled, 250)
    assert view.shape == (150, 250, 3)
    for row, column in ((0, 0), (149, 249), (75, 125), (149, 0)):
        lon, lat = WEST + (column + 0.5) * 2 * STEP, NORTH - (row + 0.5) * 2 * STEP
        e, n = to_utm(np.array(lon), np.array(lat), 22, True)
        want = (e - east + 50) / step, (north + 50 - n) / step
        assert view[row, column, :2].astype(int) * 4 == pytest.approx(np.array(want), abs=4.5)
