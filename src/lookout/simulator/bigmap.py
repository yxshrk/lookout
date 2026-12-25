"""Maps too large for memory, and satellite pictures lined up with them.

A drone map of a whole neighbourhood is billions of pixels. `TiledGround`
behaves like the (height, width, 3) array the simulator expects, but reads only
the tiles under the piece asked for. Painting onto it (a missing person, a
tarp) keeps the changed piece in memory and leaves the file alone.

`satellite_view` cuts the same ground out of a satellite picture stored in
another map projection, so both can be drawn on top of each other.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

EARTH_M, FLATTENING = 6378137.0, 1 / 298.257223563  # the WGS 84 ellipsoid
TILES_KEPT = 160  # about 125 MB


class _Level:
    """One zoom level of a tiled GeoTIFF."""

    def __init__(self, path: Path, level: int) -> None:
        import tifffile  # optional: only needed for GeoTIFFs

        logging.getLogger("tifffile").setLevel(logging.ERROR)
        self._file = tifffile.TiffFile(path)
        levels = self._file.series[0].levels
        self.page = levels[min(level, len(levels) - 1)].pages[0].aspage()
        if not self.page.is_tiled:
            raise ValueError(f"{path.name} is not stored in tiles")
        self.shape = (self.page.imagelength, self.page.imagewidth, 3)
        self.sizes = [(lv.shape[0], lv.shape[1]) for lv in levels]
        self.masks = [p for p in self._file.pages if getattr(p, "photometric", None) == 4]  # 4: where there is ground
        self.geo = self._file.geotiff_metadata or {}
        self._tiles: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def _tile(self, index: int) -> np.ndarray:
        if index in self._tiles:
            self._tiles.move_to_end(index)
            return self._tiles[index]
        page, handle = self.page, self.page.parent.filehandle
        decode, tables = page.decode, page.jpegtables  # the first use of either reads from the file, so before seeking
        offset, count = page.dataoffsets[index], page.databytecounts[index]
        if count:
            handle.seek(offset)
            tile = decode(handle.read(count), index, jpegtables=tables)[0]
            tile = np.zeros((page.tilelength, page.tilewidth, 3), np.uint8) if tile is None else tile[0][..., :3]
        else:  # nothing was mapped there
            tile = np.zeros((page.tilelength, page.tilewidth, 3), np.uint8)
        self._tiles[index] = tile
        if len(self._tiles) > TILES_KEPT:
            self._tiles.popitem(last=False)
        return tile

    def read(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Pixels [y0:y1, x0:x1]. Anything outside the picture is black."""
        out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        high, wide = self.page.tilelength, self.page.tilewidth
        across = math.ceil(self.shape[1] / wide)
        with self._lock:
            for row in range(max(y0, 0) // high, math.ceil(min(y1, self.shape[0]) / high)):
                for column in range(max(x0, 0) // wide, math.ceil(min(x1, self.shape[1]) / wide)):
                    tile = self._tile(row * across + column)
                    top, left = row * high, column * wide
                    a, b = max(y0, top), min(y1, top + tile.shape[0], self.shape[0])
                    c, d = max(x0, left), min(x1, left + tile.shape[1], self.shape[1])
                    if a < b and c < d:
                        out[a - y0 : b - y0, c - x0 : d - x0] = tile[a - top : b - top, c - left : d - left]
        return out


class TiledGround:
    """A map file that can be sliced like an array: `ground[y0:y1, x0:x1]`."""

    dtype, ndim = np.dtype(np.uint8), 3

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._level = _Level(self.path, 0)
        self.shape, self.geo = self._level.shape, self._level.geo
        self._painted: list[tuple[int, int, np.ndarray]] = []

    def copy(self) -> TiledGround:
        """The same map with its own layer of paint."""
        other = object.__new__(TiledGround)
        other.__dict__.update(self.__dict__, _painted=list(self._painted))
        return other

    def _window(self, key) -> tuple[int, int, int, int]:
        rows, columns = key[:2]
        (y0, y1, sy), (x0, x1, sx) = rows.indices(self.shape[0]), columns.indices(self.shape[1])
        if sy != 1 or sx != 1:
            raise IndexError("only whole windows can be read")
        return y0, max(y0, y1), x0, max(x0, x1)

    def __getitem__(self, key) -> np.ndarray:
        y0, y1, x0, x1 = self._window(key)
        out = self._level.read(y0, y1, x0, x1)
        for top, left, patch in self._painted:
            a, b = max(y0, top), min(y1, top + patch.shape[0])
            c, d = max(x0, left), min(x1, left + patch.shape[1])
            if a < b and c < d:
                out[a - y0 : b - y0, c - x0 : d - x0] = patch[a - top : b - top, c - left : d - left]
        return out

    def __setitem__(self, key, pixels: np.ndarray) -> None:
        y0, y1, x0, x1 = self._window(key)
        self._painted.append((y0, x0, np.array(pixels, np.uint8).reshape(y1 - y0, x1 - x0, 3)))

    def small(self, width: int) -> np.ndarray:
        """The whole map, unpainted, about `width` pixels across."""
        sizes = self._level.sizes
        level = max((i for i, size in enumerate(sizes) if size[1] >= width), default=0)
        source = _Level(self.path, level)
        picture = Image.fromarray(source.read(0, source.shape[0], 0, source.shape[1]))
        return np.asarray(picture.resize((width, round(width * self.shape[0] / self.shape[1])), Image.Resampling.BOX))

    def valid(self, width: int) -> np.ndarray:
        """Where the map has real ground, about `width` pixels across."""
        masks = [m for m in self._level.masks if m.shape[1] >= width]
        if not masks:
            return self.small(width).any(axis=2)
        mask = Image.fromarray((min(masks, key=lambda m: m.shape[1]).asarray() > 0).astype(np.uint8) * 255)
        size = (width, round(width * self.shape[0] / self.shape[1]))
        return np.asarray(mask.resize(size, Image.Resampling.BOX)) > 250

    @property
    def degrees(self) -> tuple[float, float, float, float]:
        """West, north, and the size of a pixel in degrees of longitude and latitude."""
        if "GeographicTypeGeoKey" not in self.geo or "ProjectedCSTypeGeoKey" in self.geo:
            raise ValueError(f"{self.path.name} is not stored in latitude and longitude")
        tie, scale = self.geo["ModelTiepoint"], self.geo["ModelPixelScale"]
        return tie[3], tie[4], scale[0], scale[1]

    @property
    def gsd(self) -> float:
        """Metres per pixel, the average of the two directions."""
        _, north, dx, dy = self.degrees
        mid = math.radians(north - dy * self.shape[0] / 2)
        e2 = FLATTENING * (2 - FLATTENING)
        bend = 1 - e2 * math.sin(mid) ** 2
        across = math.radians(dx) * EARTH_M / math.sqrt(bend) * math.cos(mid)
        down = math.radians(dy) * EARTH_M * (1 - e2) / bend**1.5
        return (across + down) / 2


def to_utm(lon: np.ndarray, lat: np.ndarray, zone: int, south: bool) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude in degrees to UTM metres (Snyder's series, good to a few millimetres within a zone)."""
    e2 = FLATTENING * (2 - FLATTENING)
    ep2 = e2 / (1 - e2)
    phi, lam = np.radians(lat), np.radians(lon - (zone * 6 - 183))
    n = EARTH_M / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    t, c, a = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2, np.cos(phi) * lam
    m = EARTH_M * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * phi)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * phi)
        - 35 * e2**3 / 3072 * np.sin(6 * phi)
    )
    east = 500000 + 0.9996 * n * (a + (1 - t + c) * a**3 / 6 + (5 - 18 * t + t**2 + 72 * c - 58 * ep2) * a**5 / 120)
    north = 0.9996 * (
        m
        + n
        * np.tan(phi)
        * (a**2 / 2 + (5 - t + 9 * c + 4 * c**2) * a**4 / 24 + (61 - 58 * t + t**2 + 600 * c - 330 * ep2) * a**6 / 720)
    )
    return east, north + (10_000_000 if south else 0)


def satellite_view(path: str | Path, like: TiledGround, width: int) -> np.ndarray:
    """The ground of `like` as a satellite saw it, `width` pixels across, with the same corners."""
    level = _Level(Path(path), 0)
    code = int(level.geo["ProjectedCSTypeGeoKey"])
    if not (32601 <= code <= 32660 or 32701 <= code <= 32760):
        raise ValueError(f"{Path(path).name} is not stored in UTM")
    west, north, dx, dy = like.degrees
    height = round(width * like.shape[0] / like.shape[1])
    # over a few kilometres the two projections differ by a shift, a stretch and a slight turn (to within 0.2 m),
    # so work the positions out exactly for a few points and fit that
    u, v = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9)))
    east, northing = to_utm(west + u * like.shape[1] * dx, north - v * like.shape[0] * dy, code % 100, code >= 32700)
    tie, scale = level.geo["ModelTiepoint"], level.geo["ModelPixelScale"]
    exact = np.stack([(east - tie[3]) / scale[0], (tie[4] - northing) / scale[1]], 1)
    (first, across, down), *_ = np.linalg.lstsq(np.stack([np.ones_like(u), u, v], 1), exact, rcond=None)
    u, v = (np.arange(width) + 0.5) / width, ((np.arange(height) + 0.5) / height)[:, None]
    columns, rows = (first[i] + across[i] * u + down[i] * v for i in (0, 1))
    x0, y0 = int(columns.min()) - 1, int(rows.min()) - 1
    window = level.read(y0, int(rows.max()) + 2, x0, int(columns.max()) + 2)
    shrink = max(1, int(like.shape[1] * like.gsd / width / scale[0]))  # average first, so fine detail does not flicker
    if shrink > 1:
        window = np.asarray(Image.fromarray(window).reduce(shrink))
    r = np.clip(((rows - y0) / shrink).astype(int), 0, window.shape[0] - 1)
    c = np.clip(((columns - x0) / shrink).astype(int), 0, window.shape[1] - 1)
    return window[r, c]
