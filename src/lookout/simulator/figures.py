"""People as a drone sees them from above, rendered instead of photographed.

The missing people in a simulated mission are made up, so their pictures are
too. Cut-outs of real people would put somebody's photo into a disaster they
were never in, and the detector may have trained on the same photo. A figure
here is a small 3D body in clothes (body.py), seen from above through a
slightly tilted camera, lit by the sky and the sun, with the shadow it throws
on the ground.

`Light` should match the map. Hard shadows on a cloudy day give a fake away.
A person may stand in water: only what is above it is drawn, with a faint ring
where the body meets it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from .body import ADULT_M, HAIR, SHOES, SKIN, TROUSERS, WEARING, posed_body

FINE_M = 0.01  # figures are rendered at about a centimetre per pixel and then averaged down


@dataclass(frozen=True)
class Light:
    """The conditions a map was photographed in, so that a figure looks like part of it."""

    shadow_deg: float = 41.0  # the way shadows fall on the map: 0 is right, 90 is down
    height_deg: float = 50.0  # how high the sun stands
    sun: float = 1.0  # 1 under a clear sky, 0 when it is overcast and nothing throws a sharp shadow
    blur: float = 0.45  # how soft the map's own edges are, in pixels
    # degrees round the sun the bright sky reaches: under haze a shadow is dark at the body and fades away
    spread: float = 0.0
    occlusion: float = 1.0  # how much sky light the ground loses close round a body, against a clear day
    grain: float = 2.0  # the map's own noise, in levels of 0 to 255
    # how far from straight above the map's photos may see somebody: metres sideways for every metre up
    lean: float = 0.35
    jpeg: int = 0  # the JPEG quality the map was saved at, 0 if it was not: a figure is saved into it the same way


CLEAR_DAY = Light()


@dataclass(frozen=True)
class Figure:
    """A rendered person, ready to be laid over the ground."""

    left: int  # of the pixel the person stands in
    top: int
    colour: np.ndarray  # (H, W, 3), already multiplied by `cover`
    cover: np.ndarray  # (H, W, 1) how much of each pixel the body hides
    shade: np.ndarray  # (H, W, 3) what is left of the light on the ground
    w: float  # size of the body in metres, without its shadow
    h: float

    def over(self, ground: np.ndarray, top: int = 0, left: int = 0) -> np.ndarray:
        """The ground with this person on it. `top` and `left` say which part of the figure `ground` starts at."""
        part = slice(top, top + ground.shape[0]), slice(left, left + ground.shape[1])
        out = ground * self.shade[part] * (1 - self.cover[part]) + self.colour[part]
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------- rendering


def figure(
    rng: np.random.Generator,
    gsd: float,
    pose: str,
    wearing: str | tuple[float, float, float],
    light: Light = CLEAR_DAY,
    height: float = ADULT_M,
    offset: tuple[float, float] = (0.0, 0.0),
    water: float = 0.0,
) -> Figure:
    """Render one person for a map with `gsd` metres per pixel. `offset` is where in its pixel the middle of the body
    should be, from 0 to 1. `wearing` is a colour's name or its red, green and blue. `water` is how deep in metres the
    person stands in water: only what is above it is drawn, from its surface up."""
    balls = posed_body(rng, pose, height)
    if water > 0:
        balls = balls[balls[:, 2] + balls[:, 3] > water]
        if not len(balls):
            raise ValueError(f"nothing of somebody {height:.2f} m tall {pose} shows above {water:.2f} m of water")
        balls[:, 2] -= water
    body, shadows = _placed(rng, balls, light)
    canvas = _canvas(gsd, offset, body, shadows if light.sun else [])
    surface, made_of, normal = _from_above(canvas, body)
    hidden = surface >= 0  # the ground under the body

    lit = _light_on_body(canvas, surface, normal, light)
    dress = WEARING[wearing] if isinstance(wearing, str) else tuple(float(v) for v in wearing)
    colours = np.array(
        [  # in the order of body.MATERIALS
            SKIN[rng.integers(len(SKIN))],
            HAIR[rng.integers(len(HAIR))],
            dress,
            TROUSERS[rng.integers(len(TROUSERS))],
            SHOES[rng.integers(len(SHOES))],
        ],
        float,
    )
    folds = Image.fromarray(rng.normal(0, 1, (canvas.high, canvas.wide)).astype(np.float32))
    folds = np.asarray(folds.resize((canvas.wide * canvas.k, canvas.high * canvas.k), Image.Resampling.BICUBIC))
    rgb = colours[made_of] * (lit * (1 + 0.07 * folds))[..., None]

    shade = _light_on_ground(canvas, surface, shadows, body.r, light)
    if water > 0:
        shade = shade * (1 + 0.3 * _ring(canvas, body)[..., None])

    lens = light.blur * canvas.k
    cover = canvas.shrink(_blur(hidden.astype(float), lens))
    colour = canvas.shrink(np.stack([_blur(rgb[..., c] * hidden, lens) for c in range(3)], -1))
    grain = rng.normal(0, light.grain, (canvas.high, canvas.wide, 1))
    rows, columns = np.nonzero(hidden)
    return Figure(
        canvas.left,
        canvas.top,
        colour + grain * cover,
        cover,
        canvas.shrink(shade),
        w=float(canvas.x[columns.max()] - canvas.x[columns.min()]) + canvas.fine,
        h=float(canvas.y[rows.max()] - canvas.y[rows.min()]) + canvas.fine,
    )


@dataclass(frozen=True)
class _Balls:
    """A body on the map, as the camera sees it: metres from the middle of the picture, one entry for every ball."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray  # above the ground or the water
    r: np.ndarray
    of: np.ndarray  # index into MATERIALS


@dataclass(frozen=True)
class _Shadows:
    """What one point of the bright sky throws on the ground: an ellipse for every ball."""

    x: np.ndarray
    y: np.ndarray
    stretch: np.ndarray  # how long they are; they are as wide as the ball
    way: np.ndarray  # the direction they fall in


@dataclass(frozen=True)
class _Canvas:
    """The fine pixels a figure is drawn on, `k` by `k` of them for every pixel of the map."""

    left: int  # map pixels, from the one the person stands in
    top: int
    wide: int
    high: int
    k: int
    fine: float  # metres per fine pixel
    x: np.ndarray  # where on the ground every fine column and row is
    y: np.ndarray

    def blank(self) -> np.ndarray:
        return np.zeros((self.high * self.k, self.wide * self.k))

    def near(self, x: float, y: float, reach: float) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
        """The part of the canvas within `reach` of a point, and how far every pixel there is from it."""
        rows, columns = np.searchsorted(self.y, (y - reach, y + reach)), np.searchsorted(self.x, (x - reach, x + reach))
        part = slice(*rows), slice(*columns)
        return part, self.x[part[1]][None, :] - x, self.y[part[0]][:, None] - y

    def shrink(self, picture: np.ndarray) -> np.ndarray:
        """Averaged down to the pixels of the map."""
        return picture.reshape(self.high, self.k, self.wide, self.k, -1).mean((1, 3))


def _placed(rng: np.random.Generator, balls: np.ndarray, light: Light) -> tuple[_Balls, list[_Shadows]]:
    """Turn a body any way round, look at it a little from the side, and throw its shadows."""
    turn = rng.uniform(0, 2 * math.pi)
    x = balls[:, 0] * math.cos(turn) - balls[:, 1] * math.sin(turn)
    y = balls[:, 0] * math.sin(turn) + balls[:, 1] * math.cos(turn)
    z, r, of = balls[:, 2], balls[:, 3], balls[:, 4].astype(int)
    lean, a = rng.uniform(0, 1) * light.lean, rng.uniform(0, 2 * math.pi)  # rarely right under the lens
    tilt = lean * np.array((math.cos(a), math.sin(a)))
    above = np.maximum(z, 0)  # a ball half under water throws a shadow from its middle at the surface
    shadows = []
    for direction, up in _sky(light):
        way, e = _way(direction), math.radians(up)
        shadows.append(
            _Shadows(x + above / math.tan(e) * way[0], y + above / math.tan(e) * way[1], r / math.sin(e), way)
        )
    x, y = x + z * tilt[0], y + z * tilt[1]
    middle = ((x - r).min() + (x + r).max()) / 2, ((y - r).min() + (y + r).max()) / 2
    return (
        _Balls(x - middle[0], y - middle[1], z, r, of),
        [replace(s, x=s.x - middle[0], y=s.y - middle[1]) for s in shadows],
    )


def _way(degrees: float) -> np.ndarray:
    """A direction on the map: 0 is right, 90 is down."""
    return np.array((math.cos(math.radians(degrees)), math.sin(math.radians(degrees))))


def _canvas(gsd: float, offset: tuple[float, float], body: _Balls, shadows: list[_Shadows]) -> _Canvas:
    """A canvas that has room for the body, these shadows and the softest shading round them."""
    k, soft = max(1, math.ceil(gsd / FINE_M)), 0.45  # metres
    fine = gsd / k
    reach_x = max([np.abs(body.x).max() + body.r.max()] + [(np.abs(s.x) + s.stretch).max() for s in shadows]) + soft
    reach_y = max([np.abs(body.y).max() + body.r.max()] + [(np.abs(s.y) + s.stretch).max() for s in shadows]) + soft
    left, top = math.floor(-reach_x / gsd), math.floor(-reach_y / gsd)
    wide, high = math.ceil(reach_x / gsd) + 1 - left, math.ceil(reach_y / gsd) + 1 - top
    return _Canvas(
        left,
        top,
        wide,
        high,
        k,
        fine,
        x=(np.arange(wide * k) + 0.5) * fine + (left - offset[0]) * gsd,
        y=(np.arange(high * k) + 0.5) * fine + (top - offset[1]) * gsd,
    )


def _from_above(canvas: _Canvas, body: _Balls) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the camera sees in every fine pixel: how high the body is there, -1 beside it, what it is made of, and
    which way its surface faces."""
    surface = canvas.blank() - 1.0
    made_of = np.zeros(surface.shape, int)
    normal = np.zeros((*surface.shape, 3))
    for x, y, z, r, of in zip(body.x, body.y, body.z, body.r, body.of):
        part, dx, dy = canvas.near(x, y, r)
        bulge = np.sqrt(np.maximum(r**2 - dx**2 - dy**2, 0))
        seen = (bulge > 0) & (z + bulge > np.maximum(surface[part], 0))
        surface[part] = np.where(seen, z + bulge, surface[part])
        made_of[part] = np.where(seen, of, made_of[part])
        facing = np.stack([dx + 0 * dy, dy + 0 * dx, bulge], -1) / r
        normal[part] = np.where(seen[..., None], facing, normal[part])
    return surface, made_of, normal


def _light_on_body(canvas: _Canvas, surface: np.ndarray, normal: np.ndarray, light: Light) -> np.ndarray:
    """Light from the whole sky, less where something taller is close by, and from the sun where it reaches."""
    height = np.maximum(surface, 0)
    crowded = np.clip((_blur(height, 0.07 / canvas.fine) - height) * 1.6, 0, 0.45)
    lit = (0.62 + 0.38 * normal[..., 2]) * (1 - crowded)
    if not light.sun:
        return lit * 1.1
    up, away = math.radians(light.height_deg), -_way(light.shadow_deg)
    to_sun = np.array((*(away * math.cos(up)), math.sin(up)))
    facing = np.clip(normal @ to_sun, 0, None) * ~_self_shadow(surface, away, math.tan(up), canvas.fine)
    return lit * (1 - 0.58 * light.sun) + 0.95 * light.sun * facing


def _light_on_ground(
    canvas: _Canvas, surface: np.ndarray, shadows: list[_Shadows], r: np.ndarray, light: Light
) -> np.ndarray:
    """What is left of the light on the ground, for red, green and blue."""
    dim = canvas.blank() + 1.0  # it loses a little sky light near the body, most where the body touches it
    for low, upper in ((0, 0.25), (0.25, 0.7), (0.7, 2.5)):
        slab = (surface >= 0) & (surface > low)
        near = (low + min(upper, 1.5)) / 2
        loss = min(0.5 * light.occlusion / (1 + 2 * near), 0.9)
        dim *= 1 - loss * _blur(slab.astype(float), (0.05 + 0.16 * near) / canvas.fine)
    shadow = canvas.blank()
    for s in shadows if light.sun else ():  # each part of the bright sky throws its own
        one = np.zeros(shadow.shape, bool)
        for x, y, long, wide in zip(s.x, s.y, s.stretch, r):
            part, dx, dy = canvas.near(x, y, long)
            along, across = dx * s.way[0] + dy * s.way[1], -dx * s.way[1] + dy * s.way[0]
            one[part] |= (along / long) ** 2 + (across / wide) ** 2 < 1
        shadow += one / len(shadows)
    dark = _blur(shadow, max(0.012 / canvas.fine, light.blur * canvas.k))[..., None] * light.sun
    return dim[..., None] * (1 - dark * np.array((0.8, 0.77, 0.7)))  # sky light in a shadow is a little blue


def _ring(canvas: _Canvas, body: _Balls) -> np.ndarray:
    """The faint light ring where a body goes into the water, from 0 to 1."""
    meets = np.zeros(canvas.blank().shape, bool)
    for i in np.nonzero(np.abs(body.z) < body.r)[0]:
        part, dx, dy = canvas.near(body.x[i], body.y[i], body.r[i])
        meets[part] |= dx**2 + dy**2 < body.r[i] ** 2 - body.z[i] ** 2
    return np.clip(_blur(meets.astype(float), 0.04 / canvas.fine) * 2.5, 0, 1) * (1 - meets)


def _sky(light: Light) -> list[tuple[float, float]]:
    """Where the light comes from, as (shadow direction, height of the light) in degrees: the sun alone, or with a
    spread a dozen points of the bright sky round it, spaced evenly over a disc (on the sky, a degree of direction is
    narrower the higher it is)."""
    if light.spread <= 0:
        return [(light.shadow_deg, light.height_deg)]
    out = []
    for i in range(12):
        far, turn = light.spread * math.sqrt((i + 0.5) / 12), i * 2.39996
        e = min(max(light.height_deg + far * math.sin(turn), 5.0), 89.0)
        out.append((light.shadow_deg + far * math.cos(turn) / math.cos(math.radians(e)), e))
    return out


def _blur(a: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur, done on frequencies so that a wide one costs no more than a narrow one. The edges wrap around."""
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (math.pi * radius) ** 2 * (fx**2 + fy**2)), a.shape)


def _self_shadow(surface: np.ndarray, to_sun: np.ndarray, climb: float, fine: float) -> np.ndarray:
    """Where on the body something taller stands between it and the sun."""
    hidden = np.zeros(surface.shape, bool)
    for far in np.arange(0.04, 0.6, 0.03):
        dx, dy = (round(float(v) * far / fine) for v in to_sun)
        hidden |= np.roll(surface, (-dy, -dx), (0, 1)) > surface + far * climb + 0.02
    return hidden
