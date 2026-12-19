"""People as a drone sees them from above, rendered instead of photographed.

The missing people in a simulated mission are made up, so their pictures are
too. Cut-outs of real people would put somebody's photo into a disaster they
were never in, and the detector may have trained on the same photo. A figure
here is a small 3D body in clothes: a chain of balls for every limb, posed,
seen from above through a slightly tilted camera, lit by the sky and the sun,
with the shadow it throws on the ground.

`Light` should match the map. Hard shadows on a cloudy day give a fake away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

POSES = ("lying", "sitting", "standing")
WEARING = {"red": (196, 38, 40), "orange": (236, 118, 30), "yellow": (238, 212, 55), "blue": (40, 78, 178),
           "white": (232, 232, 228), "black": (34, 34, 40), "green": (72, 110, 58), "brown": (110, 78, 52)}
TROUSERS = ((42, 52, 78), (30, 30, 36), (120, 104, 78), (78, 80, 86), (62, 84, 124))  # jeans, black, khaki, grey, pale jeans
HAIR = ((28, 22, 20), (28, 22, 20), (58, 38, 24), (122, 88, 52), (150, 148, 144))
SKIN = ((226, 184, 152), (192, 142, 106), (128, 88, 62), (88, 60, 44))
SHOES = ((36, 34, 36), (214, 212, 206), (92, 74, 58))
ADULT_M = 1.72
FINE_M = 0.01  # figures are rendered at about a centimetre per pixel and then averaged down

Point = tuple[float, float, float]  # metres: forwards, to the side, up


@dataclass(frozen=True)
class Light:
    """The conditions a map was photographed in, so that a figure looks like part of it."""

    shadow_deg: float = 41.0  # the way shadows fall on the map: 0 is right, 90 is down
    height_deg: float = 50.0  # how high the sun stands
    sun: float = 1.0  # 1 under a clear sky, 0 when it is overcast and nothing throws a sharp shadow
    blur: float = 0.45  # how soft the map's own edges are, in pixels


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


# ------------------------------------------------------------------ bodies

def _limb(*joints: tuple[Point, float], of: str) -> list[tuple[float, float, float, float, str]]:
    """Balls close together along a line of joints, each (point, radius)."""
    balls = []
    for (a, ra), (b, rb) in zip(joints, joints[1:]):
        n = max(2, math.ceil(math.dist(a, b) / (0.25 * min(ra, rb))))
        for t in np.linspace(0, 1, n):
            balls.append((*(float(p + (q - p) * t) for p, q in zip(a, b)), float(ra + (rb - ra) * t), of))
    return balls


def _body(rng: np.random.Generator, hips: Point, chest: Point, knees: list[Point], feet: list[Point], elbows: list[Point],
          hands: list[Point], head: Point, toes: Point, bulk: float) -> list[tuple[float, float, float, float, str]]:
    """A dressed body around the given joints. Left and right come as pairs, left (negative side) first."""
    sleeves, shorts = rng.random() < 0.5, rng.random() < 0.3
    balls = []
    for side, knee, foot, elbow, hand in zip((-1, 1), knees, feet, elbows, hands):
        hip = (hips[0], hips[1] + 0.085 * side, hips[2])
        shoulder = (chest[0], chest[1] + 0.175 * side, chest[2])
        balls += _limb((hip, 0.092 * bulk), (knee, 0.064 * bulk), of="trousers")
        balls += _limb((knee, 0.06 * bulk), (foot, 0.045), of="skin" if shorts else "trousers")
        balls += _limb((foot, 0.05), (tuple(f + t for f, t in zip(foot, toes)), 0.045), of="shoes")
        balls += _limb((shoulder, 0.066 * bulk), (elbow, 0.05 * bulk), of="top")
        balls += _limb((elbow, 0.046 * bulk), (hand, 0.034), of="top" if sleeves else "skin")
        balls += _limb((hand, 0.042), (hand, 0.042), of="skin")
        waist, rib = ((p[0], p[1] + 0.07 * side, p[2]) for p in (hips, chest))
        balls += _limb((waist, 0.112 * bulk), (rib, 0.118 * bulk), of="top")
    balls += _limb(((hips[0], hips[1] - 0.07, hips[2]), 0.116 * bulk), ((hips[0], hips[1] + 0.07, hips[2]), 0.116 * bulk), of="trousers")
    balls += _limb(((chest[0], chest[1] - 0.16, chest[2]), 0.078 * bulk), ((chest[0], chest[1] + 0.16, chest[2]), 0.078 * bulk), of="top")
    balls += _limb((hips, 0.12 * bulk), (chest, 0.126 * bulk), of="top")
    balls += _limb((chest, 0.06), (head, 0.06), of="skin")
    up = np.subtract(head, chest) / max(math.dist(head, chest), 1e-6)  # out through the top of the head
    front = np.array((1.0, 0, 0)) - up * up[0]  # where the face points
    front = front / max(float(np.linalg.norm(front)), 1e-6)
    at = lambda f, u: tuple(float(v) for v in np.array(head) + front * f + up * u)  # noqa: E731
    balls += _limb((at(0.02, -0.02), 0.088), (at(0.03, 0.02), 0.09), of="skin")
    balls += _limb((at(-0.03, -0.03), 0.096), (at(-0.012, 0.045), 0.098), of="hair")
    return balls


def _pose(rng: np.random.Generator, pose: str, height: float) -> np.ndarray:
    """The balls of a posed body: (n, 5) with x, y, z, radius and an index into MATERIALS."""
    wobble = lambda p, by=0.03: tuple(float(v + rng.normal(0, by)) for v in p)  # noqa: E731
    bulk = float(rng.uniform(0.95, 1.2))
    up, side = (0.0, 0.0, 1.0), (-1, 1)
    if pose == "sitting":
        bend = rng.uniform(0.16, 0.46)  # height of the knees
        reach = math.sqrt(0.46**2 - (bend - 0.12) ** 2)
        knees = [wobble((reach, s * rng.uniform(0.1, 0.2), bend)) for s in side]
        feet = [(k[0] + math.sqrt(max(0.42**2 - (k[2] - 0.06) ** 2, 0.01)), k[1], 0.06) for k in knees]
        forward = rng.uniform(-0.08, 0.2)
        chest = (forward, 0.0, 0.58)
        elbows = [wobble((forward + 0.14, s * 0.27, 0.36)) for s in side]
        hands = [wobble((k[0] - 0.05, k[1] + 0.02, k[2] + 0.09)) for k in knees] if rng.random() < 0.6 else \
                [wobble((-0.24, s * 0.3, 0.05)) for s in side]
        balls = _body(rng, (0.0, 0.0, 0.12), chest, knees, feet, elbows, hands, (forward + 0.05, 0.0, 0.8), (0.15, 0.0, 0.02), bulk)
    else:
        arms = rng.choice(["down", "one up", "both up"], p=[0.5, 0.2, 0.3] if pose == "standing" else [0.6, 0.25, 0.15])
        raised = {"down": (False, False), "one up": (False, True), "both up": (True, True)}[str(arms)]
        step = rng.normal(0, 0.16)  # how far apart front to back the feet are
        knees = [wobble((s * step / 2 + 0.04, s * 0.1, 0.47)) for s in side]
        feet = [wobble((s * step, s * 0.11, 0.06), 0.015) for s in side]
        elbows = [wobble((0.06, s * 0.36, 1.58)) if r else wobble((-0.03, s * 0.27, 1.12)) for s, r in zip(side, raised)]
        hands = [wobble((0.1, s * 0.42, 1.84), 0.05) if r else wobble((0.08, s * 0.28, 0.86), 0.05) for s, r in zip(side, raised)]
        if pose == "lying":  # knees and elbows end up beside the body instead of above it
            knees = [(k[0], k[1] + s * abs(rng.normal(0, 0.1)), k[2]) for s, k in zip(side, knees)]
        balls = _body(rng, (0.0, 0.0, 0.92), (0.0, 0.0, 1.38), knees, feet, elbows, hands, (0.03, 0.0, 1.61), (0.15, 0.0, 0.0), bulk)
    rows = np.array([(x, y, z, r, MATERIALS.index(of)) for x, y, z, r, of in balls])
    if pose == "lying":  # tip the standing body over, onto its back or its front
        face = 1 if rng.random() < 0.6 else -1
        x, z = rows[:, 2].copy(), face * rows[:, 0] * 0.6
        rows[:, 0], rows[:, 2] = x, z
        rows[:, 2] = np.maximum(rows[:, 2] + 0.12, rows[:, 3])  # resting on the ground, not in it
    rows[:, :4] *= height / ADULT_M
    return rows


MATERIALS = ("skin", "hair", "top", "trousers", "shoes")


# --------------------------------------------------------------- rendering

def figure(rng: np.random.Generator, gsd: float, pose: str, wearing: str, light: Light = Light(),
           height: float = ADULT_M, offset: tuple[float, float] = (0.0, 0.0)) -> Figure:
    """Render one person for a map with `gsd` metres per pixel. `offset` is
    where in its pixel the middle of the body should be, from 0 to 1."""
    balls = _pose(rng, pose, height)
    turn = rng.uniform(0, 2 * math.pi)
    x, y = balls[:, 0] * math.cos(turn) - balls[:, 1] * math.sin(turn), balls[:, 0] * math.sin(turn) + balls[:, 1] * math.cos(turn)
    z, r, of = balls[:, 2], balls[:, 3], balls[:, 4].astype(int)
    down = np.array((math.cos(math.radians(light.shadow_deg)), math.sin(math.radians(light.shadow_deg))))
    long = 1 / math.tan(math.radians(light.height_deg))  # shadow length for every metre of height
    tilt = rng.uniform(0, 0.35) * np.array((math.cos(a := rng.uniform(0, 2 * math.pi)), math.sin(a)))  # a person is rarely right under the lens
    sx, sy = x + z * long * down[0], y + z * long * down[1]  # where each ball's shadow lands
    x, y = x + z * tilt[0], y + z * tilt[1]
    middle = ((x - r).min() + (x + r).max()) / 2, ((y - r).min() + (y + r).max()) / 2
    x, sx, y, sy = x - middle[0], sx - middle[0], y - middle[1], sy - middle[1]

    k = max(1, math.ceil(gsd / FINE_M))
    fine = gsd / k
    soft = 0.45  # metres the softest shading reaches
    stretch = r / math.sin(math.radians(light.height_deg))
    reach_x = max(np.abs(x).max() + r.max(), (np.abs(sx) + stretch).max() if light.sun else 0) + soft
    reach_y = max(np.abs(y).max() + r.max(), (np.abs(sy) + stretch).max() if light.sun else 0) + soft
    left, top = math.floor(-reach_x / gsd), math.floor(-reach_y / gsd)
    wide, high = math.ceil(reach_x / gsd) + 1 - left, math.ceil(reach_y / gsd) + 1 - top
    gx = (np.arange(wide * k) + 0.5) * fine + (left - offset[0]) * gsd  # ground position of every fine pixel
    gy = (np.arange(high * k) + 0.5) * fine + (top - offset[1]) * gsd

    surface = np.full((high * k, wide * k), -1.0)  # height of the body above the ground, -1 beside it
    made_of = np.zeros(surface.shape, int)
    normal = np.zeros((*surface.shape, 3))
    shadow = np.zeros(surface.shape, bool)

    def window(cx: float, cy: float, reach: float) -> tuple[slice, slice]:
        return (slice(*np.searchsorted(gy, (cy - reach, cy + reach))), slice(*np.searchsorted(gx, (cx - reach, cx + reach))))

    for i in range(len(r)):
        part = window(x[i], y[i], r[i])
        dx, dy = gx[part[1]][None, :] - x[i], gy[part[0]][:, None] - y[i]
        bulge = np.sqrt(np.maximum(r[i] ** 2 - dx**2 - dy**2, 0))
        seen = (bulge > 0) & (z[i] + bulge > surface[part])
        surface[part] = np.where(seen, z[i] + bulge, surface[part])
        made_of[part] = np.where(seen, of[i], made_of[part])
        normal[part] = np.where(seen[..., None], np.stack([dx + 0 * dy, dy + 0 * dx, bulge], -1) / r[i], normal[part])
        if light.sun:
            part = window(sx[i], sy[i], stretch[i])
            dx, dy = gx[part[1]][None, :] - sx[i], gy[part[0]][:, None] - sy[i]
            along, across = dx * down[0] + dy * down[1], -dx * down[1] + dy * down[0]
            shadow[part] |= (along / stretch[i]) ** 2 + (across / r[i]) ** 2 < 1
    body = surface >= 0

    # light from the whole sky: less where something taller is close by
    blurred = _blur(np.maximum(surface, 0), 0.07 / fine)
    crowded = np.clip((blurred - np.maximum(surface, 0)) * 1.6, 0, 0.45)
    lit = (0.62 + 0.38 * normal[..., 2]) * (1 - crowded)
    if light.sun:
        to_sun = np.array((*(-down * math.cos(math.radians(light.height_deg))), math.sin(math.radians(light.height_deg))))
        facing = np.clip(normal @ to_sun, 0, None) * ~_self_shadow(surface, -down, math.tan(math.radians(light.height_deg)), fine)
        lit = lit * (1 - 0.58 * light.sun) + 0.95 * light.sun * facing
    else:
        lit = lit * 1.1
    colours = np.array([SKIN[rng.integers(len(SKIN))], HAIR[rng.integers(len(HAIR))], WEARING[wearing],
                        TROUSERS[rng.integers(len(TROUSERS))], SHOES[rng.integers(len(SHOES))]], float)
    folds = Image.fromarray(rng.normal(0, 1, (high, wide)).astype(np.float32)).resize((wide * k, high * k), Image.Resampling.BICUBIC)
    rgb = colours[made_of] * (lit * (1 + 0.07 * np.asarray(folds)))[..., None]

    # the ground loses a little sky light near the body, most where the body touches it
    dim = np.ones(surface.shape)
    for low, upper in ((0, 0.25), (0.25, 0.7), (0.7, 2.5)):
        slab = body & (surface > low)
        near = (low + min(upper, 1.5)) / 2
        dim *= 1 - (0.5 / (1 + 2 * near)) * _blur(slab.astype(float), (0.05 + 0.16 * near) / fine)
    lens = light.blur * k
    dark = _blur(shadow.astype(float), max(0.012 / fine, lens))[..., None] * light.sun
    shade = dim[..., None] * (1 - dark * np.array((0.8, 0.77, 0.7)))  # sky light in a shadow is a little blue

    cover = _blur(body.astype(float), lens)[..., None]
    colour = np.stack([_blur(rgb[..., c] * body, lens) for c in range(3)], -1)
    shrink = lambda a: a.reshape(high, k, wide, k, -1).mean((1, 3))  # noqa: E731
    rows, columns = np.nonzero(body)
    return Figure(left, top, shrink(colour) + rng.normal(0, 2.0, (high, wide, 1)) * shrink(cover), shrink(cover), shrink(shade),
                  float(gx[columns.max()] - gx[columns.min()]) + fine, float(gy[rows.max()] - gy[rows.min()]) + fine)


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
