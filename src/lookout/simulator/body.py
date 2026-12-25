"""The shape of a person: a small 3D body in clothes, in one of a few poses, made of balls close together along every
limb. figures.py draws it as a drone sees it from above."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

POSES = ("lying", "sitting", "standing")  # the ones to choose from at random; missions also name these two:
# "lying-back", which is flat on the back, and "standing-still", with the arms down ("standing" may wave)
WEARING = {
    "red": (196, 38, 40),
    "orange": (236, 118, 30),
    "yellow": (238, 212, 55),
    "blue": (40, 78, 178),
    "white": (232, 232, 228),
    "black": (34, 34, 40),
    "green": (72, 110, 58),
    "brown": (110, 78, 52),
}
# jeans, black, khaki, grey, pale jeans
TROUSERS = ((42, 52, 78), (30, 30, 36), (120, 104, 78), (78, 80, 86), (62, 84, 124))
HAIR = ((28, 22, 20), (28, 22, 20), (58, 38, 24), (122, 88, 52), (150, 148, 144))
SKIN = ((226, 184, 152), (192, 142, 106), (128, 88, 62), (88, 60, 44))
SHOES = ((36, 34, 36), (214, 212, 206), (92, 74, 58))
MATERIALS = ("skin", "hair", "top", "trousers", "shoes")
ADULT_M = 1.72
SIDES = (-1, 1)  # left and right

Point = tuple[float, float, float]  # metres: forwards, to the side, up
Ball = tuple[float, float, float, float, str]  # a point, a radius, and one of MATERIALS


@dataclass(frozen=True)
class Joints:
    """Where the joints of a body are. Left and right come as pairs, left first."""

    hips: Point
    chest: Point
    knees: list[Point]
    feet: list[Point]
    elbows: list[Point]
    hands: list[Point]
    head: Point
    toes: Point = (0.15, 0.0, 0.0)  # from the foot


def posed_body(rng: np.random.Generator, pose: str, height: float) -> np.ndarray:
    """The balls of a posed body: (n, 5) with x, y, z, radius and an index into MATERIALS."""
    bulk = float(rng.uniform(0.95, 1.2))
    if pose == "sitting":
        joints = _sitting(rng)
    elif pose == "lying":
        joints = _curled_up(rng)
    else:
        joints = _upright(rng, waving=pose == "standing", flat=pose == "lying-back")
    balls = np.array([(x, y, z, r, MATERIALS.index(of)) for x, y, z, r, of in _dressed(rng, joints, bulk)])
    if pose == "lying":  # turn the curled body onto one side: its front faces along the ground
        flip = 1 if rng.random() < 0.5 else -1
        x, y, z = balls[:, 2].copy(), balls[:, 0].copy(), flip * balls[:, 1]
        balls[:, 0], balls[:, 1], balls[:, 2] = x, y, z - (z - balls[:, 3]).min()
    elif pose == "lying-back":  # tip the straight body onto its back
        x, z = balls[:, 2].copy(), balls[:, 0] * 0.6
        balls[:, 0], balls[:, 2] = x, np.maximum(z + 0.12, balls[:, 3])
    balls[:, :4] *= height / ADULT_M
    return balls


# ------------------------------------------------------------------- poses


def _about(rng: np.random.Generator, point: Point, by: float = 0.03) -> Point:
    """Close to this point, because no two people hold a pose the same way."""
    return tuple(float(v + rng.normal(0, by)) for v in point)


def _sitting(rng: np.random.Generator) -> Joints:
    bend = rng.uniform(0.16, 0.46)  # height of the knees
    reach = math.sqrt(0.46**2 - (bend - 0.12) ** 2)
    knees = [_about(rng, (reach, s * rng.uniform(0.1, 0.2), bend)) for s in SIDES]
    feet = [(k[0] + math.sqrt(max(0.42**2 - (k[2] - 0.06) ** 2, 0.01)), k[1], 0.06) for k in knees]
    forward = rng.uniform(-0.08, 0.2)
    elbows = [_about(rng, (forward + 0.14, s * 0.27, 0.36)) for s in SIDES]
    if rng.random() < 0.6:  # hands on the knees, or on the ground behind
        hands = [_about(rng, (k[0] - 0.05, k[1] + 0.02, k[2] + 0.09)) for k in knees]
    else:
        hands = [_about(rng, (-0.24, s * 0.3, 0.05)) for s in SIDES]
    head, toes = (forward + 0.05, 0.0, 0.8), (0.15, 0.0, 0.02)
    return Joints((0.0, 0.0, 0.12), (forward, 0.0, 0.58), knees, feet, elbows, hands, head, toes)


def _curled_up(rng: np.random.Generator) -> Joints:
    """On the side with the knees drawn up and the arms in front: how a hurt or worn-out person often lies. The joints
    are those of the same body stood upright."""
    hip_bend, knee_bend = rng.uniform(40, 95), rng.uniform(50, 110)
    knees, feet = [], []
    for s in SIDES:
        a = math.radians(hip_bend + rng.uniform(-10, 25))
        b = a - math.radians(knee_bend + rng.uniform(-10, 10))
        knee = (0.45 * math.sin(a), s * 0.075, 0.92 - 0.45 * math.cos(a))
        knees.append(_about(rng, knee, 0.02))
        feet.append(_about(rng, (knee[0] + 0.42 * math.sin(b), knee[1], knee[2] - 0.42 * math.cos(b)), 0.02))
    tuck = rng.uniform(0, 0.12)  # how far the back curls forward
    elbows, hands = [], []
    for s in SIDES:
        in_front = rng.random() < 0.7
        elbows.append(_about(rng, (0.2, s * 0.14, 1.18) if in_front else (0.0, s * 0.22, 1.12)))
    for x, y, z in elbows:
        hands.append(_about(rng, (x + 0.12, y * 0.6, z + 0.22) if x > 0.1 else (0.12, y * 0.8, 0.88), 0.04))
    return Joints((0.0, 0.0, 0.92), (tuck, 0.0, 1.38), knees, feet, elbows, hands, (tuck + 0.07, 0.0, 1.6))


def _upright(rng: np.random.Generator, waving: bool, flat: bool) -> Joints:
    """Standing, perhaps waving, or flat on the back, which is the same body tipped over later."""
    arms = rng.choice(["down", "one up", "both up"], p=[0.5, 0.2, 0.3]) if waving else "down"
    raised = {"down": (False, False), "one up": (False, True), "both up": (True, True)}[str(arms)]
    step = rng.normal(0, 0.16)  # how far apart front to back the feet are
    knees = [_about(rng, (s * step / 2 + 0.04, s * 0.1, 0.47)) for s in SIDES]
    feet = [_about(rng, (s * step, s * 0.11, 0.06), 0.015) for s in SIDES]
    elbows = [_about(rng, (0.06, s * 0.36, 1.58) if up else (-0.03, s * 0.27, 1.12)) for s, up in zip(SIDES, raised)]
    hands = [_about(rng, (0.1, s * 0.42, 1.84) if up else (0.08, s * 0.28, 0.86), 0.05) for s, up in zip(SIDES, raised)]
    if flat:  # arms by the body, legs a little apart
        hands = [_about(rng, (0.0, s * 0.31, 0.86), 0.04) for s in SIDES]
        feet = [_about(rng, (0.0, s * rng.uniform(0.1, 0.2), 0.06), 0.02) for s in SIDES]
    return Joints((0.0, 0.0, 0.92), (0.0, 0.0, 1.38), knees, feet, elbows, hands, (0.03, 0.0, 1.61))


# ----------------------------------------------------------------- clothes


def _dressed(rng: np.random.Generator, j: Joints, bulk: float) -> list[Ball]:
    """A dressed body around these joints. `bulk`: how heavily built."""
    sleeves, shorts = rng.random() < 0.5, rng.random() < 0.3
    balls = []
    for side, knee, foot, elbow, hand in zip(SIDES, j.knees, j.feet, j.elbows, j.hands):
        hip = (j.hips[0], j.hips[1] + 0.085 * side, j.hips[2])
        shoulder = (j.chest[0], j.chest[1] + 0.175 * side, j.chest[2])
        balls += _limb((hip, 0.092 * bulk), (knee, 0.064 * bulk), of="trousers")
        balls += _limb((knee, 0.06 * bulk), (foot, 0.045), of="skin" if shorts else "trousers")
        balls += _limb((foot, 0.05), (tuple(f + t for f, t in zip(foot, j.toes)), 0.045), of="shoes")
        balls += _limb((shoulder, 0.066 * bulk), (elbow, 0.05 * bulk), of="top")
        balls += _limb((elbow, 0.046 * bulk), (hand, 0.034), of="top" if sleeves else "skin")
        balls += _limb((hand, 0.042), (hand, 0.042), of="skin")
        waist, rib = ((p[0], p[1] + 0.07 * side, p[2]) for p in (j.hips, j.chest))
        balls += _limb((waist, 0.112 * bulk), (rib, 0.118 * bulk), of="top")
    balls += _limb(
        ((j.hips[0], j.hips[1] - 0.07, j.hips[2]), 0.116 * bulk),
        ((j.hips[0], j.hips[1] + 0.07, j.hips[2]), 0.116 * bulk),
        of="trousers",
    )
    balls += _limb(
        ((j.chest[0], j.chest[1] - 0.16, j.chest[2]), 0.078 * bulk),
        ((j.chest[0], j.chest[1] + 0.16, j.chest[2]), 0.078 * bulk),
        of="top",
    )
    balls += _limb((j.hips, 0.12 * bulk), (j.chest, 0.126 * bulk), of="top")
    balls += _limb((j.chest, 0.06), (j.head, 0.06), of="skin")
    up = np.subtract(j.head, j.chest) / max(math.dist(j.head, j.chest), 1e-6)  # out through the top of the head
    front = np.array((1.0, 0, 0)) - up * up[0]  # where the face points
    front = front / max(float(np.linalg.norm(front)), 1e-6)

    def at(forwards: float, upwards: float) -> Point:
        return tuple(float(v) for v in np.array(j.head) + front * forwards + up * upwards)

    balls += _limb((at(0.02, -0.02), 0.088), (at(0.03, 0.02), 0.09), of="skin")
    balls += _limb((at(-0.03, -0.03), 0.096), (at(-0.012, 0.045), 0.098), of="hair")
    return balls


def _limb(*joints: tuple[Point, float], of: str) -> list[Ball]:
    """Balls close together along a line of joints, each (point, radius)."""
    balls = []
    for (a, ra), (b, rb) in zip(joints, joints[1:]):
        n = max(2, math.ceil(math.dist(a, b) / (0.25 * min(ra, rb))))
        for t in np.linspace(0, 1, n):
            balls.append((*(float(p + (q - p) * t) for p, q in zip(a, b)), float(ra + (rb - ra) * t), of))
    return balls
