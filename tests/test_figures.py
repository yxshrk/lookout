"""Rendered people: the right size, colour and shadow, and no trace outside the figure."""

import numpy as np
import pytest

from lookout.simulator.body import ADULT_M, POSES, WEARING, posed_body
from lookout.simulator.figures import Light, figure

CLOUDY, SUNNY = Light(sun=0), Light(shadow_deg=0, height_deg=45)


def lay(body, size=240, tone=170.0):
    """The figure in the middle of plain ground."""
    ground = np.full((size, size, 3), tone)
    top, left = size // 2 + body.top, size // 2 + body.left
    h, w = body.cover.shape[:2]
    assert top >= 0 and left >= 0 and top + h <= size and left + w <= size
    ground[top : top + h, left : left + w] = body.over(ground[top : top + h, left : left + w])
    return ground


@pytest.mark.parametrize(
    "pose, shortest, longest", [("lying", 1.5, 2.5), ("sitting", 0.5, 1.5), ("standing", 0.4, 1.5)]
)
def test_people_are_people_sized_whatever_the_map_scale(pose, shortest, longest):
    for seed in range(6):
        sizes = []
        for gsd in (0.02, 0.05):
            body = figure(np.random.default_rng(seed), gsd, pose, "red", CLOUDY)
            assert shortest < np.hypot(body.w, body.h) < 1.2 * longest
            rows, columns = np.nonzero(body.cover[..., 0] > 0.5)
            assert (np.ptp(columns) + 1) * gsd == pytest.approx(body.w, abs=0.15 + 2 * gsd)
            sizes.append((body.w, body.h))
        assert sizes[0] == pytest.approx(sizes[1], abs=0.06)


def test_a_child_is_smaller_than_an_adult():
    adult, child = (figure(np.random.default_rng(3), 0.02, "lying", "blue", CLOUDY, height=h) for h in (ADULT_M, 1.2))
    assert np.hypot(child.w, child.h) == pytest.approx(np.hypot(adult.w, adult.h) * 1.2 / ADULT_M, rel=0.03)


@pytest.mark.parametrize("wearing", WEARING)
def test_clothes_have_the_colour_asked_for(wearing):
    """A shirt is a large part of somebody lying down, so its colour is easy to find in the picture."""
    body = figure(np.random.default_rng(1), 0.02, "lying", wearing, CLOUDY)
    solid = (body.colour / np.maximum(body.cover, 1e-6))[body.cover[..., 0] > 0.95]
    tint = solid / solid.sum(1, keepdims=True)
    cloth = np.array(WEARING[wearing]) / sum(WEARING[wearing])
    assert (np.abs(tint - cloth).max(1) < 0.04).mean() > 0.2


def test_the_sun_throws_a_shadow_the_right_way_and_clouds_do_not():
    sunny, cloudy = (lay(figure(np.random.default_rng(5), 0.02, "standing", "red", light)) for light in (SUNNY, CLOUDY))
    middle, far = slice(110, 130), 120 + round(1.2 / 0.02)  # 1.2 m to the right of somebody 1.7 m tall
    assert sunny[middle, far].min() < 90
    assert cloudy[middle, far].min() > 150 and sunny[middle, 240 - far].min() > 150


def test_the_ground_is_untouched_at_the_figures_edges():
    """Otherwise every person would stand in a faint square."""
    for pose in POSES:
        body = figure(np.random.default_rng(2), 0.035, pose, "white", SUNNY)
        for edge in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]):
            assert body.cover[edge].max() < 0.01 and body.shade[edge].min() > 0.95


def test_the_same_seed_gives_the_same_person():
    a, b = (figure(np.random.default_rng(9), 0.036, "sitting", "green", CLOUDY) for _ in range(2))
    assert np.array_equal(a.colour, b.colour) and (a.left, a.top, a.w, a.h) == (b.left, b.top, b.w, b.h)


def test_in_water_only_what_is_above_it_shows():
    dry, waist, chest = (
        figure(np.random.default_rng(4), 0.02, "standing", "red", CLOUDY, water=w) for w in (0, 1.0, 1.3)
    )
    assert chest.cover.sum() < waist.cover.sum() < dry.cover.sum()
    with pytest.raises(ValueError):
        figure(np.random.default_rng(4), 0.02, "sitting", "red", CLOUDY, water=1.2)


def test_the_water_round_a_wader_is_a_little_lighter():
    still = lay(figure(np.random.default_rng(4), 0.02, "standing", "black", CLOUDY, water=1.0), tone=100.0)
    assert ((still > 104).all(2) & (still < 135).all(2)).sum() > 10  # the skin of the face and hands is lighter still


def test_a_colour_can_be_given_as_red_green_and_blue():
    body = figure(np.random.default_rng(1), 0.02, "lying-back", (90, 60, 40), CLOUDY)
    solid = (body.colour / np.maximum(body.cover, 1e-6))[body.cover[..., 0] > 0.95]
    tint = solid / solid.sum(1, keepdims=True)
    assert (np.abs(tint - np.array((90, 60, 40)) / 190).max(1) < 0.04).mean() > 0.2


@pytest.mark.parametrize("pose, highest", [("lying", 0.6), ("lying-back", 0.45)])
def test_somebody_lying_stays_close_to_the_ground(pose, highest):
    for seed in range(8):
        balls = posed_body(np.random.default_rng(seed), pose, ADULT_M)
        assert (balls[:, 2] - balls[:, 3]).min() == pytest.approx(0, abs=0.13) and (
            balls[:, 2] + balls[:, 3]
        ).max() < highest


def test_under_a_hazy_sky_a_shadow_is_dark_at_the_body_and_fades():
    """With the light spread over the sky round the sun, the ground just past the feet is in most of the shadows, and
    the ground where the head's shadow would fall under a clear sun in only a few."""
    clear, hazy = (
        lay(
            figure(np.random.default_rng(5), 0.02, "standing", "red", Light(shadow_deg=0, height_deg=45, spread=s)), 900
        )
        for s in (0, 30)
    )
    middle, near, far = slice(445, 455), 450 + round(0.4 / 0.02), 450 + round(1.4 / 0.02)
    assert hazy[middle, near].mean() < 120 and clear[middle, far].mean() < hazy[middle, far].mean() - 25
