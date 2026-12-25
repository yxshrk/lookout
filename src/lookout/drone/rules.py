"""The limits people set before take-off. A map's file can override them, since each map has its own camera."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    """Set by people before take-off. Nothing in the air can change them, the agent included."""

    search_altitudes_m: tuple[float, ...] = (30.0, 40.0, 50.0)  # for finding people; the maths picks one per visit
    wide_altitude_m: float = 100.0  # for long hops and wide photos
    cruise_over_m: float = 150.0  # hops longer than this are flown at the wide altitude
    ignore_below: float = 0.5  # detector scores under this are dropped
    sure_above: float = 0.7  # scores over this are reported without a closer look
    look_altitudes_m: tuple[float, ...] = (25.0, 17.0)  # closer looks, lower each time, until one settles it
    look_shift_m: float = 2.5  # each further look is taken from a little to the side
    confirm_above: float = 0.6  # average score of the closer looks
    reject_below: float = 0.4
    same_place_m: float = 3.0  # a box this close to a lead from an earlier photo is the same person seen again
    # boxes in one photo at least this far apart are two people; closer ones are often one, boxed twice
    apart_m: float = 1.5
    tick_s: float = 1.0  # longest stretch of flying in one step
    spare_s: float = 1.0  # kept on top of the reserve, so rounding never trips the simulator's own limit
