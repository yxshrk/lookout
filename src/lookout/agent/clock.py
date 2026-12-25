"""The mission clock: how fast a flight runs, and when it has to run no faster than real life."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable


class Clock:
    """While somebody is working something out, the clock never runs faster than real time, so a slow answer costs the
    drone exactly as many seconds as it would for real."""

    def __init__(self, rate: float, somebody_thinks: Callable[[], bool]) -> None:
        """`rate` is how many times faster than real life the flight runs; it may be without limit."""
        self.rate, self._somebody_thinks = rate, somebody_thinks
        self._owed = 0.0  # flight seconds the real clock is ahead by, to be taken off the next waits
        self._changed = asyncio.Event()

    def set_rate(self, rate: float) -> None:
        self.rate = rate
        self.wake()

    def wake(self) -> None:
        """Something has changed that whoever is waiting has to look at."""
        self._changed.set()
        self._changed = asyncio.Event()

    async def wait(self, seconds: float) -> None:
        """Wait for the next change, but no longer than this many real seconds."""
        try:
            await asyncio.wait_for(self._changed.wait(), seconds)
        except TimeoutError:
            pass

    async def wait_a_little(self) -> None:
        """Let the flight go on for a moment, for somebody who waits for it to get somewhere."""
        await (asyncio.sleep(0) if math.isinf(self.rate) else self.wait(0.05))

    async def let_pass(self, seconds: float, spent: float = 0.0) -> None:
        """Let this much flight time go by. `spent` is how long working it out took, which counts towards it. A step
        that took longer than the flight time it covered is paid back by the next ones, so while a model thinks the
        drone's clock keeps up with the real one: its thinking costs the battery exactly what it would for real."""
        rate = self._rate_now()
        if math.isinf(rate):
            self._owed = 0.0
        else:
            seconds -= spent * rate + self._owed
            self._owed = max(0.0, -seconds)
        now = asyncio.get_running_loop().time
        while seconds > 1e-9 and not math.isinf(rate := self._rate_now()):
            started = now()
            await self.wait(seconds / rate)
            seconds -= (now() - started) * rate
        await asyncio.sleep(0)

    def _rate_now(self) -> float:
        return min(self.rate, 1.0) if self._somebody_thinks() else self.rate
