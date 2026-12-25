"""Watch a mission in the browser: `lookout watch`.

The server runs one flight at a time and streams everything that happens as a
list of timed events. The page draws from that list alone, so a live mission
and a replay look the same. People on the ground can send in a report or call
the drone back while it flies.

It only listens on this computer.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .. import models
from ..flight import Flight
from ..missions.scenarios import available, load
from ..paths import RUNS
from ..pictures import COLOURS, shrunk

WEB = Path(__file__).parent / "page"
RATES = (1, 2, 4, 8)


class Station:
    """The web side: which mission is loaded, which flight is running."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.flight: Flight | None = None
        self.task: asyncio.Task | None = None
        self._starting = asyncio.Lock()
        self._maps: dict[str, bytes] = {}  # pictures of the ground for the mission that is loaded

    async def page(self, request: Request) -> Response:
        name = request.path_params.get("file") or "index.html"
        path = WEB / name
        if name not in {p.name for p in WEB.iterdir()}:
            return JSONResponse({"error": "no such file"}, 404)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    async def choices(self, request: Request) -> Response:
        def look() -> dict:
            return {
                role: {
                    name: {"label": entry["label"], "problem": models.problem(entry)} for name, entry in entries.items()
                }
                for role, entries in models.read().items()
            }

        return JSONResponse(
            {
                "missions": available(),
                "models": await asyncio.to_thread(look),
                "rates": RATES,
                "colours": COLOURS,
                "flying": bool(self.flight and not self.flight.over),
                "ready": self.flight is not None,
            }
        )

    async def start(self, request: Request) -> Response:
        wanted = await body(request)
        offered = models.read()
        if (
            wanted is None
            or wanted.get("mission") not in available()
            or wanted.get("rate") not in RATES
            or any(wanted.get(role) not in offered[role] for role in models.ROLES)
        ):
            return JSONResponse({"error": "choose a mission, the four models and a speed"}, 400)
        chosen = {role: offered[role][wanted[role]] for role in models.ROLES}
        for entry in chosen.values():
            if why := await asyncio.to_thread(models.problem, entry):
                return JSONResponse({"error": f"{entry['label']}: {why}"}, 409)
        async with self._starting:
            if self.task and not self.task.done():
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)
            if self.flight:
                self.flight.end()
            scenario = await asyncio.to_thread(load, wanted["mission"])
            self.flight = await asyncio.to_thread(Flight, scenario, chosen, wanted["rate"])
            self._maps = {}
            self.task = asyncio.create_task(self._fly(self.flight))
        return JSONResponse({"ok": True})

    async def _fly(self, flight: Flight) -> None:
        await flight.run()
        folder = self.out / f"{time.strftime('%Y%m%d-%H%M%S')}-{flight.scenario.name}"
        await asyncio.to_thread(flight.save, folder)

    async def events(self, request: Request) -> Response:
        if not self.flight:
            return JSONResponse({"error": "no mission yet"}, 404)
        return StreamingResponse(
            stream(self.flight), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    async def ground(self, request: Request) -> Response:
        """The map from the drone's own pictures, or the satellite picture of the same ground."""
        which = request.path_params["which"]
        if not self.flight:
            return JSONResponse({"error": "no mission yet"}, 404)
        image = {"map": self.flight.scenario.scene.image, "satellite": self.flight.scenario.satellite}.get(which)
        if image is None:
            return JSONResponse({"error": "no such map"}, 404)
        if which not in self._maps:
            self._maps[which] = await asyncio.to_thread(shrunk, image)
        return Response(self._maps[which], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def photo(self, request: Request) -> Response:
        name = request.path_params["name"]
        data = self.flight and self.flight.photos.get(name)
        return (
            Response(
                data,
                media_type="image/png" if name.endswith("png") else "image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
            if data
            else JSONResponse({"error": "no such photo"}, 404)
        )

    async def act(self, request: Request) -> Response:
        """Things people on the ground can do during a flight."""
        wanted = await body(request)
        if not self.flight or self.flight.over or wanted is None:
            return JSONResponse({"error": "no drone is flying"}, 409)
        what = request.path_params["what"]
        if what == "report":
            text = " ".join(str(wanted.get("text", "")).split())[:400]  # on one line, as the keyword rules read it
            if not text:
                return JSONResponse({"error": "the report is empty"}, 400)
            rescued = None
            if "rescued" in wanted:
                who, how_many = str(wanted["rescued"]).strip(), wanted.get("how_many")
                missing = self.flight.missing()
                if who not in missing or type(how_many) is not int or not 1 <= how_many <= missing[who]:
                    return JSONResponse(
                        {"error": "choose somebody who is still missing, and how many of them were rescued"}, 400
                    )
                rescued = who, how_many
            self.flight.report(text, rescued)
        elif what == "recall":
            self.flight.recall()
        elif what == "rate" and wanted.get("rate") in RATES:
            self.flight.set_rate(wanted["rate"])
        else:
            return JSONResponse({"error": "unknown request"}, 400)
        return JSONResponse({"ok": True})


async def stream(flight: Flight) -> AsyncIterator[str]:
    """A flight's events, in the form a browser follows."""
    async for event in flight.follow():
        yield ": still here\n\n" if event is None else f"data: {json.dumps(event)}\n\n"
    yield "event: over\ndata: {}\n\n"


async def body(request: Request) -> dict | None:
    """The JSON object sent, or None. Insisting on JSON also stops other websites from sending orders here."""
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return None
    try:
        data = await request.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def build_app(out: Path = RUNS / "missions") -> Starlette:
    station = Station(out)
    app = Starlette(
        routes=[
            Route("/api/choices", station.choices),
            Route("/api/start", station.start, methods=["POST"]),
            Route("/api/events", station.events),
            Route("/api/ground/{which}.jpg", station.ground),
            Route("/api/photos/{name}", station.photo),
            Route("/api/{what}", station.act, methods=["POST"]),
            Route("/", station.page),
            Route("/{file}", station.page),
        ],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
    )
    app.state.station = station
    return app


def serve(port: int = 8765) -> None:
    import uvicorn

    print(f"Lookout is at http://127.0.0.1:{port}")
    uvicorn.run(build_app(), host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1)
