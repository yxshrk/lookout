"""Watch a mission in the browser: `lookout watch`.

The server runs one flight at a time and streams everything that happens as a
list of timed events. The page draws from that list alone, so a live mission
and a replay look the same. People on the ground can send in a report or call
the drone back while it flies.

It only listens on this computer.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .. import models
from ..agent.drone_server import MissionControl
from ..agent.loop import fly_mission
from ..agent.planners import KeyReader
from ..drone.onboard import Onboard
from ..simulator.bigmap import TiledGround
from ..simulator.scenarios import Scenario, available, in_records, load
from ..simulator.scoring import score_reports
from ..simulator.sim import Drone
from ..vision.scout import CLASSES

log = logging.getLogger("lookout")
WEB = Path(__file__).parent / "page"
RATES = (1, 2, 4, 8)
MAP_PX = 2600  # width of the pictures the page draws as its map
COLOURS = {"water": (74, 144, 255), "buildings": (255, 138, 76), "trees": (63, 185, 80), "dry ground": (240, 214, 110)}


class Flight:
    """One mission and everything that has happened in it so far."""

    def __init__(self, scenario: Scenario, chosen: dict[str, dict], rate: float) -> None:
        """`chosen` holds the settings of one model for each role in models.toml."""
        self.scenario = scenario
        self.events: list[dict] = []
        self.photos: dict[str, bytes] = {}  # file name -> picture
        self.over = False
        self._drawn = ""
        self._more = asyncio.Event()
        scene = scenario.scene
        self.drone = Drone(scene, scenario.spec, scenario.camera, scenario.home, scenario.no_fly)
        self.onboard = Onboard(self.drone, models.low(chosen["low"], scene, scenario.seed), scenario.rules, self.emit,
                               models.high(chosen["high"]), missing=scenario.missing, judge=models.judge(chosen["judge"]))
        self.typed: dict[int, tuple[str, int]] = {}  # reports marked as a rescue on the page -> of whom, and how many
        self.onboard.case.confirms = self.rescued  # the ground team knows whom it has rescued
        self.planner = models.commander(chosen["commander"])
        if isinstance(self.planner, KeyReader):  # the perfect reader reads this mission's own key
            self.planner.key = scenario.key or {}
        self.control = MissionControl(self.onboard, scenario.intel(), rate, answer_s=getattr(self.planner, "answer_s", None))
        self.emit("start", code=code_version(), title=scenario.title, brief=scenario.brief, area=[scene.width_m, scene.height_m],
                  home=scenario.home, battery=scenario.spec.battery_s, reserve=self.drone.spec.reserve_s,
                  models={role: chosen[role]["label"] for role in models.ROLES}, no_fly=scenario.no_fly,
                  satellite=scenario.satellite_date if scenario.satellite is not None else None, credit=scenario.credit,
                  places=[{"name": p.name, "box": [p.x0, p.y0, p.x1, p.y1]} for p in scenario.places])
        if scenario.satellite is not None:
            self.onboard.study(scenario.satellite)
        self._draw_map()

    def emit(self, kind: str, **data) -> None:
        if kind == "photo":
            frame = self.onboard.photos[data["id"]]
            sight, best = self.onboard.map.sight, self.drone.camera.gsd(self.onboard.altitudes[0])
            data["chance"] = 0 if data["why"] == "wide" else min(sight.chance(frame.gsd) / sight.chance(best), 1)
            self.photos[f"{frame.index:03d}.jpg"] = jpeg(frame.image, 78)
            if data["why"] == "wide":
                self.photos[f"{frame.index:03d}-cover.png"] = painted(self.onboard.covers[frame.index])
        if kind in ("decision", "rescue"):  # what the search rests on from here, for the map
            box = self.onboard.choose.box
            data["search"] = [{"person": t.person, "place": t.place, "strength": t.strength, "box": box(t.place),
                               **({"part": t.part, "part_box": self.onboard.part_box(t.place, t.part)} if t.part else {})}
                              for t in self.onboard.case.targets]
            data["missing"] = [{"person": p.name, "how_many": p.how_many} for p in self.onboard.case.people if p.status == "missing"]
        self.events.append({"kind": kind, "t": round(self.drone.t, 2), **rounded(data)})
        self._more.set()
        self._more = asyncio.Event()
        if kind in ("decision", "rescue", "task", "task_done"):
            self._draw_map()

    def _draw_map(self) -> None:
        """Where the drone now expects people, as rows of 0 to 255, if that has changed."""
        grid = (np.sqrt(self.onboard.map.left()) * 255).astype(np.uint8)
        rows = base64.b64encode(grid.tobytes()).decode()
        if rows != self._drawn:
            self._drawn = rows
            self.emit("expect", columns=grid.shape[1], rows=rows)

    def report(self, text: str, rescued: tuple[str, int] | None = None) -> None:
        """Someone on the ground sends in a report, and says if it is a rescue: of whom, and how many. That needs no
        reading, so code takes it in, whoever is in command. A rescue in the mission's own reports is not marked: there
        it is the commander's job to work out who was rescued."""
        number = self.control.add_report("You", text)
        if rescued:
            self.typed[number] = rescued
            if self.onboard.case.rescue(number, *rescued):
                self.onboard.sync()
                self.emit("rescue", person=rescued[0], how_many=rescued[1], source=str(number))

    def rescued(self, report: int, person: str, how_many: int) -> bool:
        """What the ground team's records say. One typed on the page was marked with a name from the agent's own list,
        so it is about exactly that person or group, and not about another whose name holds the same words."""
        if report in self.typed:
            who, size = self.typed[report]
            return how_many <= size and person.strip().lower() == who.lower()
        return in_records(self.scenario.rescues, report, person, how_many)

    async def run(self) -> None:
        try:
            await fly_mission(self.control, self.planner, self.emit)
        except Exception as error:
            log.exception("the mission went wrong")
            if not (self.drone.landed and any(e["kind"] == "agent_lost" for e in self.events)):  # it was the flight that broke
                self.emit("crashed", why=f"{type(error).__name__}: {error}")
        try:
            self.debrief()
        except Exception:  # the flight is over either way: nobody should be left waiting for it
            log.exception("the debrief went wrong")
        self.over = True
        self._more.set()

    def debrief(self) -> None:
        """Only now, with the flight over, is the truth shown."""
        people, reports, leads = self.scenario.scene.persons, self.onboard.reports(), self.onboard.reported()
        low = [f for i, f in self.onboard.photos.items() if i not in self.onboard.covers]  # wide photos are not for people
        score = score_reports(reports, people, bystanders=self.scenario.bystanders)
        found = {person: reports[report].t for report, person in score.matches}
        nearest = [round(min(math.dist((r.x, r.y), (p.x, p.y)) for r in reports), 1) if reports else None for p in people]
        right = {report for report, _ in score.matches} | set(score.bystanders)
        self.emit("debrief", found=score.found, total=score.total, false_alarms=score.false_alarms,
                  bystanders=len(score.bystanders),
                  wrong=[lead.id for i, lead in enumerate(leads) if i not in right], photos=len(self.onboard.photos), distance=self.drone.distance_m,
                  people=[{"x": p.x, "y": p.y, "found": i in found, "at": found.get(i), "photographed": any(f.contains(p.x, p.y) for f in low),
                           "nearest_m": nearest[i],  # none if the drone reported nobody
                           "mentioned": i >= len(self.scenario.mentioned) or self.scenario.mentioned[i]}
                          for i, p in enumerate(people)],
                  reports=len(reports), safe_calls=[[c[0], c[1], c[2]] for c in self.onboard.case.safe_calls],
                  answered_by={"commander": getattr(self.planner, "answered_by", []),
                               "judge": getattr(self.onboard.judge, "answered_by", [])})

    async def stream(self):
        sent = 0
        while True:
            more = self._more
            while sent < len(self.events):
                yield f"data: {json.dumps(self.events[sent])}\n\n"
                sent += 1
            if self.over:
                yield "event: over\ndata: {}\n\n"
                return
            try:
                await asyncio.wait_for(more.wait(), 15)
            except TimeoutError:
                yield ": still here\n\n"

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "events.json").write_text(json.dumps(self.events))
        for name, data in self.photos.items():
            (folder / name).write_bytes(data)


def code_version() -> dict:
    """What this flight ran on: the commit, whether tracked files had changed since, and a fingerprint of the code and
    models.toml as they are, so two flights can be shown to have run the same."""
    import hashlib
    import subprocess

    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    files = sorted(package.rglob("*.py")) + [root / "models.toml"]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files if f.exists())).hexdigest()[:16]

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": git("rev-parse", "--short", "HEAD"), "changed": bool(git("status", "--porcelain", "--untracked-files=no")),
            "code": digest}


def rounded(value):
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return value


def jpeg(pixels, quality: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "JPEG", quality=quality)
    return out.getvalue()


def painted(classes: np.ndarray) -> bytes:
    """What the high-altitude model saw, one colour per kind of ground."""
    out = io.BytesIO()
    colours = np.zeros((256, 4), np.uint8)  # anything that is not a class stays see-through
    colours[:len(CLASSES)] = [(*COLOURS[name], 255) for name in CLASSES]
    Image.fromarray(colours[classes]).save(out, "PNG")
    return out.getvalue()


def shrunk(image: np.ndarray | TiledGround) -> bytes:
    """A whole map, small enough for the page."""
    if isinstance(image, TiledGround):
        return jpeg(image.small(MAP_PX), 85)
    height, width = image.shape[:2]
    size = min(width, MAP_PX), round(height * min(width, MAP_PX) / width)
    return jpeg(np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX, reducing_gap=2)), 85)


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
            return {role: {name: {"label": entry["label"], "problem": models.problem(entry)} for name, entry in entries.items()}
                    for role, entries in models.read().items()}
        return JSONResponse({"missions": available(), "models": await asyncio.to_thread(look), "rates": RATES, "colours": COLOURS,
                             "flying": bool(self.flight and not self.flight.over), "ready": self.flight is not None})

    async def start(self, request: Request) -> Response:
        wanted = await body(request)
        offered = models.read()
        if wanted is None or wanted.get("mission") not in available() or wanted.get("rate") not in RATES \
                or any(wanted.get(role) not in offered[role] for role in models.ROLES):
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
                self.flight.over = True
                self.flight._more.set()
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
        return StreamingResponse(self.flight.stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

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
        return Response(data, media_type="image/png" if name.endswith("png") else "image/jpeg",
                        headers={"Cache-Control": "no-store"}) if data else JSONResponse({"error": "no such photo"}, 404)

    async def act(self, request: Request) -> Response:
        """Things people on the ground can do during a flight."""
        wanted = await body(request)
        if not self.flight or self.flight.over or wanted is None:
            return JSONResponse({"error": "no drone is flying"}, 409)
        control, what = self.flight.control, request.path_params["what"]
        if what == "report":
            text = str(wanted.get("text", "")).strip()[:400]
            if not text:
                return JSONResponse({"error": "the report is empty"}, 400)
            rescued = None
            if "rescued" in wanted:
                who, how_many = str(wanted["rescued"]).strip(), wanted.get("how_many")
                named = {p.name: p.how_many for p in self.flight.onboard.case.people if p.status == "missing"}
                if who not in named or type(how_many) is not int or not 1 <= how_many <= named[who]:
                    return JSONResponse({"error": "choose somebody who is still missing, and how many of them were rescued"}, 400)
                rescued = who, how_many
            self.flight.report(text, rescued)
        elif what == "recall":
            self.flight.onboard.go_home("called back by the team")
        elif what == "rate" and wanted.get("rate") in RATES:
            control.set_rate(wanted["rate"])
        else:
            return JSONResponse({"error": "unknown request"}, 400)
        return JSONResponse({"ok": True})


async def body(request: Request) -> dict | None:
    """The JSON object sent, or None. Insisting on JSON also stops other websites from sending orders here."""
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return None
    try:
        data = await request.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def build_app(out: Path = Path("runs/missions")) -> Starlette:
    station = Station(out)
    app = Starlette(routes=[
        Route("/api/choices", station.choices), Route("/api/start", station.start, methods=["POST"]),
        Route("/api/events", station.events), Route("/api/ground/{which}.jpg", station.ground),
        Route("/api/photos/{name}", station.photo), Route("/api/{what}", station.act, methods=["POST"]),
        Route("/", station.page), Route("/{file}", station.page),
    ], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])])
    app.state.station = station
    return app


def serve(port: int = 8765) -> None:
    import uvicorn

    print(f"Lookout is at http://127.0.0.1:{port}")
    uvicorn.run(build_app(), host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1)
