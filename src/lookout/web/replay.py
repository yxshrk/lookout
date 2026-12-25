"""Recorded flights as a page of plain files, for anyone to open: no server, no model, no key, no map to download.

It is the live page itself. A few lines of script (`SHIM`) stand in for the server: they hand the page the recorded
events, and point it to the photos kept beside them. Everything loads through script and image tags, so the page also
works when it is opened from disk.
"""

from __future__ import annotations

import io
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..missions import scenarios
from ..missions.scenarios import MISSIONS
from ..pictures import COLOURS, shrunk
from .live import WEB

SPEEDS = (1, 2, 4, 8)
PHOTO_QUALITY = 55  # about a third of the size, and the page draws its boxes on top


@dataclass(frozen=True)
class Recording:
    name: str  # of its folder on the page
    title: str
    events: Path  # a folder with events.json and the photos, as `Flight.save` leaves it
    mission: str  # the mission that was flown, by the name of its file
    note: str  # what happens in this flight, in a sentence or two
    moments: tuple[tuple[int, str], ...] = ()  # (second, what to see there), to jump to


SHIM = """\
"use strict";
// Stands in for the server of the live page: see replay.py.
const recordings = %(recordings)s;
window.replay = {photos: "", ground: "ground"};
const pick = name => { replay.now = recordings.find(r => r.name === name); replay.photos = `flights/${name}`; };
pick(recordings[0].name);

const loaded = {};
window.recorded = (name, events) => { loaded[name] = events; };
window.fetch = async (what, options) => {
  if (what === "api/start") pick(JSON.parse(options.body).mission);
  const none = {none: {label: "", problem: null}};
  return new Response(JSON.stringify(what !== "api/choices" ? {ok: true} : {
    missions: Object.fromEntries(recordings.map(r => [r.name, r.title])), models: {commander: none, high: none, low: none, judge: none},
    rates: %(speeds)s, colours: %(colours)s, flying: false, ready: true}));
};
window.EventSource = class {
  constructor() {
    const {name} = replay.now;
    this.over = [];
    const give = () => {
      if (this.closed) return;
      this.onopen();
      for (const e of loaded[name]) this.onmessage({data: JSON.stringify(e)});
      for (const f of this.over) f();
      tell();
    };
    if (loaded[name]) return void setTimeout(give);
    const script = document.createElement("script");
    script.src = `flights/${name}/events.js`; script.onload = give;
    document.head.append(script);
  }
  addEventListener(kind, f) { this.over.push(f); }
  close() { this.closed = true; }
};

function tell() {
  const {note, moments} = replay.now, jump = ([t, text]) => {
    const li = document.createElement("li"), b = document.createElement("button");
    b.type = "button"; b.textContent = clock(t); b.onclick = () => { follow = false; now = t; setPlaying(true); };
    li.append(b, ` ${text}`);
    return li;
  };
  document.getElementById("what").textContent = note;
  document.getElementById("moments").replaceChildren(...moments.map(jump));
}
document.getElementById("mission").addEventListener("change", () => document.getElementById("setup").requestSubmit());
"""  # noqa: E501 - JavaScript, with its lines as they go to the browser

STYLE = """\
<style>
  #models, #launch { display: none; }
  #mission { max-width: none; width: auto; }
  #about { padding: 0 14px 12px; max-width: 80rem; }
  #about p { margin: .5rem 0; }
  #moments { list-style: none; margin: .5rem 0 0; padding: 0; display: flex; flex-wrap: wrap; gap: .4rem 1.25rem; }
  #moments button { padding: .1rem .5rem; margin-right: .25rem; }
</style>
</head>"""


def build(recordings: list[Recording], intro: str, out: Path, folder: Path = MISSIONS) -> None:
    """Write the page into `out`. All flights must be over the same map. `intro` is a line of HTML."""
    out.mkdir(parents=True, exist_ok=True)
    page = (WEB / "index.html").read_text()
    for old, new in (
        ("</head>", STYLE),
        ("<label>Mission <", "<label>Flight <"),
        (
            "</header>",
            f'</header>\n<section id="about"><p>{intro}</p><p id="what"></p><ul id="moments"></ul></section>',
        ),
        ('<script src="story.js">', '<script src="replay.js"></script>\n<script src="story.js">'),
    ):
        if page.count(old) != 1:
            raise ValueError(f"index.html has changed: {old!r} is there {page.count(old)} times")
        page = page.replace(old, new)
    (out / "index.html").write_text(page)
    for path in WEB.iterdir():
        if path.suffix in (".js", ".css"):
            shutil.copy(path, out / path.name)
    (out / "replay.js").write_text(
        SHIM
        % {
            "recordings": json.dumps(
                [{"name": r.name, "title": r.title, "note": r.note, "moments": r.moments} for r in recordings]
            ),
            "speeds": json.dumps(SPEEDS),
            "colours": json.dumps(COLOURS),
        }
    )

    scenario = scenarios.load(recordings[0].mission, folder)
    (out / "ground").mkdir(exist_ok=True)
    (out / "ground/map.jpg").write_bytes(shrunk(scenario.scene.image))
    if scenario.satellite is not None:
        (out / "ground/satellite.jpg").write_bytes(shrunk(scenario.satellite))
    for r in recordings:
        to = out / "flights" / r.name
        to.mkdir(parents=True, exist_ok=True)
        events = json.loads((r.events / "events.json").read_text())
        (to / "events.js").write_text(f"recorded({json.dumps(r.name)}, {json.dumps(events)});\n")
        for photo in r.events.glob("*.jpg"):
            small = io.BytesIO()
            Image.open(photo).save(small, "JPEG", quality=PHOTO_QUALITY, optimize=True)
            (to / photo.name).write_bytes(small.getvalue())
        for cover in r.events.glob("*.png"):
            shutil.copy(cover, to / cover.name)
