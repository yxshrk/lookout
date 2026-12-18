"""Drawing a mission onto the map: where the drone flew, what it photographed,
who it found and what it got wrong."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .mission import MissionResult
from .scene import Scene

FOUND = (60, 220, 90)
MISSED = (255, 60, 60)
FALSE_ALARM = (255, 0, 255)
PATH = (255, 255, 255)
FOOTPRINT = (90, 200, 255)


def render_mission(scene: Scene, result: MissionResult, path: str | Path, max_width: int = 1600) -> Path:
    h, w = scene.image.shape[:2]
    scale = min(1.0, max_width / w)  # map pixels per scene pixel
    base = Image.fromarray(scene.image).resize((round(w * scale), round(h * scale)), Image.Resampling.BOX)
    base = base.convert("RGBA")
    m = scale / scene.gsd  # map pixels per metre

    def pt(x: float, y: float) -> tuple[float, float]:
        return x * m, y * m

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for e in result.events:
        if e["type"] == "capture":
            x0, y0 = pt(e["x"] - e["width_m"] / 2, e["y"] - e["height_m"] / 2)
            x1, y1 = pt(e["x"] + e["width_m"] / 2, e["y"] + e["height_m"] / 2)
            od.rectangle((x0, y0, x1, y1), fill=(*FOOTPRINT, 10), outline=(*FOOTPRINT, 110))
    img = Image.alpha_composite(base, overlay)
    d = ImageDraw.Draw(img)

    track = [pt(e["x"], e["y"]) for e in result.events if e["type"] in ("fly", "landed", "altitude")]
    if len(track) > 1:
        d.line(track, fill=PATH, width=2)
    hx, hy = track[0] if track else (0, 0)
    d.rectangle((hx - 6, hy - 6, hx + 6, hy + 6), fill=PATH)

    found = {pi for _, pi in result.score.matches}
    matched = {ri for ri, _ in result.score.matches}
    radius = max(10, 4 * m)
    for i, p in enumerate(scene.persons):
        x, y = pt(p.x, p.y)
        d.ellipse((x - radius, y - radius, x + radius, y + radius),
                  outline=FOUND if i in found else MISSED, width=3)
    for i, r in enumerate(result.reports):
        if i in matched:
            continue
        x, y = pt(r.x, r.y)
        s = 7
        d.line((x - s, y - s, x + s, y + s), fill=FALSE_ALARM, width=3)
        d.line((x - s, y + s, x + s, y - s), fill=FALSE_ALARM, width=3)

    _legend(d, result, img.size)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path)
    return path


def _legend(d: ImageDraw.ImageDraw, result: MissionResult, size: tuple[int, int]) -> None:
    s = result.summary()
    lines = [
        (f"{s['strategy']}  ·  {s['scene']}", PATH),
        (f"found {s['found']}/{s['people']}", FOUND),
        (f"missed {s['people'] - s['found']}", MISSED),
        (f"false alarms {s['false_alarms']}", FALSE_ALARM),
        (f"area covered {s['coverage']:.0%}  ·  battery used {s['battery_used_s']:.0f} s", FOOTPRINT),
    ]
    font = ImageFont.load_default(size=16)
    width, height = size
    box_w, box_h = 470, 14 + 22 * len(lines)
    x0, y0 = width - box_w - 10, height - box_h - 10  # bottom right, clear of home at top left
    d.rectangle((x0, y0, x0 + box_w, y0 + box_h), fill=(0, 0, 0))
    for i, (text, colour) in enumerate(lines):
        d.text((x0 + 10, y0 + 8 + 22 * i), text, fill=colour, font=font)
