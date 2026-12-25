"""Real people on the Canoas map, counted in squares picked without the detector. Everything else in this folder uses
them.

Squares of 20 m are drawn with chances set by what the ground is, not by the detector: those with more dry ground than
the middle at twice the rate of the rest, in an order fixed beforehand. Claude Fable 5.2 counts the people in each of a
square's 16 cells of 5 m. **The counts are an AI's, not a person's.**

    PYTHONPATH=src python -m experiments.residents.squares plan    reads the ground with the high-altitude model
    PYTHONPATH=src python -m experiments.residents.squares mark    asks Claude, about $8

plan.json keeps the first 120 squares of the order; counts.json holds the 84 that were counted, 35 people in all.
"""

import base64
import io
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from experiments.common import MAP, window

HERE = Path(__file__).parent
S, CELL, MARGIN = 20.0, 5.0, 2.0  # metres: a square, a cell of it, and what is shown round it
MODEL, EFFORT = "claude-fable-5-2", "medium"
PRICE = (8.0, 40.0, 0.20, 10.0)  # dollars a million: input, output, cache read, cache write
BUDGET, WORTH = 8.5, 30.0  # stop at this many dollars, or at this many people
COLUMNS = "ABCD"

MARK = """You are helping to check a search-and-rescue study. The picture is part of a drone photo of a flooded city \
(Canoas, Brazil, May 2024), seen from straight above at about 3.6 cm a pixel, enlarged. A 20 x 20 m square is outlined \
in yellow, with 2 m of its surroundings, and cut into 16 cells of 5 m: columns A to D from the left, rows 1 to 4 from \
the top.

Count the people in each cell of the square: anyone standing, walking, sitting, crouching, lying, wading or in a boat. \
From straight above a person is small: a head and shoulders about half a metre across, often with a short shadow. A \
person on a cell line belongs to the cell that holds their head; leave out anyone outside the yellow square. Do not \
count mannequins, statues, dolls or clothes on a line. Look over the whole square carefully. List only the cells that \
hold at least one person, with how many and in a few words what they are doing; give an empty list if nobody is \
there."""


class Cell(BaseModel):
    cell: str = Field(description="Column and row, such as B3")
    people: int = Field(ge=1, le=30)
    doing: str = Field(description="What they are doing, in a few words")


class Marks(BaseModel):
    cells: list[Cell]


def load(name, default):
    path = HERE / name
    return json.loads(path.read_text()) if path.exists() else default


def save(name, data):
    path = HERE / name
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def ground_cover():
    """What covers the map, 1 m a cell: 0 water, 1 buildings, 2 trees, 3 dry ground or road, 255 off the map."""
    from lookout.simulator.bigmap import TiledGround
    from lookout.vision.ground import GroundScout

    ground = TiledGround(MAP)
    width = ground.shape[1] * ground.gsd
    small = ground.small(round(width / 0.25))
    cover = GroundScout.load("runs/ground-whole/best.pth").analyse(small, width / small.shape[1])
    valid = ground.valid(cover.shape[1])[: cover.shape[0], : cover.shape[1]]
    cover = cover[: valid.shape[0], : valid.shape[1]]
    cover[~valid] = 255
    return cover


def plan():
    cover = ground_cover()
    n = int(S)
    ny, nx = cover.shape[0] // n, cover.shape[1] // n
    blocks = cover[: ny * n, : nx * n].reshape(ny, n, nx, n).transpose(0, 2, 1, 3).reshape(ny, nx, n * n)
    ok = (blocks < 255).mean(2) > 0.95
    dry = (blocks == 3).mean(2)
    middle = float(np.median(dry[ok]))
    rng = np.random.default_rng(20261222)
    squares = {"D": [], "R": []}
    for i, j in zip(*np.nonzero(ok)):
        squares["D" if dry[i, j] > middle else "R"].append(
            dict(x0=float(j * S), y0=float(i * S), stratum="D" if dry[i, j] > middle else "R")
        )
    for k in squares:
        rng.shuffle(squares[k])
    order, d, r = [], iter(squares["D"]), iter(squares["R"])
    while True:  # two of the drier squares for every other one, so the drier are drawn at twice the rate
        batch = [next(d, None), next(d, None), next(r, None)]
        if all(b is None for b in batch):
            break
        order += [b for b in batch if b is not None]
    for k, sq in enumerate(order):
        sq["n"] = k
    save("plan.json", dict(sizes={k: len(v) for k, v in squares.items()}, middle_dry=middle, order=order[:120]))
    print({k: len(v) for k, v in squares.items()}, "squares; dry share middle", round(middle, 3))


def picture(ground, sq, scale=1.4):
    side = S + 2 * MARGIN
    cx, cy = sq["x0"] + S / 2, sq["y0"] + S / 2
    raw = window(ground, cx, cy, side)
    px = round(raw.shape[0] * scale)
    im = Image.fromarray(raw).resize((px, px), Image.Resampling.LANCZOS).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    k = px / side
    a, b = MARGIN * k, (MARGIN + S) * k
    for t in range(1, 4):
        v = a + t * CELL * k
        d.line([(v, a), (v, b)], fill=(255, 230, 0, 110), width=1)
        d.line([(a, v), (b, v)], fill=(255, 230, 0, 110), width=1)
    d.rectangle((a, a, b, b), outline=(255, 230, 0, 255), width=2)
    for t in range(4):
        d.text((a + (t + 0.45) * CELL * k, a - 14), COLUMNS[t], fill=(255, 230, 0, 255))
        d.text((a - 12, a + (t + 0.45) * CELL * k), str(t + 1), fill=(255, 230, 0, 255))
    return Image.alpha_composite(im, over).convert("RGB")


def ask(client, image):
    import anthropic

    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=92)
    content = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(buffer.getvalue()).decode(),
            },
        }
    ]
    try:
        r = client.beta.messages.parse(
            model=MODEL,
            max_tokens=16000,
            system=MARK,
            messages=[{"role": "user", "content": content}],
            output_format=Marks,
            output_config={"effort": EFFORT},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AnthropicError as error:
        return None, 0.0, type(error).__name__
    u = r.usage
    kinds = "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"
    spent = sum((getattr(u, kind, 0) or 0) * price for kind, price in zip(kinds, PRICE)) / 1e6
    if r.stop_reason != "end_turn" or r.parsed_output is None:
        return None, spent, f"no answer ({r.stop_reason})"
    return r.parsed_output, spent, None


def counts(marks):
    """Cell name -> people, from Fable's list (a cell named twice is added up)."""
    out = {}
    for c in marks.get("cells", []):
        name = c["cell"].strip().upper()
        if len(name) == 2 and name[0] in COLUMNS and name[1] in "1234":
            out[name] = out.get(name, 0) + int(c["people"])
    return out


def worth(plan_data, marked):
    """The people counted, worth this many at equal weight (each square weighted by its stratum's size over how many of
    it were marked)."""
    sizes = plan_data["sizes"]
    done = {k: sum(1 for m in marked.values() if m["stratum"] == k) for k in sizes}
    tw, tw2 = 0.0, 0.0
    for m in marked.values():
        c = sum(counts(m).values())
        w = sizes[m["stratum"]] / max(done[m["stratum"]], 1)
        tw += w * c
        tw2 += w * w * c
    return (tw * tw / tw2) if tw2 else 0.0


def mark():
    import anthropic

    from lookout.simulator.bigmap import TiledGround

    plan_data = load("plan.json", None)
    marked, spent = load("counts.json", {}), 0.0
    ground, client, lock = TiledGround(MAP), anthropic.Anthropic(timeout=600.0, max_retries=2), threading.Lock()

    def one(sq):
        nonlocal spent
        got, cost, error = ask(client, picture(ground, sq))
        with lock:
            spent += cost
            if got is None:
                print(sq["n"], "failed:", error, flush=True)
                return
            marked[str(sq["n"])] = dict(
                stratum=sq["stratum"], x0=sq["x0"], y0=sq["y0"], cells=[c.model_dump() for c in got.cells]
            )
            save("counts.json", marked)
            people = sum(c.people for c in got.cells)
            if people:
                print(
                    f"{sq['n']:4d} {sq['stratum']}: {people} people  "
                    + "; ".join(f"{c.cell} {c.people} {c.doing}" for c in got.cells)[:150],
                    flush=True,
                )

    order = plan_data["order"]
    nxt = 0
    with ThreadPoolExecutor(4) as pool:
        while nxt < len(order):
            value = worth(plan_data, marked)
            if value >= WORTH or spent >= BUDGET:
                break
            batch = [sq for sq in order[nxt : nxt + 12] if str(sq["n"]) not in marked]
            nxt += 12
            list(pool.map(one, batch))
            print(
                f"-- {len(marked)} squares marked, {sum(sum(counts(m).values()) for m in marked.values())} people, "
                f"worth {worth(plan_data, marked):.1f}, ${spent:.2f}",
                flush=True,
            )
    # keep only an unbroken run from the start of the order, so the marked squares are a fair sample of each stratum
    first_gap = next((sq["n"] for sq in order if str(sq["n"]) not in marked), len(order))
    kept = {k: v for k, v in marked.items() if int(k) < first_gap}
    save("counts.json", kept)
    print(
        f"done: {len(kept)} squares kept (first {first_gap} of the order), worth {worth(plan_data, kept):.1f}"
        f", ${spent:.2f}"
    )


def cells_near(m, x, y):
    """The cells whose square, widened by 1 m, holds (x, y): the one it is in first."""
    out = []
    for c in range(4):
        for r in range(4):
            x0, y0 = m["x0"] + c * CELL, m["y0"] + r * CELL
            if x0 - 1 <= x <= x0 + CELL + 1 and y0 - 1 <= y <= y0 + CELL + 1:
                inside = x0 <= x <= x0 + CELL and y0 <= y <= y0 + CELL
                out.append((0 if inside else 1, f"{COLUMNS[c]}{r + 1}"))
    return [name for _, name in sorted(out)]


if __name__ == "__main__":
    {"plan": plan, "mark": mark}[sys.argv[1]]()
