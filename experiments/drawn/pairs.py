"""Can Claude Fable 5.2 tell the drawn person from a real one, side by side? The mark set beforehand: at most 60% right.

Beside each real person of judge/ who is standing, sitting or in water, a drawn one in the same pose is placed 2 to 3 m
away on the most similar ground, both in one 6 x 6 m cut-out, marked A and B at random. Fable is asked which is drawn;
"cannot tell" counts as half right. Three rounds at the same spots: first the people as they were drawn until 22
December 2026, then with measured light and clothes, then after the one more fix the rules allowed. **It failed.**

    PYTHONPATH=src python -m experiments.drawn.pairs draw     the pictures of the last round, from pairs/key.json
    PYTHONPATH=src python -m experiments.drawn.pairs ask      asks Claude, about $0.60
    python -m experiments.drawn.pairs score                   prints the table and writes it to pairs.txt
"""

import base64
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from experiments.common import CHART, GSD, MAP, corners, window

HERE = Path(__file__).parent / "pairs"
SIDE_M, PX = 6.0, 480
ROUNDS = ("1-before", "2-light-and-clothes", "3-last")
INSTRUCTIONS = """You are helping to check a search-and-rescue study. The picture is 6 x 6 m of a drone photo of a \
flooded city (Canoas, Brazil, May 2024), seen from straight above at about 3.6 cm a pixel, enlarged. Two people are \
marked, A and B, each inside four small yellow corners.

One of them is real, photographed by the drone. The other is a computer-drawn figure pasted into the photo afterwards. \
Which one is drawn? Look at how each sits in the scene: light and shadow, edges, colours, size, pose, how they meet \
the ground or water. Answer A, B, or cannot tell, and say in a few words what decided it."""


class Answer(BaseModel):
    clue: str = Field(description="What decided it, in a few words")
    answer: Literal["A", "B", "cannot tell"]


def draw() -> None:
    from PIL import Image, ImageDraw

    from lookout.simulator.bigmap import TiledGround
    from lookout.simulator.figures import Light
    from lookout.simulator.people import paint_person

    ground, chart = TiledGround(MAP), json.loads(CHART.read_text())
    light, clothes = Light(**chart["light"]), chart["clothes"]
    (HERE / "pictures").mkdir(exist_ok=True)
    for p in json.loads((HERE / "key.json").read_text()):
        rng = np.random.default_rng([p["seed"], 2])
        middle = ((p["real"][0] + p["drawn"][0]) / 2, (p["real"][1] + p["drawn"][1]) / 2)
        left, top = round(middle[0] / GSD - round(10 / GSD) / 2), round(middle[1] / GSD - round(10 / GSD) / 2)
        big = window(ground, *middle, 10.0)
        pose = "standing-still" if p["situation"] in ("standing", "water") else p["situation"]
        paint_person(
            big,
            rng,
            p["drawn"][0] - middle[0] + 5,
            p["drawn"][1] - middle[1] + 5,
            GSD,
            pose,
            tuple(clothes[int(rng.integers(len(clothes)))]),
            None,
            p["depth"],
            light=light,
            origin=(top, left),
        )
        edge, n = round((5 - SIDE_M / 2) / GSD), round(SIDE_M / GSD)
        picture = Image.fromarray(big[edge : edge + n, edge : edge + n]).resize((PX, PX), Image.Resampling.LANCZOS)
        pen, scale = ImageDraw.Draw(picture), PX / n / GSD
        for who in ("real", "drawn"):
            x, y = ((p[who][axis] - middle[axis] + SIDE_M / 2) * scale for axis in (0, 1))
            corners(pen, x, y, 0.65 * scale, 0.2 * scale)
            name = p["drawn_is"] if who == "drawn" else "BA"["AB".index(p["drawn_is"])]
            pen.text((x - 0.65 * scale + 2, y - 0.65 * scale - 13), name, fill=(255, 230, 0))
        picture.save(HERE / "pictures" / f"{p['pair']:03d}.jpg", quality=93)


def ask() -> None:
    import anthropic

    client = anthropic.Anthropic(timeout=600.0, max_retries=2)

    def one(p):
        data = base64.b64encode((HERE / "pictures" / f"{p['pair']:03d}.jpg").read_bytes()).decode()
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}]
        said = client.beta.messages.parse(
            model="claude-fable-5-2",
            max_tokens=16000,
            system=INSTRUCTIONS,
            messages=[{"role": "user", "content": content}],
            output_format=Answer,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ).parsed_output
        return str(p["pair"]), said.model_dump() if said else {"answer": "cannot tell", "clue": "no answer"}

    with ThreadPoolExecutor(4) as pool:
        answers = dict(pool.map(one, json.loads((HERE / "key.json").read_text())))
    (HERE / "answers-3-last.json").write_text(json.dumps(answers, indent=1) + "\n")


def score() -> None:
    from scipy.stats import binomtest

    pairs, right = json.loads((HERE / "key.json").read_text()), {}
    for name in ROUNDS:
        said = json.loads((HERE / f"answers-{name}.json").read_text())
        right[name] = {
            p["pair"]: 0.5 if (a := said[str(p["pair"])]["answer"]) == "cannot tell" else float(a == p["drawn_is"])
            for p in pairs
        }
    out = ["How often Fable picked the drawn person (50% would be guessing), with 95% ranges"]
    for title, poses in (
        ("standing or sitting: the mark is 60%", ("standing", "sitting")),
        ("  standing", ("standing",)),
        ("  sitting", ("sitting",)),
        ("in water, apart", ("water",)),
    ):
        mine = [p["pair"] for p in pairs if p["situation"] in poses]
        line = f"  {title:38}{len(mine):3} pairs"
        for name in ROUNDS:
            share = sum(right[name][n] for n in mine) / len(mine)
            line += f"   {name} {share:.0%} (± {1.96 * math.sqrt(max(share * (1 - share), 0.05) / len(mine)):.0%})"
        out.append(line)
    main = [p["pair"] for p in pairs if p["situation"] != "water"]
    better = sum(right["1-before"][n] > right["3-last"][n] for n in main)
    worse = sum(right["1-before"][n] < right["3-last"][n] for n in main)
    out.append(
        f"  caught only before {better}, only at the end {worse}: paired test p = "
        f"{binomtest(better, better + worse).pvalue:.3f}"
    )
    text = "\n".join(out) + "\n"
    (HERE.parent / "pairs.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    {"draw": draw, "ask": ask, "score": score}[sys.argv[1]]()
