"""How often Claude Sonnet's second look calls something a person that is not one, by a key Claude Fable 5.2 made.

From map.jsonl, every distinct spot on the bare map that Sonnet called a person at least once, and a random 25 that it
never did, shuffled, 5 of them shown twice. Fable sees 8 x 8 m and 24 x 24 m round the spot at the map's full detail,
one spot a call, and never sees what Sonnet said. **This is an AI checking an AI**, though with more to go on.

    PYTHONPATH=src python -m experiments.judge.key ask       answers every spot of fable-key.json, about $1.25
    python -m experiments.judge.key score                    prints the rates and writes them to key.txt
"""

import base64
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from experiments.common import MAP, corners, window

HERE = Path(__file__).parent
FLOORS = (0.20, 0.30, 0.40)
INSTRUCTIONS = """You are helping to make an answer key for a search-and-rescue study. Each question shows one spot on \
a drone map of a flooded city (Canoas, Brazil, May 2024), seen from straight above at about 3.6 cm a pixel.

The first picture is 8 x 8 m round the spot; the yellow corners mark its central 2.5 x 2.5 m. The second picture is \
24 x 24 m round it; the yellow box is the area of the first picture.

Is there a person inside the yellow corners: standing, sitting, lying, wading, or in a boat? From straight above a \
person may be mostly head and shoulders, or a body up to about 1.8 m long, often with a shadow. Many things look a \
little like a person: posts, bins, bushes, heaps of rubbish and debris, and parts of cars, boats, roofs and walls. \
Answer person, not a person, or cannot tell, as you would for a careful human annotator."""


class Answer(BaseModel):
    seen: str = Field(description="What is inside the yellow corners, in a few words")
    answer: Literal["person", "not a person", "cannot tell"]


def ask() -> None:
    import anthropic
    from PIL import Image, ImageDraw

    from lookout.simulator.bigmap import TiledGround

    ground, client = TiledGround(MAP), anthropic.Anthropic(timeout=600.0, max_retries=2)
    key = json.loads((HERE / "fable-key.json").read_text())

    def picture(at, side_m, pixels):
        image = Image.fromarray(window(ground, *at, side_m)).resize((pixels, pixels), Image.Resampling.LANCZOS)
        if side_m == 8:
            corners(ImageDraw.Draw(image), 240, 240, 75, 20)
        else:
            ImageDraw.Draw(image).rectangle((80, 80, 160, 160), outline=(255, 212, 0), width=2)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=93)
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(buffer.getvalue()).decode(),
            },
        }

    def one(spot):
        content = [
            {"type": "text", "text": "The spot, 8 x 8 m:"},
            picture(spot["at"], 8, 480),
            {"type": "text", "text": "Round it, 24 x 24 m:"},
            picture(spot["at"], 24, 240),
        ]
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
        return str(spot["position"]), said.model_dump() if said else {"answer": "cannot tell", "seen": "no answer"}

    with ThreadPoolExecutor(4) as pool:
        answers = dict(pool.map(one, key["key"]))
    (HERE / "fable-answers.json").write_text(json.dumps({"sample": key["sample"], "answers": answers}, indent=1) + "\n")


def score() -> None:
    key = json.loads((HERE / "fable-key.json").read_text())["key"]
    said = {int(k): v["answer"] for k, v in json.loads((HERE / "fable-answers.json").read_text())["answers"].items()}
    first = [k for k in key if not k["repeat"]]
    truth = {k["spot"]: said[k["position"]] for k in first}
    same = [said[k["position"]] == truth[k["spot"]] for k in key if k["repeat"]]
    never = [k for k in first if k["why"] == "never"]  # only a sample of these was checked
    shown = {(c["photo"], c["n"]) for k in first for c in k["cut_outs"]}
    rows = [json.loads(line) for line in (HERE / "map.jsonl").read_text().splitlines()]
    cuts = [(r["photo"], s) for r in rows for s in r["spots"] if s["label"] in ("other", "marked other")]
    called = [truth[k["spot"]] for k in first if k["why"] == "called"]
    out = [
        f"{len(called)} spots Sonnet ever called a person: Fable says {called.count('person')} are, "
        f"{called.count('not a person')} are not, "
        f"{called.count('cannot tell')} cannot tell. The same answer to {sum(same)} of {len(same)} repeats."
    ]
    for floor in FLOORS:
        checked = [
            (k, c)
            for k in first
            if k["why"] == "called" and k["label"] != "AI resident"
            for c in k["cut_outs"]
            if c["score"] >= floor and truth[k["spot"]] == "not a person"
        ]
        passed = sum(c["answer"] == "person" for _, c in checked)
        unseen = [
            s for photo, s in cuts if s["score"] >= floor and (photo, s["n"]) not in shown and s["answer"] != "person"
        ]
        others = (
            len(checked)
            + len(unseen) * np.mean([truth[k["spot"]] == "not a person" for k in never])
            + sum(c["score"] >= floor for k in never if truth[k["spot"]] == "not a person" for c in k["cut_outs"])
        )
        people = [
            c["answer"] == "person"
            for k in first
            if truth[k["spot"]] == "person"
            for c in k["cut_outs"]
            if c["score"] >= floor
        ]
        out.append(
            f"  from {floor:.2f}: called a person {passed} of about {others:.0f} cut-outs of other things "
            f"({passed / others:.1%}), "
            f"and {sum(people)} of {len(people)} cut-outs of real people ({np.mean(people):.0%})"
        )
    text = "\n".join(out) + "\n"
    (HERE / "key.txt").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    {"ask": ask, "score": score}[sys.argv[1]]()
