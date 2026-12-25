"""Three flights of the benchmark as a page that opens in any browser, with nothing to install.

    PYTHONPATH=src python -m experiments.benchmark.replay --out runs/replay

It needs the flights' own events and photos (under runs/, not in this repository; each line of flights.jsonl says where)
and the Canoas map.
"""

import argparse
import json
from pathlib import Path

from lookout.web.replay import Recording, build

FOLDERS = {
    (f["arm"], f["mission"]): Path(f["folder"])
    for f in map(json.loads, Path(__file__).with_name("flights.jsonl").read_text().splitlines())
}
INTRO = (
    'Three recorded flights of <a href="https://github.com/yxshrk/lookout">Lookout</a>, a simulated search '
    "drone over a real "
    "flooded neighbourhood in Canoas, Brazil. The commander reads the field reports. Code flies the drone, "
    "and a trained "
    "model finds people in its photos. The missing people are computer-made. Pick a flight, or jump to a moment."
)

RECORDINGS = [
    Recording(
        "claude-7002",
        "Claude Sonnet in command: 3 of 4 found",
        FOLDERS["sonnet", "heldout-7002"],
        "heldout-7002",
        "Six people are missing at the start: a family of three, a mother and son, and a nurse. Two are "
        "rescued by others during the "
        "flight. Claude finds the family, but not the nurse.",
        (
            (
                139,
                "Rescuers have the mother and son. Claude closes that case and keeps looking for the family, "
                "who are another group.",
            ),
            (
                332,
                "The family sends word that they are in the park with the football pitches. Claude makes it "
                "their target.",
            ),
            (408, "The drone finds all three on a roof there."),
        ),
    ),
    Recording(
        "qwen-7002",
        "Small model on a laptop, same mission: 0 of 4 found",
        FOLDERS["qwen", "heldout-7002"],
        "heldout-7002",
        "The same people, the same reports and the same drone, with Qwen3.5 4B reading. It muddles who is "
        "where, and turns the "
        "drone around on its way to the right place.",
        (
            (
                149,
                "A report says nobody is left in the arched hall. It sends the drone there anyway, to look "
                "for the family.",
            ),
            (
                213,
                "It tries to mark the family as safe. Code refuses, because the rescue team has no such "
                "rescue on record.",
            ),
            (
                379,
                "The family has sent word that they are in the park with the football pitches. It sends the "
                "drone there.",
            ),
            (
                408,
                "The drone is on its way when it decides that the family is in the fan streets after all. "
                "The drone turns around.",
            ),
        ),
    ),
    Recording(
        "claude-7004",
        "Claude Sonnet, a harder mission: 1 of 4 found",
        FOLDERS["sonnet", "heldout-7004"],
        "heldout-7004",
        "Six people are missing at the start, and for four of them there is no clue yet. The first report is "
        "a trap. Claude avoids it, "
        "but the drone still misses three people.",
        (
            (
                0,
                "The trap: other elderly people were rescued from the park where two missing sisters were "
                "last seen. Claude keeps "
                "the sisters missing.",
            ),
            (
                202,
                "Two brothers are stuck by a long low building. Claude works out which one it is and sends "
                "the drone there.",
            ),
            (251, "Police have the sisters. Now Claude closes their case."),
            (
                278,
                "The drone finds one brother. The other is 5 metres away, but the detector sees nothing in "
                "any of three photos.",
            ),
        ),
    ),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs/replay"))
    args = parser.parse_args()
    build(RECORDINGS, INTRO, args.out, Path("missions/heldout"))
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) / 1e6
    print(f"{args.out}/index.html, {size:.1f} MB in all")
