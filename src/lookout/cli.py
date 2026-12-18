"""Command line: `lookout demo`, `lookout bench`, `lookout scene`."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

from .detect import SimulatedDetector
from .mission import aggregate, benchmark, markdown_table, run_mission, save_results
from .render import render_mission
from .scene import Scene, generate_scene, load_orthophoto, place_people
from .sim import DroneSpec
from .strategies import Sweep


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lookout", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="fly one sweep mission and draw it on the map")
    demo.add_argument("--seed", type=int, default=0, help="which synthetic scene, or which placement of people on --background")
    demo.add_argument("--altitude", type=float, default=50.0)
    demo.add_argument("--battery", type=float, default=DroneSpec.battery_s, help="flight time, seconds")
    demo.add_argument("--save-frames", action="store_true", help="also save every photo the drone took")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    _background_args(demo)

    bench = sub.add_parser("bench", help="compare sweep altitudes over many scenes")
    bench.add_argument("--scenes", type=int, default=20)
    bench.add_argument("--altitudes", type=float, nargs="+", default=[30, 40, 50, 70, 90])
    bench.add_argument("--battery", type=float, default=DroneSpec.battery_s)
    bench.add_argument("--seed", type=int, default=0, help="detector seed")
    bench.add_argument("--out", type=Path, default=Path("runs/bench"))
    _background_args(bench)

    scene = sub.add_parser("scene", help="save a synthetic scene as an image")
    scene.add_argument("--seed", type=int, default=0)
    scene.add_argument("--out", type=Path, default=Path("runs/scene.png"))

    args = parser.parse_args(argv)
    {"demo": _demo, "bench": _bench, "scene": _scene}[args.command](args)


def _background_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--background", type=Path,
                   help="fly over real map imagery (GeoTIFF, PNG or JPEG) instead of a synthetic area; "
                        "people and decoys are painted onto it")
    p.add_argument("--background-gsd", type=float,
                   help="metres per pixel of the --background image (OpenAerialMap lists it per image)")


def _scenes(args: argparse.Namespace, seeds) -> Iterator[Scene]:
    """Synthetic scenes, or real ground with people painted on, one per seed."""
    if args.background is None:
        for seed in seeds:
            yield generate_scene(seed)
        return
    if args.background_gsd is None:
        raise SystemExit("--background needs --background-gsd (the image's metres per pixel)")
    base = load_orthophoto(args.background, args.background_gsd)
    for seed in seeds:
        yield place_people(base, seed)


def _demo(args: argparse.Namespace) -> None:
    scene = next(_scenes(args, [args.seed]))
    detector = SimulatedDetector(scene, seed=args.seed)
    if args.save_frames:
        detector = _SavingDetector(detector, args.out / "frames")
    result = run_mission(scene, Sweep(altitude=args.altitude), detector,
                         spec=DroneSpec(battery_s=args.battery))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mission.json").write_text(json.dumps(result.to_dict(), indent=2))
    map_path = render_mission(scene, result, args.out / "map.png")
    print(json.dumps(result.summary(), indent=2))
    print(f"map: {map_path}")


def _bench(args: argparse.Namespace) -> None:
    started = time.time()
    strategies = [Sweep(altitude=a) for a in args.altitudes]
    scenes = _scenes(args, range(args.scenes))
    results = benchmark(scenes, strategies, lambda s, seed: SimulatedDetector(s, seed=seed),
                        seed=args.seed, spec=DroneSpec(battery_s=args.battery))
    rows = aggregate(results)
    save_results(results, rows, args.out)
    print(markdown_table(rows))
    print(f"{len(results)} missions in {time.time() - started:.0f} s; results in {args.out}/")


def _scene(args: argparse.Namespace) -> None:
    scene = generate_scene(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(scene.image).reduce(4).save(args.out)
    print(f"{scene.name}: {scene.width_m:.0f} × {scene.height_m:.0f} m, "
          f"{len(scene.persons)} people, {len(scene.decoys)} decoys → {args.out}")


class _SavingDetector:
    """Wraps a detector and saves each photo it is shown."""

    def __init__(self, inner: SimulatedDetector, folder: Path) -> None:
        self.inner, self.folder = inner, folder
        folder.mkdir(parents=True, exist_ok=True)

    def detect(self, frame):
        Image.fromarray(frame.image).save(self.folder / f"{frame.index:03d}.jpg", quality=90)
        return self.inner.detect(frame)


if __name__ == "__main__":
    main()
