"""Command line: `lookout watch` flies missions with the agent; `demo`, `bench` and `scene` fly plain sweeps;
`crops`, `mix`, `train` and `eval` make the detector, `flood` and `train-ground` the high-altitude model."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path

from PIL import Image

from .drone.strategies import Sweep
from .simulator.mission import aggregate, benchmark, markdown_table, run_mission, save_results
from .simulator.render import render_mission
from .simulator.scene import Scene, generate_scene, load_orthophoto, place_people
from .simulator.sim import DroneSpec
from .training import floodnet, heridal, visdrone
from .vision.detect import SimulatedDetector


HERIDAL = Path("data/heridal/heridal_keras_retinanet_voc")
VISDRONE = Path("data/visdrone/VisDrone2019-DET-train")
DETECTOR = Path("runs/detector-mixed/checkpoint_best_total.pth")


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

    crops = sub.add_parser("crops", help="split HERIDAL without leaks and cut training crops")
    crops.add_argument("--heridal", type=Path, default=HERIDAL)
    crops.add_argument("--out", type=Path, default=Path("data/heridal/crops"))

    mix = sub.add_parser("mix", help="add crops of people in cities (VisDrone) to the HERIDAL crops")
    mix.add_argument("--visdrone", type=Path, default=VISDRONE)
    mix.add_argument("--heridal-crops", type=Path, default=Path("data/heridal/crops"))
    mix.add_argument("--out", type=Path, default=Path("data/mixed"))

    train = sub.add_parser("train", help="fine-tune the person detector on the crops")
    train.add_argument("--crops", type=Path, default=Path("data/heridal/crops"))
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--batch", type=int, help="crops per step; picked for the device if left out")
    train.add_argument("--workers", type=int, default=2)
    train.add_argument("--device", help="cuda, mps or cpu; picked automatically if left out")
    train.add_argument("--resume", type=Path, help="newest checkpoint_<n>.ckpt of an interrupted run")
    train.add_argument("--start", type=Path, help="start from this detector's weights instead of the COCO ones")
    train.add_argument("--out", type=Path, default=Path("runs/detector"))

    ev = sub.add_parser("eval", help="score a trained detector on whole photos at several heights")
    ev.add_argument("checkpoint", type=Path)
    ev.add_argument("--on", choices=["heridal", "visdrone"], default="heridal", help="countryside or city photos")
    ev.add_argument("--data", type=Path, help="the dataset's folder, if it is not in data/")
    ev.add_argument("--split", choices=["val", "test"], default="val")
    ev.add_argument("--threshold", type=float, help="score cut-off; val picks one for all heights, and test requires it")
    ev.add_argument("--scales", type=int, nargs="+", help="how much to shrink the photos: 1 2 4 8 for heridal, 1 2 for visdrone")
    ev.add_argument("--photos", type=int, help="only this many photos, spread over the split, for a quick look")
    ev.add_argument("--device")
    ev.add_argument("--out", type=Path, default=Path("runs/eval"))

    flood = sub.add_parser("flood", help="shrink the FloodNet photos to what the drone sees from high up")
    flood.add_argument("--zip", type=Path, default=Path("data/floodnet/FloodNet.zip"))
    flood.add_argument("--out", type=Path, default=Path("data/floodnet/small"))

    ground = sub.add_parser("train-ground", help="train the high-altitude model on the shrunk flood photos")
    ground.add_argument("--data", type=Path, default=Path("data/floodnet/small"))
    ground.add_argument("--detector", type=Path, default=DETECTOR, help="whose image backbone to build on")
    ground.add_argument("--steps", type=int, default=1500)
    ground.add_argument("--whole", action="store_true", help="train the backbone too, not just the new layers")
    ground.add_argument("--device", help="cuda, mps or cpu; picked automatically if left out")
    ground.add_argument("--out", type=Path, default=Path("runs/ground"))

    watch = sub.add_parser("watch", help="fly missions with the agent in command and watch them in the browser")
    watch.add_argument("--port", type=int, default=8765)

    sit = sub.add_parser("situations", help="test the agent alone on written situations with fixed answers")
    sit.add_argument("--commander", default="claude-sonnet", help="an entry under [commander] in models.toml")
    sit.add_argument("--model", help="ask this model on the entry's server instead of the one in models.toml")
    sit.add_argument("--only", help="only situations whose name contains this")
    sit.add_argument("--out", type=Path, help="save every answer here as JSON")

    args = parser.parse_args(argv)
    {"situations": _situations, "watch": _watch, "demo": _demo, "bench": _bench, "scene": _scene,
     "crops": _crops, "mix": _mix, "train": _train, "eval": _eval,
     "flood": _flood, "train-ground": _train_ground}[args.command](args)


def _situations(args: argparse.Namespace) -> None:
    from . import models
    from .agent import situations

    entry = dict(models.read()["commander"][args.commander])
    if args.model:
        entry["model"] = args.model
    planner = models.commander(entry)
    if not hasattr(planner, "ask"):
        raise SystemExit(f"{args.commander} is not a language model")
    chosen = [s for s in situations.load() if (args.only or "") in s.name]

    def tell(result: situations.Result) -> None:
        print(f"{'ok  ' if result.passed else 'FAIL'} {result.seconds:5.1f} s  {result.name}", flush=True)
        for line in result.problems + [f"refused: {r}" for r in result.refused]:
            print(f"                 {line}", flush=True)

    results = situations.run(planner, chosen, tell)
    print("\n" + situations.summary(results))
    if args.out:
        situations.save(results, args.out)


def _watch(args: argparse.Namespace) -> None:
    from .web.live import serve
    serve(args.port)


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


def _crops(args: argparse.Namespace) -> None:
    splits = heridal.make_splits(args.heridal)
    stats = heridal.export_coco(args.heridal, splits, args.out)
    (args.out / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"left out {len(splits['dropped_copies'])} photos that are copies of test photos")
    for split, s in stats.items():
        print(f"{split}: {s['photos']} photos → {s['crops']} crops, {s['people']} people, {s['empty_crops']} with nobody")


def _mix(args: argparse.Namespace) -> None:
    splits = visdrone.make_splits(args.visdrone)
    stats = visdrone.export_mixed(args.visdrone, splits, args.heridal_crops, args.out)
    (args.out / "splits.json").write_text(json.dumps(splits, indent=1))
    for name, s in stats.items():
        print(f"{name}: {s['crops']} crops, {s['people']} people, {s['empty_crops']} with nobody")


def _train(args: argparse.Namespace) -> None:
    from .vision.detector import train
    best = train(args.crops, args.out, epochs=args.epochs, batch_size=args.batch, device=args.device,
                 resume=args.resume, start=args.start, workers=args.workers)
    print(f"best checkpoint: {best}")


def _eval(args: argparse.Namespace) -> None:
    if args.split == "test" and args.threshold is None:
        raise SystemExit("choose --threshold on val first; picking it on test would flatter the result")
    from .training.evaluate import pool
    from .vision.detector import TrainedDetector, evaluate_photos
    dataset, root, scales = {"heridal": (heridal, HERIDAL, heridal.SCALES), "visdrone": (visdrone, VISDRONE, (1, 2))}[args.on]
    root, scales = args.data or root, args.scales or scales
    splits = dataset.make_splits(root)
    photos = splits[args.split]
    if args.photos and args.photos < len(photos):
        photos = [photos[i * len(photos) // args.photos] for i in range(args.photos)]
    groups = {"all": photos}
    if args.on == "heridal" and args.split == "test":  # GRO and MOB are the training places GOR and BLA under other names
        trained_on = {heridal.location(i) for i in splits["train"]} | {"GRO", "MOB"}
        groups["new places"] = [i for i in photos if heridal.location(i) not in trained_on]
    detector = TrainedDetector(args.checkpoint, device=args.device)
    scored = [(group, scale, evaluate_photos(detector, partial(dataset.load, root), ids, scale))
              for group, ids in groups.items() for scale in scales]
    threshold = args.threshold if args.threshold is not None else pool([e for _, _, e in scored]).best_threshold()
    rows = []
    print("| Photos | Shrunk | AP50 | Threshold | Found | Precision | False alarms/photo |\n|---|---|---|---|---|---|---|")
    for group, scale, e in scored:
        at = e.at(threshold)
        rows.append({"photos": group, "count": e.photos, "people": e.people, "scale": scale,
                     "ap50": e.ap(), "threshold": threshold, **at})
        print(f"| {group} ({e.photos}) | {scale}× | {e.ap():.3f} | {threshold:.2f} | {at['recall']:.0%} of {e.people} "
              f"| {at['precision']:.0%} | {at['false_alarms_per_photo']:.2f} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.on}_{args.split}.json").write_text(json.dumps(rows, indent=2))


def _flood(args: argparse.Namespace) -> None:
    print(", ".join(f"{part} {n}" for part, n in floodnet.prepare(args.zip, args.out).items()), "photos")


def _train_ground(args: argparse.Namespace) -> None:
    from .vision.ground import train
    print(f"best checkpoint: {train(args.data, args.detector, args.out, args.steps, whole=args.whole, device=args.device)}")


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
