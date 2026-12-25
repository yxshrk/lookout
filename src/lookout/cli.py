"""Command line: `lookout watch` flies missions with the agent and `situations` tests the agent alone; `demo`, `bench`
and `scene` fly plain sweeps; `crops`, `mix`, `train` and `eval` make the detector, `flood` and `train-ground` the
high-altitude model."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path

from PIL import Image

from . import models
from .aircraft import DroneSpec, Frame
from .missions.render import render_mission
from .missions.sweeps import Sweep, aggregate, benchmark, markdown_table, run_mission, save_results
from .paths import DATA, RUNS, check
from .simulator.country import generate_scene
from .simulator.detector import SimulatedDetector
from .simulator.people import place_people
from .simulator.scene import Scene, load_orthophoto
from .training import floodnet, heridal, visdrone
from .vision.detect import Detection, Detector

HERIDAL = DATA / "heridal/heridal_keras_retinanet_voc"
VISDRONE = DATA / "visdrone/VisDrone2019-DET-train"
DETECTOR = RUNS / "detector-mixed/checkpoint_best_total.pth"


# Every command has two functions below: one that lists its options, and one right under it that runs it.


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lookout", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for add in (
        _add_watch,
        _add_situations,
        _add_demo,
        _add_bench,
        _add_scene,
        _add_crops,
        _add_mix,
        _add_train,
        _add_eval,
        _add_flood,
        _add_train_ground,
    ):
        add(commands)
    args = parser.parse_args(argv)
    check()
    args.run(args)


# ------------------------------------------------- flying with the agent


def _add_watch(commands) -> None:
    p = commands.add_parser("watch", help="fly missions with the agent in command and watch them in the browser")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(run=_watch)


def _watch(args: argparse.Namespace) -> None:
    from .web.live import serve

    serve(args.port)


def _add_situations(commands) -> None:
    p = commands.add_parser("situations", help="test the agent alone on written situations with fixed answers")
    p.add_argument("--commander", default="claude-sonnet", help="an entry under [commander] in models.toml")
    p.add_argument("--model", help="ask this model on the entry's server instead of the one in models.toml")
    p.add_argument("--only", help="only situations whose name contains this")
    p.add_argument("--out", type=Path, help="save every answer here as JSON")
    p.set_defaults(run=_situations)


def _situations(args: argparse.Namespace) -> None:
    from .agent import situations

    entry = dict(models.read()["commander"][args.commander])
    if args.model:
        entry["model"] = args.model
    commander = models.commander(entry)
    if commander is None:
        raise SystemExit(f"{args.commander} is not a language model")
    chosen = [s for s in situations.load() if (args.only or "") in s.name]

    def tell(result: situations.Result) -> None:
        print(f"{'ok  ' if result.passed else 'FAIL'} {result.seconds:5.1f} s  {result.name}", flush=True)
        for line in result.problems + [f"refused: {r}" for r in result.refused]:
            print(f"                 {line}", flush=True)

    results = situations.run(commander, chosen, tell)
    print("\n" + situations.summary(results))
    if args.out:
        situations.save(results, args.out)


# ---------------------------------------------------------- plain sweeps


def _add_demo(commands) -> None:
    p = commands.add_parser("demo", help="fly one sweep mission and draw it on the map")
    p.add_argument(
        "--seed", type=int, default=0, help="which synthetic scene, or which placement of people on --background"
    )
    p.add_argument("--altitude", type=float, default=50.0)
    p.add_argument("--battery", type=float, default=DroneSpec.battery_s, help="flight time, seconds")
    p.add_argument("--save-frames", action="store_true", help="also save every photo the drone took")
    p.add_argument("--out", type=Path, default=RUNS / "demo")
    _add_background(p)
    p.set_defaults(run=_demo)


def _demo(args: argparse.Namespace) -> None:
    scene = next(_scenes(args, [args.seed]))
    detector = SimulatedDetector(scene, seed=args.seed)
    if args.save_frames:
        detector = _SavingDetector(detector, args.out / "frames")
    result = run_mission(scene, Sweep(altitude=args.altitude), detector, spec=DroneSpec(battery_s=args.battery))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mission.json").write_text(json.dumps(result.to_dict(), indent=2))
    map_path = render_mission(scene, result, args.out / "map.png")
    print(json.dumps(result.summary(), indent=2))
    print(f"map: {map_path}")


class _SavingDetector(Detector):
    """Wraps a detector and saves each photo it is shown."""

    def __init__(self, inner: Detector, folder: Path) -> None:
        self.inner, self.folder = inner, folder
        folder.mkdir(parents=True, exist_ok=True)

    def detect(self, frame: Frame, lowest: float | None = None) -> list[Detection]:
        Image.fromarray(frame.image).save(self.folder / f"{frame.index:03d}.jpg", quality=90)
        return self.inner.detect(frame, lowest)


def _add_bench(commands) -> None:
    p = commands.add_parser("bench", help="compare sweep altitudes over many scenes")
    p.add_argument("--scenes", type=int, default=20)
    p.add_argument("--altitudes", type=float, nargs="+", default=[30, 40, 50, 70, 90])
    p.add_argument("--battery", type=float, default=DroneSpec.battery_s)
    p.add_argument("--seed", type=int, default=0, help="detector seed")
    p.add_argument("--out", type=Path, default=RUNS / "bench")
    _add_background(p)
    p.set_defaults(run=_bench)


def _bench(args: argparse.Namespace) -> None:
    started = time.time()
    strategies = [Sweep(altitude=a) for a in args.altitudes]
    scenes = _scenes(args, range(args.scenes))
    results = benchmark(
        scenes,
        strategies,
        lambda s, seed: SimulatedDetector(s, seed=seed),
        seed=args.seed,
        spec=DroneSpec(battery_s=args.battery),
    )
    rows = aggregate(results)
    save_results(results, rows, args.out)
    print(markdown_table(rows))
    print(f"{len(results)} missions in {time.time() - started:.0f} s; results in {args.out}/")


def _add_background(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--background",
        type=Path,
        help="fly over real map imagery (GeoTIFF, PNG or JPEG) instead of a synthetic area; "
        "people and decoys are painted onto it",
    )
    p.add_argument(
        "--background-gsd",
        type=float,
        help="metres per pixel of the --background image (OpenAerialMap lists it per image)",
    )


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


def _add_scene(commands) -> None:
    p = commands.add_parser("scene", help="save a synthetic scene as an image")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=RUNS / "scene.png")
    p.set_defaults(run=_scene)


def _scene(args: argparse.Namespace) -> None:
    scene = generate_scene(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(scene.image).reduce(4).save(args.out)
    print(
        f"{scene.name}: {scene.width_m:.0f} × {scene.height_m:.0f} m, "
        f"{len(scene.persons)} people, {len(scene.decoys)} decoys → {args.out}"
    )


# --------------------------------------------------- making the detector


def _add_crops(commands) -> None:
    p = commands.add_parser("crops", help="split HERIDAL without leaks and cut training crops")
    p.add_argument("--heridal", type=Path, default=HERIDAL)
    p.add_argument("--out", type=Path, default=DATA / "heridal/crops")
    p.set_defaults(run=_crops)


def _crops(args: argparse.Namespace) -> None:
    splits = heridal.make_splits(args.heridal)
    stats = heridal.export_coco(args.heridal, splits, args.out)
    (args.out / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"left out {len(splits['dropped_copies'])} photos that are copies of test photos")
    for split, s in stats.items():
        print(
            f"{split}: {s['photos']} photos → {s['crops']} crops, {s['people']} people, {s['empty_crops']} with nobody"
        )


def _add_mix(commands) -> None:
    p = commands.add_parser("mix", help="add crops of people in cities (VisDrone) to the HERIDAL crops")
    p.add_argument("--visdrone", type=Path, default=VISDRONE)
    p.add_argument("--heridal-crops", type=Path, default=DATA / "heridal/crops")
    p.add_argument("--out", type=Path, default=DATA / "mixed")
    p.set_defaults(run=_mix)


def _mix(args: argparse.Namespace) -> None:
    splits = visdrone.make_splits(args.visdrone)
    stats = visdrone.export_mixed(args.visdrone, splits, args.heridal_crops, args.out)
    (args.out / "splits.json").write_text(json.dumps(splits, indent=1))
    for name, s in stats.items():
        print(f"{name}: {s['crops']} crops, {s['people']} people, {s['empty_crops']} with nobody")


def _add_train(commands) -> None:
    p = commands.add_parser("train", help="fine-tune the person detector on the crops")
    p.add_argument("--crops", type=Path, default=DATA / "heridal/crops")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, help="crops per step; picked for the device if left out")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", help="cuda, mps or cpu; picked automatically if left out")
    p.add_argument("--resume", type=Path, help="newest checkpoint_<n>.ckpt of an interrupted run")
    p.add_argument("--start", type=Path, help="start from this detector's weights instead of the COCO ones")
    p.add_argument("--out", type=Path, default=RUNS / "detector")
    p.set_defaults(run=_train)


def _train(args: argparse.Namespace) -> None:
    from .training.detector import train

    best = train(
        args.crops,
        args.out,
        epochs=args.epochs,
        batch_size=args.batch,
        device=args.device,
        resume=args.resume,
        start=args.start,
        workers=args.workers,
    )
    print(f"best checkpoint: {best}")


def _add_eval(commands) -> None:
    p = commands.add_parser("eval", help="score a trained detector on whole photos at several heights")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--on", choices=["heridal", "visdrone"], default="heridal", help="countryside or city photos")
    p.add_argument("--data", type=Path, help="the dataset's folder, if it is not in data/")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--threshold", type=float, help="score cut-off; val picks one for all heights, and test requires it")
    p.add_argument(
        "--scales", type=int, nargs="+", help="how much to shrink the photos: 1 2 4 8 for heridal, 1 2 for visdrone"
    )
    p.add_argument("--photos", type=int, help="only this many photos, spread over the split, for a quick look")
    p.add_argument("--device")
    p.add_argument("--out", type=Path, default=RUNS / "eval")
    p.set_defaults(run=_eval)


def _eval(args: argparse.Namespace) -> None:
    if args.split == "test" and args.threshold is None:
        raise SystemExit("choose --threshold on val first; picking it on test would flatter the result")
    from .training.detector import evaluate_photos
    from .training.evaluate import pool
    from .vision.trained_detector import TrainedDetector

    dataset, root, scales = {"heridal": (heridal, HERIDAL, heridal.SCALES), "visdrone": (visdrone, VISDRONE, (1, 2))}[
        args.on
    ]
    root, scales = args.data or root, args.scales or scales
    splits = dataset.make_splits(root)
    photos = splits[args.split]
    if args.photos and args.photos < len(photos):
        photos = [photos[i * len(photos) // args.photos] for i in range(args.photos)]
    groups = {"all": photos}
    # GRO and MOB are the training places GOR and BLA under other names
    if args.on == "heridal" and args.split == "test":
        trained_on = {heridal.location(i) for i in splits["train"]} | {"GRO", "MOB"}
        groups["new places"] = [i for i in photos if heridal.location(i) not in trained_on]
    detector = TrainedDetector(args.checkpoint, device=args.device)
    scored = [
        (group, scale, evaluate_photos(detector, partial(dataset.load, root), ids, scale))
        for group, ids in groups.items()
        for scale in scales
    ]
    threshold = args.threshold if args.threshold is not None else pool([e for _, _, e in scored]).best_threshold()
    rows = []
    print(
        "| Photos | Shrunk | AP50 | Threshold | Found | Precision | False alarms/photo |\n|---|---|---|---|---|---|---|"
    )
    for group, scale, e in scored:
        at = e.at(threshold)
        rows.append(
            {
                "photos": group,
                "count": e.photos,
                "people": e.people,
                "scale": scale,
                "ap50": e.ap(),
                "threshold": threshold,
                **at,
            }
        )
        print(
            f"| {group} ({e.photos}) | {scale}× | {e.ap():.3f} | {threshold:.2f} | {at['recall']:.0%} of {e.people} "
            f"| {at['precision']:.0%} | {at['false_alarms_per_photo']:.2f} |"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.on}_{args.split}.json").write_text(json.dumps(rows, indent=2))


# ---------------------------------------- making the high-altitude model


def _add_flood(commands) -> None:
    p = commands.add_parser("flood", help="shrink the FloodNet photos to what the drone sees from high up")
    p.add_argument("--zip", type=Path, default=DATA / "floodnet/FloodNet.zip")
    p.add_argument("--out", type=Path, default=DATA / "floodnet/small")
    p.set_defaults(run=_flood)


def _flood(args: argparse.Namespace) -> None:
    print(", ".join(f"{part} {n}" for part, n in floodnet.prepare(args.zip, args.out).items()), "photos")


def _add_train_ground(commands) -> None:
    p = commands.add_parser("train-ground", help="train the high-altitude model on the shrunk flood photos")
    p.add_argument("--data", type=Path, default=DATA / "floodnet/small")
    p.add_argument("--detector", type=Path, default=DETECTOR, help="whose image backbone to build on")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--whole", action="store_true", help="train the backbone too, not just the new layers")
    p.add_argument("--device", help="cuda, mps or cpu; picked automatically if left out")
    p.add_argument("--out", type=Path, default=RUNS / "ground")
    p.set_defaults(run=_train_ground)


def _train_ground(args: argparse.Namespace) -> None:
    from .training.ground import train

    best = train(args.data, args.detector, args.out, args.steps, whole=args.whole, device=args.device)
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
