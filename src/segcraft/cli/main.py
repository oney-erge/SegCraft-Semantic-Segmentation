"""The `segcraft` command. Each subcommand only reads its arguments and calls the function of the same name in `segcraft.api`."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

from segcraft import __version__, api
from segcraft.config import Config, load_config, parse_assignment
from segcraft.errors import InputError, SegCraftError

EPILOG = """examples:
  segcraft predict photo.jpg
  segcraft predict drive.mp4 --max-seconds 10
  segcraft train --images data/images --masks data/masks --classes background,crack
  segcraft predict new_photos/ --model outputs/train/model.pt
  segcraft compare outputs/train/model.pt outputs/other/model.pt --images test/images --masks test/masks
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segcraft",
        description="Label every pixel of images and videos, and train a model on your own classes.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"segcraft {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    group = common.add_argument_group("settings")
    group.add_argument("--config", type=Path, metavar="FILE", help="YAML file with settings; flags win over it")
    group.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="any setting from `segcraft config`")
    common.add_argument("--json", action="store_true", help="print the full summary as JSON and nothing else")

    using = argparse.ArgumentParser(add_help=False)
    using.add_argument("--model", metavar="MODEL", help="a name from `segcraft models`, a model file, or a Hugging Face id")
    using.add_argument("--output", type=Path, metavar="FOLDER", help="where the results go")
    using.add_argument("--device", metavar="DEVICE", help="auto (default), cpu or cuda")
    using.add_argument("--size", type=_size, metavar="HxW", help="size the model works at, for example 512x512")

    named = argparse.ArgumentParser(add_help=False)
    named.add_argument("--classes", type=_classes, metavar="A,B,C", help="class names starting with id 0, or a text file")

    labeled = argparse.ArgumentParser(add_help=False, parents=[named])
    labeled.add_argument("--images", type=Path, metavar="FOLDER", help="images")
    labeled.add_argument("--masks", type=Path, metavar="FOLDER", help="masks with the same file names, one class id per pixel")

    predict = commands.add_parser("predict", parents=[using, named, common], help="label images or a video")
    predict.add_argument("source", help="an image, a folder of images, a video, or a video link")
    predict.add_argument("--max-seconds", type=float, metavar="N", help="stop after N seconds of video")
    predict.add_argument("--every", type=int, metavar="N", help="use every Nth video frame")
    predict.add_argument("--save-masks", action=argparse.BooleanOptionalAction, default=None, help="write class ids as PNG")

    train = commands.add_parser("train", parents=[labeled, using, common], help="train on your own images and masks")
    train.add_argument("--val-images", type=Path, metavar="FOLDER", help="images to score on (default: a fifth of --images)")
    train.add_argument("--val-masks", type=Path, metavar="FOLDER", help="masks for --val-images")
    train.add_argument("--epochs", type=int, metavar="N", help="passes over the images (default: 30)")
    train.add_argument("--batch-size", type=int, metavar="N", help="images per step (default: 4)")
    train.add_argument("--learning-rate", type=float, metavar="X", help="default: what suits the kind of model")
    train.add_argument("--resume", type=Path, metavar="FILE", help="continue from a last.pt file")

    commands.add_parser("evaluate", parents=[labeled, using, common], help="score a model against labeled images")

    commands.add_parser("check", parents=[labeled, common], help="find mistakes in labeled data before training")

    compare = commands.add_parser("compare", parents=[labeled, common], help="score several models on the same labeled images")
    compare.add_argument("models", nargs="+", metavar="MODEL", help="names from `segcraft models`, model files, or Hugging Face ids")
    compare.add_argument("--output", type=Path, metavar="FOLDER", help="where the results go")
    compare.add_argument("--device", metavar="DEVICE", help="auto (default), cpu or cuda")

    export = commands.add_parser("export", parents=[common], help="write a model as an ONNX file for other programs")
    export.add_argument("model", metavar="MODEL", help="a model file, or a name from `segcraft models`")
    export.add_argument("--output", type=Path, metavar="FILE", help="the ONNX file (default: next to the model file)")
    export.add_argument("--size", type=_size, metavar="HxW", help="size of the pictures the file will accept")

    listing = commands.add_parser("models", help="list the trained models")
    listing.add_argument("--json", action="store_true", help="print as JSON")
    commands.add_parser("config", parents=[common], help="print every setting and its value as YAML")
    doctor = commands.add_parser("doctor", help="show versions and whether a GPU can be used")
    doctor.add_argument("--json", action="store_true", help="print as JSON")
    commands.add_parser("mcp", help="let an AI agent use SegCraft (Model Context Protocol)")
    web = commands.add_parser("web", help="open SegCraft in the browser")
    web.add_argument("arguments", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = None
    try:
        if argv[:1] == ["web"]:
            from segcraft.webapp import main as serve

            return serve(argv[1:])
        args = build_parser().parse_args(argv)
        return COMMANDS[args.command](args)
    except SegCraftError as error:
        if getattr(args, "json", False):
            print(json.dumps(error.to_dict(), indent=2))
        print(f"\nsegcraft: {error.message}", *([error.hint] if error.hint else []), sep="\n  ", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nsegcraft: stopped.", file=sys.stderr)
        return 130


def _settings(args: argparse.Namespace) -> Config:
    return load_config(args.config).with_values(dict(parse_assignment(text) for text in args.set))


def _predict(args: argparse.Namespace) -> int:
    summary = _run(
        args,
        api.predict,
        args.source,
        classes=args.classes,
        max_seconds=args.max_seconds,
        every=args.every,
        save_masks=args.save_masks,
        **_using(args),
    )
    if not args.json:
        unit = "frames" if "frames" in summary else "images"
        count = summary[unit]
        print(f"{count} {unit if count != 1 else unit[:-1]} in {summary['seconds']:.1f} s on {summary['device']}")
        _print_classes(summary["classes"][:10], "percent", "%")
        _print_end(summary)
    return 0


def _train(args: argparse.Namespace) -> int:
    summary = _run(
        args,
        api.train,
        args.images,
        args.masks,
        classes=args.classes,
        val_images=args.val_images,
        val_masks=args.val_masks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        resume=args.resume,
        **_using(args),
    )
    if not args.json:
        best = summary["best"]
        if best["miou"] is not None:
            print(f"Best score: {best['miou']:.3f} mIoU in epoch {best['epoch']}")
            _print_classes(best["classes"], "iou", " IoU")
        _print_end(summary)
        print(f"\nTry it:\n  segcraft predict YOUR_IMAGE --model {summary['files']['model']}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    summary = _run(args, api.evaluate, args.images, args.masks, classes=args.classes, **_using(args))
    if not args.json:
        print(f"{summary['miou']:.3f} mIoU and {summary['pixel_accuracy']:.1%} of pixels right on {summary['images']} images")
        _print_classes(summary["classes"], "iou", " IoU")
        _print_end(summary)
    return 0


def _compare(args: argparse.Namespace) -> int:
    options = {"classes": args.classes, "output": args.output, "device": args.device}
    summary = _run(args, api.compare, args.models, args.images, args.masks, **options)
    if not args.json:
        rows = summary["models"]
        wide = max(len(row["name"]) for row in rows)
        print(f"{'model'.ljust(wide)}   mIoU  images/s      MB  commercial use")
        for row in rows:
            score = "    -" if row["miou"] is None else f"{row['miou']:.3f}"
            speed = "-" if row["per_second"] is None else f"{row['per_second']:.1f}"
            use = {True: "yes", False: "no", None: "check"}[row.get("commercial")]
            print(f"{row['name'].ljust(wide)}  {score}  {speed.rjust(8)}  {row['megabytes']:6.0f}  {use}")
        _print_files(summary)
    return 0


def _export(args: argparse.Namespace) -> int:
    summary = _run(args, api.export, args.model, output=args.output, image_size=args.size)
    if not args.json:
        height, width = summary["input"]["shape"][1:3]
        print(f"Takes {width}x{height} RGB pixels ({summary['resize']}) and gives a class id and a confidence for each.")
        print(f"Checked against the original: {summary['same_pixels']:.2%} of the pixels get the same class.")
        _print_end(summary)
    return 0


def _check(args: argparse.Namespace) -> int:
    if not args.images or not args.masks:
        raise InputError("Both an image folder and a mask folder are needed.", hint="Use --images and --masks.")
    summary = _run(args, api.check_data, args.images, args.masks, classes=args.classes)
    if not args.json:
        print(f"{summary['pairs']} image and mask pairs. Mask values: {summary['mask_values']}.")
        _print_classes(summary["classes"], "percent", "%")
        for warning in summary["warnings"]:
            print(f"Note: {warning}")
        print("Ready to train.")
    return 0


def _models(args: argparse.Namespace) -> int:
    from segcraft.models.catalog import list_models

    models = list_models()
    if args.json:
        print(json.dumps(models, indent=2))
        return 0
    for index, entry in enumerate(models):
        use = {True: "commercial use allowed", False: "research only", None: "check the license"}[entry["commercial"]]
        print(f"{entry['name']}{' (default)' if index == 0 else ''}\n  {entry['about']}")
        print(f"  Weights: {entry['license']}, {use}. Trained on {entry['trained_on']}.\n")
    print("A model file from `segcraft train` and any semantic segmentation model id from Hugging Face work too.")
    return 0


def _config(args: argparse.Namespace) -> int:
    import yaml

    settings = _settings(args).to_dict()
    print(json.dumps(settings, indent=2) if args.json else yaml.safe_dump(settings, sort_keys=False).rstrip())
    return 0


def _doctor(args: argparse.Namespace) -> int:
    from segcraft.runtime import collect, describe

    report = collect()
    print(json.dumps(report, indent=2) if args.json else describe(report))
    return 0


def _mcp(args: argparse.Namespace) -> int:
    from segcraft.mcp_server import serve

    return serve()


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "predict": _predict,
    "train": _train,
    "evaluate": _evaluate,
    "compare": _compare,
    "export": _export,
    "check": _check,
    "models": _models,
    "config": _config,
    "doctor": _doctor,
    "mcp": _mcp,
}


def _using(args: argparse.Namespace) -> dict[str, Any]:
    return {"model": args.model, "output": args.output, "device": args.device, "image_size": args.size}


def _run(args: argparse.Namespace, function: Callable[..., dict[str, Any]], *positional: Any, **options: Any) -> dict[str, Any]:
    line = ProgressLine(sys.stderr)
    try:
        summary = function(*positional, config=_settings(args), on_progress=line, **options)
    finally:
        line.close()
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


class ProgressLine:
    """One line that updates in a terminal; one line per epoch or stage when the output goes to a file."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.live = stream.isatty()
        self.stage = ""
        self.width = 0
        self.started = time.monotonic()

    def __call__(self, event: dict[str, Any]) -> None:
        stage = event["stage"]
        if stage == "epoch":
            score = f"  {event['miou']:.3f} mIoU" if event.get("miou") is not None else ""
            best = "  (best so far)" if event["best"] and score else ""
            self._replace(f"Epoch {event['done']}/{event['total']}  loss {event['loss']:.3f}{score}  {event['seconds']} s{best}")
            self.stream.write("\n")
            self.stage, self.width = "", 0
            return
        if stage != self.stage:
            self.close()
            self.stage, self.started = stage, time.monotonic()
            if not self.live and stage not in {"training", "scoring"}:
                self.stream.write(f"{stage.capitalize()}...\n")
        if self.live:
            self._replace(self._describe(event))

    def _describe(self, event: dict[str, Any]) -> str:
        text = event["stage"].capitalize()
        if not event["done"]:
            return f"{text}..."
        text += f"  {event['done']}" + (f"/{event['total']}  {event['percent']:.0f}%" if event["total"] else "")
        spent = time.monotonic() - self.started
        if event["total"] and spent > 2:
            left = spent / event["done"] * (event["total"] - event["done"])
            text += f"  about {left:.0f} s left" if left < 90 else f"  about {left / 60:.0f} min left"
        return text

    def _replace(self, text: str) -> None:
        self.stream.write(("\r" if self.live else "") + text.ljust(self.width))
        self.stream.flush()
        self.width = len(text)

    def close(self) -> None:
        if self.live and self.width:
            self.stream.write("\n")
        self.width = 0


def _print_classes(rows: list[dict[str, Any]], key: str, unit: str) -> None:
    wide = max((len(row["name"]) for row in rows), default=0)
    for row in rows:
        value = "not scored" if row[key] is None else f"{row[key]:.1f}{unit}" if unit == "%" else f"{row[key]:.3f}{unit}"
        print(f"  {row['name'].ljust(wide)}  {value}")


def _print_files(summary: dict[str, Any]) -> None:
    for name, path in summary["files"].items():
        print(f"{name}: {path}")


def _print_end(summary: dict[str, Any]) -> None:
    _print_files(summary)
    model = summary["model"]
    if model.get("commercial") is False:
        print(f"License: these weights are for research only ({model['license']}).")
    elif model.get("commercial") is None:
        print(f"License: check whether you may use these weights ({model.get('license') or 'not stated'}).")


def _size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)[xX,](\d+)", text)
    if not match:
        raise argparse.ArgumentTypeError("write it as HEIGHTxWIDTH, for example 512x512")
    return int(match[1]), int(match[2])


def _classes(text: str) -> list[str]:
    path = Path(text)
    names = path.read_text(encoding="utf-8").splitlines() if path.is_file() else text.split(",")
    return [name.strip() for name in names if name.strip()]


if __name__ == "__main__":
    sys.exit(main())
