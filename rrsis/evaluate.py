"""Batch inference, offline mask evaluation and synchronized latency measurement."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .datasets import GRID, TEST_COUNTS, binary_mask, examples

VARIANTS = ("full", "fixed", "initial", "dual", "exhaustive")
WARMUP, TIMED, SEED = 10, 200, 20261216


def _inner(mask, radius):
    eroded = cv2.erode(
        mask,
        np.ones((3, 3), np.uint8),
        iterations=radius,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return mask - eroded


def score(prediction, target):
    """Per-expression counts and boundary scores on the binary evaluation grid."""
    if prediction.shape != GRID or target.shape != GRID:
        raise ValueError("Both masks must be on the 480 x 480 grid")
    p, g = (np.ascontiguousarray(x > 0, dtype=np.uint8) for x in (prediction, target))
    inter = cv2.countNonZero(p & g)
    union = cv2.countNonZero(p | g)
    result = {"intersection": inter, "union": union, "IoU": inter / max(union, 1)}
    if not cv2.countNonZero(p) or not cv2.countNonZero(g):
        return {**result, "B-IoU": 0.0, "BF1@2": 0.0, "BF1@6": 0.0}
    bp, bg = _inner(p, 14), _inner(g, 14)
    result["B-IoU"] = cv2.countNonZero(bp & bg) / cv2.countNonZero(bp | bg)
    ep, eg = _inner(p, 1), _inner(g, 1)
    for radius in (2, 6):
        x = np.arange(-radius, radius + 1) ** 2
        disk = (x[:, None] + x <= radius**2).astype(np.uint8)
        precision = cv2.countNonZero(ep & cv2.dilate(eg, disk)) / cv2.countNonZero(ep)
        recall = cv2.countNonZero(eg & cv2.dilate(ep, disk)) / cv2.countNonZero(eg)
        total = precision + recall
        result[f"BF1@{radius}"] = 2 * precision * recall / total if total else 0.0
    return result


def summarize(rows):
    """Report percentages. Every referring expression has the same weight in mIoU."""
    if not rows:
        raise ValueError("No scored examples")
    values = np.array([r["IoU"] for r in rows])
    inter = sum(r["intersection"] for r in rows)
    union = sum(r["union"] for r in rows)
    metrics = {"n": len(rows), "mIoU": 100 * values.mean(), "oIoU": 100 * inter / max(1, union)}
    for t in range(5, 10):
        metrics[f"Pr@0.{t}"] = 100 * (values >= t / 10).mean()
    for name in ("B-IoU", "BF1@2", "BF1@6"):
        metrics[name] = 100 * np.mean([row[name] for row in rows])
    return metrics


def paired_difference(rows, reference):
    """Bootstrap the paired mIoU change, resampling complete RGB image groups."""
    with (reference / "scores.jsonl").open(encoding="utf-8") as file:
        other = [json.loads(line) for line in file]
    keys = ("index", "id", "rgb", "query_gt")
    if len(rows) != len(other) or any(a[k] != b[k] for a, b in zip(rows, other) for k in keys):
        raise ValueError("Comparison needs matching images, expressions, labels and order")
    delta = np.array([a["IoU"] - b["IoU"] for a, b in zip(rows, other)]) * 100
    _, groups, counts = np.unique([r["rgb"] for r in rows], return_inverse=True, return_counts=True)
    totals = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(20261219)
    samples = []
    for _ in range(100):
        indices = rng.integers(len(counts), size=(100, len(counts)))
        samples.extend(totals[indices].sum(1) / counts[indices].sum(1))
    return {
        "reference": reference.name,
        "rgb_groups": len(counts),
        "delta_mIoU_pp": delta.mean(),
        "ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist(),
    }


def _signature(rows, args):
    """Bind saved progress to the ordered inputs, inference code and model files."""
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(file.read_bytes())
    files = set()
    for i, row in enumerate(rows, 1):
        digest.update(repr(row).encode())
        files.add(row.image)
        if isinstance(row.target, Path):
            files.add(row.target)
        if args.predictions:
            files.add(args.predictions / f"{i:06}.png")
    if not args.predictions:
        names = ["sam3"] if args.profile == "refsegrs" else ["ITC-OVAD", "sam-vit-large"]
        if args.profile != "refsegrs" and args.variant != "fixed":
            names.append("InternVL3_5-4B-HF")
        for name in names:
            files.update(p for p in (args.weights / name).glob("*") if p.is_file())
        if args.profile != "refsegrs":
            files.update(args.itc_root.rglob("*.py"))
    for path in sorted(files):
        stat = path.stat()
        digest.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()


def _save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _progress(args, config, rows):
    directory = args.output
    metadata = directory / "run.json"
    log = directory / "scores.jsonl"
    if not args.resume:
        directory.mkdir(parents=True)
        _save(metadata, config)
        if args.save_masks:
            (directory / "masks").mkdir()
        return []
    if json.loads(metadata.read_text(encoding="utf-8")) != config:
        raise ValueError("Run settings or inputs changed. Use a new output directory.")
    done = []
    if log.exists():
        with log.open("rb+") as file:
            while line := file.readline():
                if not line.endswith(b"\n"):
                    # Only the final interrupted write may be incomplete.
                    file.truncate(file.tell() - len(line))
                    break
                rec = json.loads(line)
                i = len(done) + 1
                if i > len(rows) or (rec["index"], rec["id"]) != (i, rows[i - 1].key):
                    raise ValueError(f"Unexpected saved result at index {i}")
                if args.save_masks and not (directory / "masks" / f"{i:06}.png").is_file():
                    raise ValueError(f"Missing saved mask at index {i}")
                done.append(rec)
    return done


def _load_model(args):
    from .pipeline import Segmenter

    # The original inference release accepts the three positional arguments.
    options = {} if args.variant == "full" else {"variant": args.variant}
    return Segmenter(args.profile, args.weights, args.itc_root, **options)


def _read_rgb(row):
    with Image.open(row.image) as image:
        return image.convert("RGB")


def _accuracy(args, rows, done):
    model = None if args.predictions or len(done) == len(rows) else _load_model(args)
    with (args.output / "scores.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        for i, row in enumerate(rows[len(done) :], len(done) + 1):
            image = _read_rgb(row)
            file = f"{i:06}.png"
            if args.predictions:
                mask, selected = binary_mask(args.predictions / file), None
            else:
                mask, selected = model.predict(image, row.expression)
            target = binary_mask(row.target)
            counts = score(mask, target)
            rec = {
                "index": i,
                "id": row.key,
                "rgb": hashlib.sha256(image.tobytes()).hexdigest(),
                "query_gt": hashlib.sha256(
                    row.expression.encode() + np.packbits(target).tobytes()
                ).hexdigest(),
                "selected": selected,
                **counts,
            }
            if args.save_masks:
                Image.fromarray(mask.astype(np.uint8) * 255).save(args.output / "masks" / file)
            print(json.dumps(rec, allow_nan=False), file=log)
            done.append(rec)
            if i % 100 == 0:
                print(f"Scored {i}/{len(rows)}", file=sys.stderr)
    summary = summarize(done)
    if args.compare:
        summary["paired"] = paired_difference(done, args.compare)
    return summary


def _timing(args, rows):
    import torch

    sample = random.Random(SEED).sample(rows, WARMUP + TIMED)
    model = _load_model(args)
    measured = []
    for index, row in enumerate(sample):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model.predict(_read_rgb(row), row.expression)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if index >= WARMUP:
            measured.append(
                {"id": row.key, "ms": elapsed, "peak_bytes": torch.cuda.max_memory_allocated()}
            )
    _save(
        args.output / "timing.json",
        {
            "seed": SEED,
            "warmup": [row.key for row in sample[:WARMUP]],
            "rows": measured,
        },
    )
    ms = [r["ms"] for r in measured]
    return {
        "n": len(ms),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "mean_ms": np.mean(ms),
        "median_ms": np.median(ms),
        "p95_ms": np.percentile(ms, 95),
        "peak_bytes": max(r["peak_bytes"] for r in measured),
    }


def run(args):
    rows = examples(args.profile, args.data, args.split, manifest=args.manifest, limit=args.limit)
    if args.timing and len(rows) < WARMUP + TIMED:
        raise ValueError(f"Timing requires at least {WARMUP + TIMED} records")
    config = {
        "profile": args.profile,
        "split": "custom" if args.manifest else args.split,
        "variant": "saved_masks" if args.predictions else args.variant,
        "mode": "timing" if args.timing else "accuracy",
        "limit": args.limit,
        "records": len(rows),
        "save_masks": args.save_masks,
        "signature": _signature(rows, args),
    }
    done = _progress(args, config, rows)
    result = _timing(args, rows) if args.timing else _accuracy(args, rows, done)
    _save(args.output / "summary.json", {**config, **result})
    print(json.dumps({**config, **result}, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=TEST_COUNTS)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Root of one benchmark release")
    source.add_argument("--manifest", type=Path, help="JSONL with image, phrase and mask")
    parser.add_argument("--split", choices=("test", "val", "train"), default="test")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--itc-root", type=Path, default=Path("third_party/ITC-OVAD"))
    parser.add_argument("--limit", type=int, help="Smoke test on the first N expressions")
    parser.add_argument("--resume", action="store_true", help="Continue a matching accuracy run")
    parser.add_argument("--save-masks", action="store_true", help="Save numbered PNG predictions")
    parser.add_argument("--predictions", type=Path, help="Score existing 000001.png, ... on CPU")
    parser.add_argument(
        "--compare", type=Path, help="Compare against a completed accuracy run directory"
    )
    parser.add_argument("--timing", action="store_true", help="10 warm-ups and 200 timed pairs")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.profile == "refsegrs" and args.variant != "full":
        parser.error("RefSegRS requires --variant full")
    if args.timing and (
        args.resume or args.predictions or args.save_masks or args.limit or args.compare
    ):
        parser.error("--timing requires a fresh run without accuracy options")
    if args.predictions and (args.save_masks or args.variant != "full"):
        parser.error("--predictions cannot be combined with --save-masks or an inference variant")
    if args.manifest and args.split != "test":
        parser.error("--split applies only to --data")
    try:
        run(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
