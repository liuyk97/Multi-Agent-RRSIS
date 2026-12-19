"""Synthetic CPU tests of benchmark inputs, accuracy, resumption and timing."""

import io
import json
import pickle
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from pycocotools import mask as coco

from rrsis.datasets import GRID, binary_mask, examples
from rrsis.evaluate import main, score, summarize


def run_cli(*args):
    stream = io.StringIO()
    with redirect_stdout(stream):
        main(list(map(str, args)))
    return json.loads(stream.getvalue())


class Evaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "phrases_test.jsonl"
        self.example = {"image": "view.png", "phrase": "a ship", "mask": "truth.png"}
        self.source.write_text(json.dumps(self.example) + "\n")
        Image.new("RGB", (8, 10), "blue").save(self.root / "view.png")
        Image.new("L", (8, 10), 255).save(self.root / "truth.png")

    def test_rrsisd_split_and_component_overlap(self):
        ann = self.root / "rrsisd"
        ann.mkdir()
        ref = {
            "split": "test",
            "ref_id": 103,
            "image_id": 2,
            "ann_id": 5,
            "file_name": "tile.jpg",
            "sentences": [{"raw": " a harbor "}, {"raw": "unused"}],
        }
        (ann / "refs(unc).p").write_bytes(pickle.dumps([dict(ref, split="val"), ref]))

        def encode(pixels):
            rle = coco.encode(np.asfortranarray(pixels, dtype=np.uint8))
            return dict(rle, counts=rle["counts"].decode())

        masks = [encode([[1, 0], [0, 1]]), encode([[1, 1], [0, 0]])]
        item = {"id": 5, "image_id": 2, "segmentation": masks}
        (ann / "instances.json").write_text(json.dumps({"annotations": [item]}))
        (row,) = examples("rrsisd", self.root, limit=1)
        self.assertEqual(row.key, "103")
        self.assertEqual(row.image, self.root / "images/rrsisd/JPEGImages/tile.jpg")
        self.assertEqual(row.expression, "a harbor")
        self.assertTrue(binary_mask(masks[0])[0, 0])
        expected = np.zeros(GRID, bool)
        expected[:, 240:] = True
        np.testing.assert_array_equal(binary_mask(row.target), expected)

    def test_refsegrs_id_and_first_channel(self):
        (self.root / "output_phrase_val.txt").write_text("009 light-duty vehicle on the road\n")
        (self.root / "masks").mkdir()
        Image.new("RGB", (6, 5), (0, 255, 0)).save(self.root / "masks/009.tif")
        (row,) = examples("refsegrs", self.root, "val")
        self.assertEqual(row.image, self.root / "images/009.tif")
        self.assertEqual(row.expression, "light-duty vehicle on the road")
        self.assertFalse(binary_mask(row.target).any())

    def test_count_checks_and_duplicates(self):
        with self.assertRaisesRegex(ValueError, "16159"):
            examples("risbench", self.root)
        self.source.write_text((json.dumps(dict(self.example, id="a")) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            examples("risbench", None, manifest=self.source)

    def test_empty_masks_and_inclusive_precision(self):
        empty = np.zeros(GRID, bool)
        half = empty.copy()
        half[:240] = True
        a = score(empty, empty)
        self.assertFalse(any(a.values()))
        b = score(half, ~empty)
        result = summarize([a, b])
        self.assertEqual(result["mIoU"], 25)
        self.assertEqual(result["oIoU"], 50)
        self.assertEqual(result["Pr@0.5"], 50)
        self.assertEqual(result["Pr@0.6"], 0)
        self.assertEqual(score(~empty, ~empty)["B-IoU"], 1)

    def test_boundary_tolerance(self):
        p = np.zeros(GRID, bool)
        p[40, 31] = True
        s = score(p, np.roll(p, 4, axis=1))
        self.assertEqual(s["BF1@2"], 0)
        self.assertEqual(s["BF1@6"], 1)

    def test_interrupted_run_and_cpu_rescoring(self):
        self.source.write_text(
            json.dumps(self.example) + "\n" + json.dumps(dict(self.example, phrase="a boat"))
        )
        output = self.root / "run"
        args = (
            "--profile",
            "risbench",
            "--data",
            self.root,
            "--limit",
            2,
            "--output",
            output,
            "--save-masks",
            "--variant",
            "dual",
        )
        with patch("rrsis.pipeline.Segmenter") as create:
            predict = create.return_value.predict
            predict.side_effect = [(np.ones(GRID, bool), [0]), KeyboardInterrupt()]
            with self.assertRaises(KeyboardInterrupt):
                run_cli(*args)
            self.assertEqual(create.call_args.kwargs["variant"], "dual")
            with (output / "scores.jsonl").open("a") as stream:
                stream.write('{"index":')
            predict.side_effect = [(np.zeros(GRID, bool), [])]
            summary = run_cli(*args, "--resume")
            self.assertEqual(predict.call_count, 3)
            self.assertEqual(predict.call_args.args[1], "a boat")
            self.assertEqual(summary["n"], 2)
            self.assertEqual(summary["mIoU"], 50)
            self.assertEqual(run_cli(*args, "--resume"), summary)
            self.assertEqual(create.call_count, 2)
        result = run_cli(
            "--profile",
            "risbench",
            "--manifest",
            self.source,
            "--output",
            self.root / "offline",
            "--predictions",
            output / "masks",
            "--compare",
            output,
        )
        self.assertEqual(result["mIoU"], summary["mIoU"])
        self.assertEqual(result["BF1@2"], summary["BF1@2"])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["paired"]["rgb_groups"], 1)
        self.assertEqual(result["paired"]["ci95_pp"], [0, 0])
        with patch("sys.stderr", new_callable=io.StringIO) as error:
            with self.assertRaises(SystemExit):
                run_cli(*args, "--resume", "--variant", "full")
            self.assertIn("changed", error.getvalue())

    def test_paired_comparison_checks_expressions(self):
        predictions = self.root / "masks"
        predictions.mkdir()
        Image.new("L", (8, 10), 255).save(predictions / "000001.png")
        args = ("--profile", "risbench", "--manifest", self.source, "--predictions", predictions)
        original = self.root / "original"
        run_cli(*args, "--output", original)
        self.source.write_text(json.dumps(dict(self.example, phrase="another boat")))
        with patch("sys.stderr", new_callable=io.StringIO) as error:
            with self.assertRaises(SystemExit):
                run_cli(*args, "--output", self.root / "changed", "--compare", original)
            self.assertIn("matching", error.getvalue())

    def test_timing_excludes_warmups(self):
        self.source.write_text((json.dumps(self.example) + "\n") * 210)
        gpu = Mock()
        gpu.cuda.max_memory_allocated.return_value = 700
        gpu.cuda.get_device_name.return_value = "test"
        gpu.__version__ = "test"
        with (
            patch.dict("sys.modules", {"torch": gpu}),
            patch("rrsis.evaluate._load_model") as model,
        ):
            out = self.root / "timed"
            result = run_cli(
                "--profile", "risbench", "--manifest", self.source, "--output", out, "--timing"
            )
            self.assertEqual(result["n"], 200)
            self.assertEqual(result["peak_bytes"], 700)
            self.assertEqual(model.return_value.predict.call_count, 210)
            self.assertEqual(gpu.cuda.synchronize.call_count, 420)
        samples = json.loads((out / "timing.json").read_text())
        self.assertEqual(len(samples["warmup"]), 10)
        ids = samples["warmup"] + [r["id"] for r in samples["rows"]]
        self.assertEqual(len(set(ids)), 210)
