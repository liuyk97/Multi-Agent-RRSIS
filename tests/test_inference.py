"""Exercise candidate selection, reinspection and mask reconstruction on CPU."""

import unittest

import numpy as np
from PIL import Image

from rrsis.foreground import segment_foreground
from rrsis.instances import instances, select
from rrsis.prompts import normalize_rrs, prompts


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 100), "white")

    def scene(self, raw, centers):
        text, keys = normalize_rrs(raw)
        items = []
        banks = np.zeros((len(centers), 3, 100, 100), bool)
        for j, (x, y) in enumerate(centers):
            items.append({"box": [x - 4, y - 4, x + 4, y + 4], "s": 0.9})
            banks[j, :2, y - 4 : y + 4, x - 4 : x + 4] = True
        return {
            "size": self.image.size,
            "keys": keys,
            "expr": text,
            "original": raw,
            "items": items,
            "refs": [{"box": [46, 46, 54, 54], "s": 0.95}] if len(keys) > 1 else [],
            "banks": banks,
        }

    def test_absolute_and_relative_direction(self):
        centers = [(50, 20), (50, 80), (80, 50), (20, 50)]
        for j, word in enumerate(("north", "south", "east", "west")):
            for text in (
                f"the ship in the {word}",
                f"a ship {word} of the harbor",
                f"{word} of the harbor is a ship",
            ):
                with self.subTest(text=text):
                    scene = self.scene(text, centers)
                    ids, mask = instances(scene, self.image, lambda *_: None)
                    self.assertEqual(ids, (j,))
                    np.testing.assert_array_equal(mask, scene["banks"][j, 0])

    def test_adverb_above_landmark(self):
        scene = self.scene("A ship located right above the harbor", [(75, 25), (50, 25)])
        self.assertEqual(select(scene, self.image, lambda *_: None), (1,))

    def test_plural_selection_and_fusion(self):
        centers = [(15, 50), (30, 50), (85, 50)]
        for text in ("the two ships", "two ships on the left", "Near the harbor are two ships"):
            scene = self.scene(text, centers)
            ids, mask = instances(scene, self.image, lambda *_: None)
            self.assertEqual(set(ids), {0, 1})
            np.testing.assert_array_equal(mask, scene["banks"][:2, 0].any(axis=0))
        scene = self.scene("three ships west of the harbor", centers)
        self.assertEqual(set(select(scene, self.image, lambda *_: None)), {0, 1})

    def test_review_policies(self):
        scene = self.scene("the ship in the east", [(20, 50), (80, 50)])
        for policy, expected in (
            ("fixed", []),
            ("initial", ["OH"]),
            ("dual", ["OH"]),
            ("full", ["OH"]),
            ("exhaustive", ["OH", "VR"]),
        ):
            calls = []

            def locate(text, views, calls=calls):
                calls.append(views)
                return np.array([[0.76, 0.46, 0.84, 0.54]] * 2)

            self.assertEqual(select(scene, self.image, locate, policy), (1,))
            self.assertEqual(calls, expected)
        # With a landmark, the initial baseline has no absolute frame prior.
        scene = self.scene("the ship east of a harbor", [(20, 50), (80, 50)])
        self.assertEqual(select(scene, self.image, lambda *_: None, "initial"), (0,))
        self.assertEqual(select(scene, self.image, lambda *_: None, "fixed"), (1,))

    def test_missing_or_conflicting_views(self):
        scene = self.scene("a small ship", [(15, 50), (85, 50)])
        calls = []

        def locate(text, views):
            calls.append(views)
            if views == "VR":
                return None
            return np.array([[0.11, 0.46, 0.19, 0.54], [0.81, 0.46, 0.89, 0.54]])

        result = select(scene, self.image, locate)
        self.assertEqual(calls, ["OH", "VR"])
        self.assertEqual(result, select(scene, self.image, locate, "dual"))

    def test_foreground_consensus(self):
        text = "building"
        core = np.zeros((32, 32), bool)
        core[3:17, 7:14] = True
        masks = {q: (core, core, core) for q in prompts(text)}
        _, result = segment_foreground(text, masks, lambda _: self.fail("unexpected extra query"))
        np.testing.assert_array_equal(core, result)


if __name__ == "__main__":
    unittest.main()
