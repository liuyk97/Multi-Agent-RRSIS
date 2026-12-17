"""Run the actual review and reconstruction rules on small deterministic inputs."""

import unittest

import numpy as np
from PIL import Image
from pycocotools import mask as mu

from rrsis.foreground import dense, linked, prepare, supported_seed
from rrsis.instances import council
from rrsis.prompts import box, normalize, parse, prompts, ris_vocabulary


def rle(mask):
    return mu.encode(np.asfortranarray(mask.astype("uint8")))


def rectangle(left):
    mask = np.zeros((64, 64), dtype=bool)
    mask[24:40, left : left + 10] = True
    return mask


class InputTests(unittest.TestCase):
    def test_instance_names_and_landmark(self):
        self.assertEqual(parse("The ship to the left of the bridge"), ["ship", "bridge"])
        with self.assertRaises(ValueError):
            parse("the object on the right")

    def test_aliases_and_image_edge(self):
        _, names, pattern = ris_vocabulary(["vehicle", "ship", "airplane"])
        original = "The car at the bottom edge, below the plane"
        text, keys = normalize(original, names, pattern)
        self.assertEqual(keys, ["vehicle", "airplane"])
        request = box(dict(original=original, expr=text, keys=keys))
        self.assertEqual(request["axes"], ["bottom"])
        self.assertIn("frame", request["slots"])

    def test_dense_prompt_order(self):
        query = prompts("light-duty vehicle driving on the road")
        self.assertEqual(query[:3], ["car", "passenger car", "vehicles"])
        self.assertIn("road", query)


class InferenceTests(unittest.TestCase):
    def test_spatial_review(self):
        masks = [rectangle(left) for left in (3, 51)]
        image = Image.new("RGB", (64, 64))
        # Three text-only responses per type of question. Both objects have
        # the same detection confidence and the same mask quality.
        scene = dict(
            size=image.size,
            keys=["ship"],
            refs=[],
            count=2,
            items=[dict(box=[x, 24, x + 10, 40], s=0.9) for x in (3, 51)],
            banks=[[dict(m=rle(mask), quality=0.9) for _ in range(3)] for mask in masks],
            plan=[[3, 0, 0, 2, 0, 0], [0, 3, 0, 2, 0, 0], [0, 0, 3, 2, 0, 0]],
            bids=[
                [3, 0, 0, 3, 0, 0, 0, 0, 0, 2, 1],
                [3, 0, 0, 0, 3, 0, 0, 0, 0, 2, 1],
                [3, 0, 0, 0, 0, 3, 0, 0, 0, 2, 1],
            ],
        )
        for j, side in enumerate(("left", "right")):
            scene["expr"] = scene["original"] = f"the ship on the {side}"
            trace = {}
            ids, mask = council(scene, image)(trace=trace)
            self.assertEqual(ids, (j,))
            self.assertEqual(len(trace["cost"]), 2)
            np.testing.assert_array_equal(mask, masks[j])

    def test_dense_review_removes_isolated_false_positive(self):
        good = rectangle(5)
        extra = rectangle(50)
        q = prompts("vehicle")
        answers = {}
        for j, name in enumerate(q):
            mask = good | extra if j == 0 else good
            answers[name] = dict(p=0.95, score=[0.9], m=[rle(mask)], sem=rle(mask))
        bank = prepare(dict(expr="vehicle", answers=answers))
        self.assertTrue(np.array_equal(supported_seed("vehicle", bank, 0), good))
        bids = np.zeros((3, 10 + len(q)))
        ids, mask = dense("vehicle", bank, bids, None)()
        self.assertEqual(ids, (0,))
        np.testing.assert_array_equal(mask, good)

    def test_recovery_follows_connected_regions(self):
        seed = rectangle(5)
        extension = rectangle(11)
        separate = rectangle(41)
        np.testing.assert_array_equal(linked(seed, extension | separate), seed | extension)


if __name__ == "__main__":
    unittest.main()
