"""CPU regression tests for geometry, transformed queries and category roles."""

import unittest

import numpy as np

from rrsis.language import canonicalize, direction
from rrsis.prompts import (
    RRS_CATEGORIES,
    normalize,
    normalize_rrs,
    parse,
    query,
    ris_vocabulary,
)


class SpatialWordsTests(unittest.TestCase):
    def test_complete_words_and_context(self):
        for text, expected in (
            ("a bright white tank", [0, 0]),
            ("a brightly lit rooftop", [0, 0]),
            ("the bright yellow vehicle to the left", [-1, 0]),
            ("the bottom of the rooftop", [0, 1]),
            ("the lowest plane", [0, 1]),
            ("the ship with the lowest contrast", [0, 0]),
            ("the storage tank with a white top", [0, 0]),
            ("the least visible ship", [0, 0]),
            ("airplanes lined up", [0, 0]),
            ("located right above", [0, -1]),
            ("a ship right below the bridge", [0, 1]),
            ("a ship right next to the harbor", [0, 0]),
            ("a ship on the right above the bridge", [1, -1]),
            ("from left to right across the image", [0, 0]),
        ):
            with self.subTest(text=text):
                np.testing.assert_array_equal(direction(text), expected)

    def test_geometry_agrees_with_reflected_queries(self):
        for word, expected in (
            ("north", (0, -1)),
            ("south", (0, 1)),
            ("EAST", (1, 0)),
            ("west", (-1, 0)),
            ("north-west", (-1, -1)),
            ("northeasternmost", (1, -1)),
            ("southwest", (-1, 1)),
            ("SE", (1, 1)),
            ("rightmost", (1, 0)),
            ("leftwards", (-1, 0)),
            ("upperleft", (-1, -1)),
            ("top-right", (1, -1)),
            ("bottommost", (0, 1)),
            ("located right above", (0, -1)),
        ):
            source = f"a bright ship {word} of the harbor"
            self.assertEqual(query(source, "O"), source)
            for view, signs in (("O", (1, 1)), ("H", (-1, 1)), ("V", (1, -1)), ("R", (-1, -1))):
                with self.subTest(word=word, view=view):
                    np.testing.assert_array_equal(
                        direction(query(source, view)), np.multiply(expected, signs)
                    )

    def test_reflection_preserves_nonspatial_uses(self):
        self.assertEqual(query("a bright white rooftop", "R"), "a bright white rooftop")
        self.assertEqual(query("located right above", "R"), "located right below")
        self.assertEqual(query("on the right, near the east", "H"), "on the left, near the west")
        self.assertEqual(query("from left to right across", "H"), "from right to left across")
        with self.assertRaises(ValueError):
            query("ship", "unknown")


class CategoryRoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.names, cls.pattern = ris_vocabulary(RRS_CATEGORIES)

    def test_fronted_landmark(self):
        for raw in (
            "Near the harbor is a ship",
            "Near the harbor, there is a ship.",
            "Beside the harbor sits the ship.",
            "North of the harbor are two ships.",
            "To the right of the harbor is a ship",
            "Near the two harbors are the three boats.",
            "Next to the harbour, a vessel is moored.",
            "A ship near the harbor",
        ):
            with self.subTest(raw=raw):
                canonical = canonicalize(raw)
                self.assertEqual(canonicalize(canonical), canonical)
                self.assertEqual(parse(raw), ["ship", "harbor"])
                normalized = normalize(raw, self.names, self.pattern)
                self.assertEqual(normalized, normalize_rrs(raw))
                self.assertLess(normalized[0].index("ship"), normalized[0].index("harbor"))

    def test_anchor_precedes_incidental_class_mentions(self):
        text = "Adjacent to the soccer field is the ground track field with a running track."
        _, keys = normalize(text, self.names, self.pattern)
        self.assertEqual(keys, ["ground track field", "soccer ball field"])

    def test_plural_aliases_and_repeated_categories(self):
        self.assertEqual(parse("the two ships"), ["ship"])
        self.assertEqual(parse("the ships near a harbor"), ["ship", "harbor"])
        self.assertEqual(parse("storage tanks near chimneys"), ["storage tank", "chimney"])
        self.assertEqual(parse("the overpasses near two bridges"), ["overpass", "bridge"])
        self.assertEqual(parse("the airplane below two planes"), ["airplane", "airplane"])
        self.assertEqual(parse("a bright white tank"), ["storage tank"])
        self.assertEqual(parse("two ships above the airport"), ["ship", "airport"])
        with self.assertRaises(ValueError):
            parse("a shipyard with a rooftop")

    def test_ordinary_order_and_scene_clauses(self):
        normal = "The ship near the harbor is white."
        self.assertEqual(canonicalize(normal), normal)
        scene = "In the upper left of the image, a ship is near the harbor."
        self.assertEqual(normalize_rrs(scene), (scene.lower(), ["ship", "harbor"]))
        self.assertEqual(canonicalize("Near the harbor is a ship."), "a ship near the harbor.")


if __name__ == "__main__":
    unittest.main()
