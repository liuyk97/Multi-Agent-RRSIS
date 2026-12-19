"""CPU checks for target number, ranking and spatial scope."""

import unittest

import numpy as np

from rrsis.grouping import choose_group, group_intent


class GroupingTests(unittest.TestCase):
    def test_target_number(self):
        for text, key, count in (
            ("ship", "ship", 1),
            ("the ship between two ships", "ship", 1),
            ("one of the two ships", "ship", 1),
            ("the larger of the two ships", "ship", 1),
            ("the largest among the ships", "ship", 1),
            ("the two largest of the three ships", "ship", 2),
            ("the two red ships", "ship", 2),
            ("both vessels beside the three harbors", "ship", 2),
            ("all the storage tanks on the left", "storage tank", None),
            ("the ships in the image", "ship", None),
            ("a pair of aircraft", "airplane", 2),
            ("the aircraft are near the airport", "airplane", None),
            ("the 4 planes near the airport", "airplane", 4),
            ("Near the two harbors are the three boats.", "ship", 3),
            ("Between the two ships is a ship.", "ship", 1),
            ("There is a swimming pool surrounded by trees.", "swimming pool", 1),
        ):
            with self.subTest(text=text):
                self.assertEqual(group_intent(text, key), count)

    def select(self, text):
        # Left, left, right, nearly identical to the leader, and low confidence.
        xs = (0.10, 0.25, 0.85, 0.101, 0.35)
        boxes = np.array([[x, 0.2, x + 0.1, 0.3] for x in xs])
        confidence = np.array([0.90, 0.80, 0.70, 0.85, 0.20])
        scores = np.array([5.0, 1.0, 2.0, 4.0, 3.0])
        return choose_group(text, "ship", 0, boxes, confidence, scores)

    def test_cap_and_rank_after_rejecting_duplicates_and_weak_boxes(self):
        self.assertEqual(self.select("a ship"), (0,))
        self.assertEqual(self.select("the two ships"), (0, 2))
        self.assertEqual(self.select("all ships"), (0, 2, 1))
        self.assertEqual(self.select("four ships"), (0, 2, 1))

    def test_admissible_leader_and_off_center_reference(self):
        boxes = np.array([[0.1, 0.3, 0.2, 0.4], [0.6, 0.3, 0.7, 0.4], [0.86, 0.3, 0.96, 0.4]])
        confidence = np.array([0.8, 0.9, 0.95])
        scores = np.array([1.0, 2.0, 3.0])
        self.assertEqual(
            choose_group("two ships on the left", "ship", 2, boxes, confidence, scores), (0,)
        )
        refs = np.array([[0.72, 0.3, 0.82, 0.4]])
        self.assertEqual(
            choose_group("two ships west of a harbor", "ship", 2, boxes, confidence, scores, refs),
            (1, 0),
        )

    def test_frame_position_does_not_apply_to_landmark_relations(self):
        self.assertEqual(self.select("two ships on the left"), (0, 1))
        self.assertEqual(self.select("ships on the western side of the image"), (0, 1))
        self.assertEqual(self.select("two ships left of the harbor"), (0, 2))
        self.assertEqual(self.select("two ships near the harbor on the left"), (0, 2))
        text = "two ships on the left near a bridge on the right"
        self.assertEqual(self.select(text), (0, 1))


if __name__ == "__main__":
    unittest.main()
