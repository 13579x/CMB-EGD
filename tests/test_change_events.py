import unittest
import numpy as np
from egd.evaluation import evaluate_change_events


class ChangeEventsTest(unittest.TestCase):
    def setUp(self):
        self.reference = np.zeros((7, 2), dtype=int)
        self.reference[3:, 1] = 1

    def test_class_identity_is_separate(self):
        prediction = self.reference.copy()
        prediction[:3, 1] = 2
        prediction[3:, 1] = 3
        result = evaluate_change_events(prediction, self.reference)
        self.assertEqual((result["TP"], result["FP"], result["FN"]), (1, 0, 0))

    def test_extra_stable_events_are_false_positives(self):
        prediction = self.reference.copy()
        prediction[2, 0] = 2
        result = evaluate_change_events(prediction, self.reference)
        self.assertEqual((result["TP"], result["FP"], result["FN"]), (1, 2, 0))
        self.assertEqual(result["change_UA"], 1 / 3)

    def test_tolerance_matches_only_one_event(self):
        prediction = self.reference.copy()
        prediction[2:, 1] = 1
        exact = evaluate_change_events(prediction, self.reference)
        tolerant = evaluate_change_events(prediction, self.reference, 1)
        self.assertEqual((exact["TP"], exact["FP"], exact["FN"]), (0, 1, 1))
        self.assertEqual((tolerant["TP"], tolerant["FP"], tolerant["FN"]), (1, 0, 0))

    def test_multiple_reference_events_rejected(self):
        reference = self.reference.copy()
        reference[4, 0] = 1
        with self.assertRaises(ValueError):
            evaluate_change_events(reference, reference)


if __name__ == "__main__":
    unittest.main()
