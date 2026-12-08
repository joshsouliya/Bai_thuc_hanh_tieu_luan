import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from alpr.evaluate import Label, Scores, load_annotations, match_boxes
from alpr.geometry import rectify_plate, row_evidence
from alpr.models import MODELS, PlateOCR
from alpr.tracking import StreamALPR
from alpr.types import Box, Detection, Observation, PlateRead


class EvaluationTests(unittest.TestCase):
    def test_missed_plate_is_an_error(self):
        box = Box(0, 0, 50, 25)
        scores = Scores()
        label = Label(box, "30A12345", 1, "car")
        reading = PlateRead(("30A12345",), 0.99, True, False)
        scores.count(label, Observation(Detection(box, 0.98), reading))
        scores.count(label, None)
        self.assertEqual(scores.report()["exact_match"], 0.5)
        self.assertEqual(scores.report()["ocr_exact_on_detected"], 1.0)
        self.assertEqual(scores.report()["cer"], 0.5)

    def test_one_prediction_cannot_match_two_labels(self):
        box = Box(0, 0, 50, 25)
        labels = [Label(box, "30A12345", 1, "car"), Label(box, "30A67890", 1, "car")]
        observation = Observation(Detection(box, 0.9), PlateRead(("30A12345",), 1, True, True))
        self.assertEqual(len(match_boxes(labels, [observation], 0.5)), 1)

    def test_annotations_group_multiple_plates_and_explicit_negatives(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ground_truth.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(
                    [
                        ("image", "x1", "y1", "x2", "y2", "text", "layout"),
                        ("ảnh.jpg", 1, 2, 21, 12, "30A-123.45", 1),
                        ("ảnh.jpg", 40, 2, 51, 12, "29-B1 678.90", 2),
                        ("negative.jpg", "", "", "", "", "", ""),
                    ]
                )
            annotations = load_annotations(path)
            self.assertEqual(
                [item.text for item in annotations[path.parent / "ảnh.jpg"]], ["30A12345", "29B167890"]
            )
            self.assertEqual(annotations[path.parent / "negative.jpg"], [])


class GeometryTests(unittest.TestCase):
    def test_perspective_correction_and_two_row_gap(self):
        plate = np.full((100, 160), 235, np.uint8)
        cv2.putText(plate, "29-B1", (17, 39), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 30, 2, cv2.LINE_AA)
        cv2.putText(plate, "678.90", (14, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 30, 2, cv2.LINE_AA)
        src = np.float32([[0, 0], [159, 0], [159, 99], [0, 99]])
        dst = np.float32([[42, 32], [192, 66], [174, 158], [31, 118]])
        warped = cv2.warpPerspective(plate, cv2.getPerspectiveTransform(src, dst), (225, 183))
        frame = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        flat, _, corrected = rectify_plate(frame, Box(31, 32, 193, 159), cv2.createCLAHE(2.5, (4, 4)))
        split, strength = row_evidence(flat)
        self.assertTrue(corrected)
        self.assertGreater(strength, 0.35)
        self.assertTrue(0.38 < split / flat.shape[0] < 0.62)


class OCRTests(unittest.TestCase):
    def test_ctc_blank_separates_repeated_digits(self):
        recognizer = PlateOCR(MODELS / "plate_ocr.onnx", 1)
        index = recognizer.characters.index("1")
        scores = np.zeros((5, len(recognizer.characters)), np.float32)
        scores[range(5), [index, index, 0, index, index]] = 1.0
        self.assertEqual(recognizer.decode(scores, ("DD",)), ("11", 1.0))


class TrackerTests(unittest.TestCase):
    def test_track_reuses_ocr_only_until_scheduled_refresh(self):
        class Pipeline:
            reads = 0

            def detect(self, _frame):
                return [Detection(Box(0, 0, 60, 25), 0.99)]

            def recognize(self, _frame, _detection):
                self.reads += 1
                return PlateRead(("30A12345",), 0.97, True, False)

        pipeline = Pipeline()
        tracker = StreamALPR(pipeline, ocr_every=3)
        frame = np.zeros((30, 60, 3), np.uint8)
        observations = [tracker.process(frame, i)[0] for i in (1, 2, 3, 4)]
        self.assertEqual([item.track_id for item in observations], [1, 1, 1, 1])
        self.assertEqual(pipeline.reads, 2)
        bright_frame = np.full_like(frame, 180)
        self.assertEqual(tracker.process(bright_frame, 5)[0].track_id, 2)
        self.assertEqual(pipeline.reads, 3)
        self.assertEqual(tracker.scene_resets, 1)


if __name__ == "__main__":
    unittest.main()
