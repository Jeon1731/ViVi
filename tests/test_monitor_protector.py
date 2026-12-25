import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vivi.MonitorProtector import MonitorProtector


class MonitorProtectorTrackingTest(unittest.TestCase):
    def setUp(self):
        self.monitor = MonitorProtector("test-user")
        self.warnings = []
        self.monitor.unregistered_face_detected.connect(
            lambda: self.warnings.append(True)
        )
        self.face_vector = np.zeros(128, dtype=np.float32)
        self.face_vector[0] = 1.0

    def test_warns_after_three_consecutive_detections_once(self):
        self.monitor._update_unregistered_faces([self.face_vector])
        self.monitor._update_unregistered_faces([self.face_vector])
        self.assertEqual(self.warnings, [])

        self.monitor._update_unregistered_faces([self.face_vector])
        self.monitor._update_unregistered_faces([self.face_vector])

        self.assertEqual(self.warnings, [True])

    def test_missing_detection_resets_consecutive_count(self):
        self.monitor._update_unregistered_faces([self.face_vector])
        self.monitor._update_unregistered_faces([self.face_vector])
        self.monitor._update_unregistered_faces([])
        self.monitor._update_unregistered_faces([self.face_vector])

        self.assertEqual(self.warnings, [])


if __name__ == "__main__":
    unittest.main()