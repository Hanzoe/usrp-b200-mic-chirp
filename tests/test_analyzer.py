"""Offline tests. No USRP, speaker output or microphone needed."""
import io
import os
import unittest
import wave
from unittest.mock import patch

import numpy as np

from device import device_args
from mic import tone
from spacing import Differences
from survey import match


class TestAnalyzer(unittest.TestCase):
    def test_device_selection(self):
        with patch.dict(os.environ, USRP_SERIAL=""):
            self.assertEqual(device_args(), "type=b200")
        with patch.dict(os.environ, USRP_SERIAL="ABC123"):
            self.assertEqual(device_args(), "type=b200,serial=ABC123")

    def test_all_pairs(self):
        rng = np.random.default_rng(17)
        for n in [0, 1, 2, 24, 400]:
            peaks = rng.choice(3000, n, replace=False) * 5
            result = Differences(peaks, np.ones(n))
            self.assertEqual(sum(result.counts), n * (n - 1) // 2)
            for i in range(min(50, len(result.means))):
                a, b = result.pairs(i)
                self.assertEqual(len(a), result.counts[i])
                self.assertAlmostEqual((b - a).mean(), result.means[i])

    def test_repeated_spacing(self):
        peaks = np.arange(50, 4200, 160)
        result = Differences(peaks, np.full(len(peaks), 15.0))
        self.assertAlmostEqual(result.estimate, 160)
        self.assertEqual(result.counts[0], len(peaks) - 1)

    def test_chirp_alignment(self):
        with wave.open(io.BytesIO(tone(300, 8000, 0.2, 5))) as audio:
            self.assertEqual(audio.getframerate(), 48000)
            ref = np.frombuffer(audio.readframes(9600), dtype="<i2").astype(float)
        observed = np.pad(ref, (511, 1000)) + 8
        score, lag = match(observed, ref)
        self.assertEqual(lag, 511)
        self.assertGreater(score, 0.999)


if __name__ == "__main__":
    unittest.main()
