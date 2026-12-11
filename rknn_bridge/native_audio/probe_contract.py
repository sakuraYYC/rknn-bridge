"""Black-box CTest coverage for the native WAV/JSON contract."""

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def chunk(name, payload):
    padding = b"\0" if len(payload) % 2 else b""
    return name + struct.pack("<I", len(payload)) + payload + padding


def riff(*chunks):
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def fmt(rate=16000, channels=1):
    return chunk(b"fmt ", struct.pack("<HHIIHH", 1, channels, rate, rate * channels * 2, channels * 2, 16))


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "语音 sample.wav"

    def run_input(self, content):
        self.path.write_bytes(content)
        return subprocess.run([self.executable, self.path], capture_output=True, timeout=10)

    def measure(self, samples, rate=16000):
        packed = struct.pack(f"<{len(samples)}h", *samples)
        result = self.run_input(riff(chunk(b"JUNK", b"x"), fmt(rate), chunk(b"data", packed)))
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_silence(self):
        value = self.measure([0] * 16000)
        self.assertEqual((value["sample_rate_hz"], value["channels"], value["sample_count"]), (16000, 1, 16000))
        self.assertEqual(value["duration_ms"], 1000)
        self.assertEqual(value["frame_count"], 50)
        self.assertEqual(value["rms_dbfs"], -120)
        self.assertEqual(value["peak_dbfs"], -120)
        self.assertEqual(value["dc_offset"], 0)
        self.assertEqual(value["active_frame_fraction"], 0)
        self.assertEqual(value["clipped_fraction"], 0)
        self.assertIsNone(value["clip_start_ms"])
        self.assertIsNone(value["clip_end_ms"])

    def test_rails_and_partial_frame(self):
        value = self.measure([-32768, 32767, 0, 0])
        self.assertEqual(value["frame_count"], 1)
        self.assertEqual(value["active_frame_fraction"], 1)
        self.assertEqual(value["clipped_fraction"], 0.5)
        self.assertEqual(value["clip_start_ms"], 0)
        self.assertEqual(value["clip_end_ms"], 0.125)
        self.assertEqual(value["peak_dbfs"], 0)
        self.assertAlmostEqual(value["dc_offset"], -1 / (4 * 32768))
        expected = math.sqrt((1 + (32767 / 32768) ** 2) / 4)
        self.assertAlmostEqual(value["rms_dbfs"], 20 * math.log10(expected))

    def test_disjoint_rails_across_read_buffers(self):
        samples = [0] * 16000
        samples[3200] = -32768
        samples[-1] = 32767
        value = self.measure(samples)
        self.assertEqual(value["clip_start_ms"], 200)
        self.assertEqual(value["clip_end_ms"], 1000)
        self.assertEqual(value["clipped_fraction"], 2 / 16000)

    def test_fractional_frame_boundaries_and_multiple_buffers(self):
        samples = [0] * 11025
        samples[221:441] = [8192] * 220
        report = self.measure(samples, 11025)
        self.assertEqual(report["frame_count"], 50)
        self.assertEqual(report["active_frame_fraction"], 1 / 50)
        self.assertAlmostEqual(report["rms_dbfs"], 20 * math.log10(0.25 * math.sqrt(220 / 11025)))

    def test_rejects_malformed_inputs(self):
        data = chunk(b"data", b"\0\0")
        valid = riff(fmt(), data)
        for content in (b"garbage", valid[:-1], valid + b"extra", riff(fmt(1000), data),
                        riff(fmt(channels=2), data), riff(data), riff(fmt(), fmt(), data),
                        riff(fmt(), data, data), riff(fmt(), chunk(b"data", b"\0")),
                        riff(fmt(), b"data\xff\xff\xff\xff")):
            with self.subTest(size=len(content)):
                result = self.run_input(content)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, b"")
                self.assertTrue(result.stderr)

    def test_file_size_limit_and_usage(self):
        with self.path.open("wb") as stream:
            stream.truncate(16 * 1024 * 1024 + 1)
        result = subprocess.run([self.executable, self.path], capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"16 MiB", result.stderr)
        usage = subprocess.run([self.executable], capture_output=True, timeout=10)
        self.assertEqual(usage.returncode, 2)
        self.assertIn(b"Usage:", usage.stderr)


if __name__ == "__main__":
    ProbeTests.executable = str(Path(sys.argv.pop(1)).resolve())
    unittest.main()
