"""Check the upload-to-report workflow against synthetic and archived readings."""
import base64
import csv
from io import BytesIO, StringIO
import unittest

import numpy as np

from demo.analysis import InputError, parse_recording
from demo.server import app, SAMPLES
from src.engineering_features import calculate_entropy


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def post(self, *uploads, endpoint="analyze"):
        return self.client.post(
            "/api/" + endpoint,
            data={"files": [(BytesIO(body), name) for name, body in uploads]},
            headers={"X-PGMSIF": "1"},
        )

    def test_column_order_and_time(self):
        rows = [f"{i / 50};1525;1546;1530" for i in range(110)]
        frame, inferred = parse_recording(("time;Bare;Copper;Steel\n" + "\n".join(rows)).encode())
        self.assertFalse(inferred)
        self.assertEqual(frame.iloc[0].tolist(), [0, 1546, 1525, 1530])
        with self.assertRaisesRegex(InputError, "Time must increase"):
            parse_recording(("\n".join([rows[0]] * 110)).encode())
        with self.assertRaisesRegex(InputError, "finite"):
            parse_recording(b"1525,1546,nan\n" * 110)

    def test_input_messages(self):
        for name, body, expected in [
            ("wrong.xlsx", b"123", "TXT"),
            ("short.csv", b"1525,1546,1530\n", "110"),
            ("missing.tsv", b"1525\t1546\t1530\n" * 110 + b"1525\t1546\t", "111"),
            ("shift.csv", b"-0.001,0,0.003\n" * 110, "original positive"),
        ]:
            with self.subTest(name=name):
                response = self.post((name, body), endpoint="preview")
                self.assertEqual(response.status_code, 400)
                self.assertIn(expected, response.json["error"])

    def test_example_preview(self):
        sample = self.client.get("/api/examples/12")
        self.assertEqual(sample.mimetype, "text/csv")
        response = self.post(("sample.csv", sample.data), endpoint="preview")
        self.assertEqual(response.status_code, 200)
        record = response.json["records"][0]
        self.assertEqual(len(record["time"]), 624)
        self.assertNotEqual(record["raw"]["FBG2"], record["filtered"]["FBG2"])
        self.assertNotIn("pdf", response.json)

    def test_quiet_and_pulse(self):
        quiet = b"1546,1525,1530\n"
        pulse = quiet * 200 + b"1546,1525.2,1530\n" + quiet * 199
        response = self.post(("quiet.csv", quiet * 400), ("pulse.csv", pulse))
        self.assertEqual(response.status_code, 200)
        data = response.json
        flat, changed = data["records"]
        self.assertTrue(flat["inferred"])
        self.assertFalse(any(s["flagged"] for s in flat["sensors"]))
        hits = [s for s in changed["sensors"] if s["flagged"]]
        self.assertEqual([s["channel"] for s in hits], ["FBG2"])
        self.assertGreater(hits[0]["metrics"]["peak_shift_abs"], 0)
        self.assertTrue(base64.b64decode(data["pdf"]).startswith(b"%PDF"))
        self.assertEqual(len(list(csv.DictReader(StringIO(data["csv"])))), 6)

    def test_sparse_spike_histogram(self):
        signal = np.linspace(0, 1e-10, 150)
        signal[90] = 0.15
        self.assertTrue(np.isfinite(calculate_entropy(signal, 0, 149)))

    def test_study_batch_matches_archived_analysis(self):
        files = [(path.name, path.read_bytes()) for _, path in sorted(SAMPLES.items())]
        response = self.post(*files)
        self.assertEqual(response.status_code, 200)
        data = response.json
        self.assertEqual(len(data["records"]), 7)
        for row, (channel, count, energy) in zip(data["summary"], [
            ("FBG2", 7, 785.798), ("FBG1", 3, 666.357), ("FBG3", 2, 60.707),
        ]):
            self.assertEqual((row["channel"], row["flagged"]), (channel, count))
            self.assertAlmostEqual(row["means"]["Detail_Energy"], energy, delta=0.002)
        hits = [s for r in data["records"] for s in r["sensors"] if s["flagged"]]
        self.assertEqual(len(hits), 12)
        self.assertTrue(all(s["pattern"] for s in hits))
        expert9 = data["records"][2]["sensors"]
        self.assertTrue(all(s["flagged"] for s in expert9))
        self.assertAlmostEqual(expert9[0]["pattern"]["pc"][0], 5.39486, places=4)
        self.assertAlmostEqual(expert9[1]["pattern"]["latent"][0], 1.39912, places=4)


if __name__ == "__main__":
    unittest.main()
