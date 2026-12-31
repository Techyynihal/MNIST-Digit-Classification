import json
import unittest

import numpy as np
from PIL import Image, ImageOps
import torch

from model import ROOT, restore
from predict import prepare


class DigitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.net = restore()
        data = json.loads((ROOT / "models.js").read_text().split(" = ", 1)[1].strip()[:-1])
        cls.examples = np.array(data["examples"], dtype=np.uint8).reshape(10, 28, 28)

    def test_saved_predictions(self):
        with torch.no_grad():
            scores = self.net(torch.tensor(self.examples[:, None]).float()/255).softmax(1)
        reference = torch.tensor(json.loads((ROOT / "reference.json").read_text()))
        torch.testing.assert_close(scores, reference, atol=1e-5, rtol=1e-5)
        self.assertEqual(scores.argmax(1).tolist(), list(range(10)))

    def test_empty(self):
        for background in (0, 255):
            with self.assertRaises(ValueError):
                prepare(Image.new("L", (32, 64), background))

    def test_polarity(self):
        sample = Image.fromarray(self.examples[7])
        torch.testing.assert_close(prepare(sample), prepare(ImageOps.invert(sample)))

    def test_normalization(self):
        x = prepare(Image.fromarray(self.examples[5]))
        self.assertEqual(tuple(x.shape), (1, 1, 28, 28))
        self.assertTrue(0 <= x.min() < x.max() <= 1)

    def test_metrics(self):
        metrics = json.loads((ROOT / "metrics.json").read_text())
        counts = np.array(metrics["confusion"])
        self.assertEqual(counts.shape, (10, 10))
        self.assertEqual(counts.sum(), 10000)
        self.assertAlmostEqual(counts.trace()/10000, metrics["accuracy"])
