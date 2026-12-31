"""Download and validate the official 60k/10k MNIST split."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DIGEST = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load():
    path = ROOT / "data/mnist.npz"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("MNIST checksum mismatch. Check data/mnist.npz before retrying.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    parts = []
    with np.load(path, allow_pickle=False) as archive:
        for split, count in [("train", 60000), ("test", 10000)]:
            x, y = archive["x_" + split], archive["y_" + split]
            if x.shape != (count, 28, 28) or y.shape != (count,) or x.dtype != np.uint8:
                raise ValueError("Unexpected MNIST image or label layout")
            if set(np.unique(y)) != set(range(10)):
                raise ValueError("Invalid labels")
            parts.extend([x, y])
    return parts
