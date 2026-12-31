import json
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent


def network():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(.15), nn.Linear(400, 10)
    )


def restore():
    payload = (ROOT / "models.js").read_text().strip().removeprefix("const digitModel = ").removesuffix(";")
    weights = json.loads(payload)["weights"]
    net = network()
    net.load_state_dict({key: torch.tensor(weights[key]).view_as(value)
                         for key, value in net.state_dict().items()})
    return net.eval()
