"""Fit on training examples, select by validation accuracy and evaluate once."""
from copy import deepcopy
import json
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch

from dataset import load
from model import network, ROOT


@torch.no_grad()
def scores(net, x):
    net.eval()
    return torch.cat([net(batch) for batch in x.split(256)]).softmax(1)


def train():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    images, labels, test, targets = load()
    fit, valid = train_test_split(np.arange(len(labels)), test_size=5000,
                                  random_state=42, stratify=labels)
    x = torch.from_numpy(images).unsqueeze(1).float() / 255
    y = torch.tensor(labels, dtype=torch.long)
    net = network()
    optimizer = torch.optim.Adam(net.parameters(), lr=.005)
    best, history = -1, []
    for epoch in range(1, 6):
        start = time.monotonic()
        net.train()
        if epoch == 4:
            optimizer.param_groups[0]["lr"] = .0015
        for idx in torch.tensor(fit)[torch.randperm(len(fit))].split(256):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        acc = accuracy_score(labels[valid], scores(net, x[valid]).argmax(1).numpy())
        history.append(acc)
        print("Epoch", epoch, "validation", acc, "seconds", round(time.monotonic()-start), flush=True)
        if acc > best:
            best, chosen, state = acc, epoch, deepcopy(net.state_dict())
    net.load_state_dict(state)
    probabilities = scores(net, torch.from_numpy(test).unsqueeze(1).float() / 255).numpy()
    pred = probabilities.argmax(1)
    metrics = dict(accuracy=accuracy_score(targets, pred),
                   macro_f1=f1_score(targets, pred, average="macro"),
                   correct=int((pred == targets).sum()), total=len(test),
                   validation=history, chosen_epoch=chosen,
                   confusion=confusion_matrix(targets, pred).tolist())
    print(metrics)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # The first test example of each class is available to try in the demo.
    indices = [int(np.flatnonzero(targets == i)[0]) for i in range(10)]
    export = dict(weights={k: v.flatten().tolist() for k, v in state.items()},
                  examples=test[indices].reshape(10, -1).tolist(), accuracy=metrics["accuracy"])
    (ROOT / "models.js").write_text("const digitModel = " + json.dumps(export, separators=(",", ":")) + ";\n")
    (ROOT / "reference.json").write_text(json.dumps(probabilities[indices].tolist()))


if __name__ == "__main__":
    train()
