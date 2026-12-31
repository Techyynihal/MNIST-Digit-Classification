"""Predict a single handwritten digit from a local image."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from model import restore


def prepare(image):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    if np.asarray(gray).mean() > 127:
        gray = ImageOps.invert(gray)
    gray = gray.point(lambda value: value if value >= 60 else 0)
    box = gray.getbbox()
    if not box or np.asarray(gray).mean() > 115:
        raise ValueError("Provide a single visible digit on a plain background.")
    crop = gray.crop(box)
    scale = 20 / max(crop.size)
    crop = crop.resize(tuple(max(1, round(n * scale)) for n in crop.size), Image.Resampling.LANCZOS)
    y, x = np.indices((crop.height, crop.width))
    weights = np.asarray(crop)
    if not weights.any():
        raise ValueError("Not enough ink to classify.")
    offset = tuple(round(13.5 - np.average(axis, weights=weights)) for axis in (x, y))
    canvas = Image.new("L", (28, 28))
    canvas.paste(crop, offset)
    return torch.tensor(np.asarray(canvas), dtype=torch.float32).view(1, 1, 28, 28) / 255


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        with Image.open(args.image) as image, torch.no_grad():
            scores = restore()(prepare(image)).softmax(1)[0]
        print(f"Digit {scores.argmax().item()} | confidence {scores.max().item():.2%}")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.error(str(error))
