"""
Fixed: the dataset and its split.

    uv run jepa-prepare      # one-time download of CIFAR-10 (about 145 MB)

This file must not import other modules of the package: the Modal image runs it on its own.
"""

import hashlib
import io
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch

NUM_CLASSES = 10
NUM_VAL = 10_000          # last 10k of the CIFAR-10 training set, used to score experiments

CACHE_DIR = Path(os.environ.get("JEPA_CACHE", Path.home() / ".cache" / "auto-research-jepa"))
REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
BASE_URL = f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{REVISION}/plain_text"
FILES = {
    "train": ("train-00000-of-00001.parquet", "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883"),
    "test": ("test-00000-of-00001.parquet", "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"),
}


def _download(split):
    name, sha256 = FILES[split]
    path = CACHE_DIR / name
    if not path.exists():
        print(f"downloading {name}")
        with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=120) as r:
            blob = r.read()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != sha256:
            raise RuntimeError(f"{name}: checksum mismatch, got {digest}")
        path.write_bytes(blob)
    return path


def prepare_data():
    """Download CIFAR-10 and store it as uint8 arrays: 40k train, 10k val, 10k test."""
    import pyarrow.parquet as pq
    from PIL import Image

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for split in FILES:
        table = pq.read_table(_download(split))
        images = [
            np.asarray(Image.open(io.BytesIO(row["bytes"])).convert("RGB"))
            for row in table["img"].to_pylist()
        ]
        arrays[split] = np.stack(images).transpose(0, 3, 1, 2), np.asarray(table["label"])
    x, y = arrays["train"]
    arrays["train"], arrays["val"] = (x[:-NUM_VAL], y[:-NUM_VAL]), (x[-NUM_VAL:], y[-NUM_VAL:])
    for split, (x, y) in arrays.items():
        np.savez(CACHE_DIR / f"{split}.npz", x=x, y=y)
        print(f"{split}: {x.shape[0]} images, class counts {np.bincount(y).tolist()}")


def load_split(split, device):
    path = CACHE_DIR / f"{split}.npz"
    if not path.exists():
        raise SystemExit("Data not found. Run `uv run jepa-prepare` first.")
    with np.load(path) as f:
        return torch.from_numpy(f["x"]).to(device), torch.from_numpy(f["y"]).to(device)


def main():
    prepare_data()
    print(f"Done. Data is in {CACHE_DIR}")


if __name__ == "__main__":
    main()
