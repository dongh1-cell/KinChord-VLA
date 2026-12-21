"""Extract task steps 16..51 from the first moving training episode for local smoke.py."""
from pathlib import Path

import numpy as np

from .data import window
from .dataset import Dataset, load_episode


def export_example(root, output):
    ds = Dataset(root, "train", "moving")
    data = load_episode(ds.root / ds.episodes[0]["id"])
    segment = {}
    for name, array in data.items():
        offset = 0 if name in ("overview", "wrist_d405") else ds.pre
        extra = int(name in ("time", "state"))
        segment[name] = array[offset + 16 : offset + 52 + extra]
    for old, new in zip(ds.raw(32), window(segment, 16), strict=True):
        for x, z in zip(old, new, strict=True):
            np.testing.assert_array_equal(x, z)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **segment)


if __name__ == "__main__":
    export_example(Path("datasets/alicia_v1"), Path("outputs/phase3-moving-000.npz"))
