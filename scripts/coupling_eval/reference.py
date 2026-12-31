"""Training-set mean response per radian. This control sees no history or validation labels."""
import json
from pathlib import Path

import numpy as np

from evaluate import load, measure
from differential import train_scales
from generate import OUT
from pack97 import digest, save, check


def reference(train, amplitude):
    """Return artificial symmetric branches for scoring differences ONLY."""
    if set(train["g"]) != set(range(40)):
        raise ValueError("Use training layouts only")
    y = train["y"][..., 6:18].astype("d")
    effect = y[:, :, 1, :5] - y[:, :, 0, :5]
    mean_gain = (effect / (2 * train["amp"][:, None, None, None])).mean(axis=0)
    pred = np.zeros((len(amplitude), 2, 2, 20, 12), np.float32)
    pred[:, :, 1, :5] = mean_gain[None] * amplitude[:, None, None, None]
    pred[:, :, 0] = -pred[:, :, 1]
    return pred


def main():
    meta = json.loads((OUT/"manifest.json").read_bytes())
    train, val = (load(k, meta) for k in ("train", "val"))
    pred = reference(train, val["amp"])
    scores, value = measure(val, "train_mean", pred, train_scales(train))
    # Aggregating paired residuals directly must agree with the scoring implementation.
    for k, direction in enumerate(("J2_J3", "J3_J2")):
        for shift, field in [(0, "velocity"), (6, "torque")]:
            col = 2 - k + shift
            edges = train["y"][:, k, :, :5, 6+col].astype("d")
            mean = np.mean((edges[:, 1] - edges[:, 0]) / train["amp"][:, None], axis=0)
            x = val["amp"][:, None] * mean
            edges = val["y"][:, k, :, :5, 6+col]
            expected = np.mean(np.abs((edges[:, 1] - edges[:, 0]) - x))
            row = next(r for r in scores if r["group"] == "all" and
                       r["direction"] == direction and r["field"] == field)
            check(np.isclose(row["mae"], expected, rtol=1e-5), "reference mismatch")
    save(OUT/"reference.json", dict(validation_loss=value, rows=scores,
                                   manifest_sha256=digest(OUT/"manifest.json"),
                                   script_sha256=digest(Path(__file__))))
    print("PASS", value)


if __name__ == "__main__":
    main()
