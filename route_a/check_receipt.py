"""Check the local Phase 3 audit before starting a training queue."""
import hashlib
import json
import os
from pathlib import Path


def verify(receipt, manifest, normalization):
    audit = json.loads(receipt.read_bytes())
    index = manifest.read_bytes()
    stats = normalization.read_bytes()
    if audit["passed"] is not True or hashlib.sha256(index).hexdigest() != audit["manifest_sha256"]:
        raise ValueError("Dataset does not match the passed Phase 3 audit")
    data = json.loads(index)
    if not hashlib.sha256(stats).hexdigest() == data["norm_sha256"] == audit["norm_sha256"]:
        raise ValueError("Normalization digest mismatch")
    if json.loads(stats)["stats"]["actions"]["count"] != audit["train"]["valid_targets"]:
        raise ValueError("Training target count mismatch")
    groups = {}
    for item in data["episodes"]:
        if groups.setdefault(item["group"], item["split"]) != item["split"]:
            raise ValueError("Source group crosses dataset splits")


if __name__ == "__main__":
    root = Path("datasets/alicia_v1")
    receipt = Path(os.environ.get("VLA_PHASE3_AUDIT", "docs/phase3.json"))
    if not receipt.is_file():
        raise SystemExit("Set VLA_PHASE3_AUDIT to the JSON report from scripts/phase3.sh")
    verify(receipt, root/"manifest.json", root/"norm_stats.json")
