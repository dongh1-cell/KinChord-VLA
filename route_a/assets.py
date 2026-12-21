"""Fetch only the factory XML and the ten meshes referenced by the scene."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import json
import time

REV = "bb385a77a1f4a8bafca864a615d09018c43057a9"
BASE = f"https://raw.githubusercontent.com/Synria-Robotics/Synria-Robot-Descriptions/{REV}/synriard/"
ROOT = Path(__file__).resolve().parents[1] / ".cache" / "alicia"
XML = "mjcf/Alicia_M_v1_2/Alicia_M_v1_2_follower.xml"
FILES = [XML] + ["meshes/Alicia_M_v1_2/follower/" + name + ".STL"
                 for name in ["base_link", "grasp_base", *(f"Link{i}" for i in range(1, 9))]]
LOCK = Path(__file__).with_name("assets.sha256.json")


def fetch(name):
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = json.loads(LOCK.read_text())[name] if LOCK.exists() else None
    if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
        return name, expected
    for attempt in range(3):
        try:
            with urlopen(BASE + name, timeout=45) as response:
                data = response.read()
            if (name == XML and b"<mujoco" not in data) or (name != XML and len(data) < 1024):
                raise ValueError(f"Invalid asset: {name}")
            digest = sha256(data).hexdigest()
            if expected and digest != expected:
                raise ValueError(f"Hash mismatch: {name}")
            path.write_bytes(data)
            return name, digest
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as workers:
        hashes = dict(workers.map(fetch, FILES))
    if not LOCK.exists():
        LOCK.write_text(json.dumps(hashes, indent=2) + "\n")
    print(ROOT / XML)
