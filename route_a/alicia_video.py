"""Decode both public Alicia-D streams once and store 20 Hz RGB letterboxes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path("datasets/alicia_d")
RAW = ROOT/"raw"
CACHE = ROOT/"rgb20"
VIEWS = {"front_camera":(640,480), "wrist_camera":(800,450)}


def grid(count):
    # Sample the last available observation at each 50 ms boundary.
    return np.arange((2*count+2)//3, dtype=np.int64)*3//2


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def decode(job):
    import av
    episode, view, wait = job
    folder = CACHE/f"{episode:03d}"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/(view+".npy")
    receipt = path.with_suffix(".json")
    source = RAW/f"videos/observation.images.{view}/chunk-000/file-{episode:03d}.mp4"
    deadline = time.monotonic()+wait
    while not source.exists() and time.monotonic()<deadline:
        time.sleep(2)
    if receipt.exists() and path.exists():
        info = json.loads(receipt.read_text())
        if info["source"]==sha(source) and info["sha256"]==sha(path):
            return info
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        width,height = VIEWS[view]
        if (stream.width,stream.height)!=(width,height) or stream.average_rate != 30:
            raise ValueError(f"Unexpected camera settings in {source}")
        keep = grid(stream.frames)
        h = height*224//width
        y = (224-h)//2
        images = np.zeros((len(keep),224,224,3),np.uint8)
        n = 0
        count = 0
        for i, frame in enumerate(container.decode(video=0)):
            if abs(float(frame.pts*frame.time_base)-i/30)>1e-5:
                raise ValueError(f"PTS mismatch {source} {i}")
            count += 1
            if n<len(keep) and i==keep[n]:
                images[n,y:y+h] = frame.to_ndarray(width=224,height=h,format="rgb24",interpolation="AREA")
                n += 1
        if count!=stream.frames or n!=len(keep) or n<2:
            raise ValueError(f"Frame count mismatch {source}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f,images,allow_pickle=False)
    tmp.replace(path)
    info = dict(frames=count, samples=n, sha256=sha(path), source=sha(source))
    receipt.write_text(json.dumps(info))
    return info


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--episodes",type=int,default=501)
    args = p.parse_args()
    start = time.monotonic()
    jobs = [(i,v,args.wait) for i in range(args.episodes) for v in VIEWS]
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, info in enumerate(pool.map(decode,jobs),1):
            if i%10==0 or i==len(jobs):
                print(i,round(time.monotonic()-start,1),flush=True)
