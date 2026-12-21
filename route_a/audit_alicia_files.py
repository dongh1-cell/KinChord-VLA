"""Verify offline source objects and every converted camera and joint shard."""
import argparse
import json
import numpy as np

from .alicia_d import DEFAULT, ROOT, RAW, CACHE, REV, VIEWS, require, sha, save
from .fetch_alicia_d import valid


def verify_source(source):
    snapshot = json.loads((ROOT/"snapshot.json").read_bytes())
    require(snapshot["sha"]==source["revision"],"revision")
    rows = {r["rfilename"]:r for r in snapshot["siblings"]}
    require(len(rows)==source["files"]==2008,"objects")
    for name,row in rows.items():
        path = RAW/name
        require(path.resolve().is_relative_to(RAW.resolve()) and valid(path.read_bytes(),row),name)
    require(sum(r["size"] for r in rows.values())==source["bytes"],"size")
    return rows


def verify(converted_only=False):
    manifest = json.loads((DEFAULT/"manifest.json").read_bytes())
    source = manifest["source"]
    require(source["revision"]==REV and len(manifest["episodes"])==501,"revision")
    rows = None if converted_only else verify_source(source)
    require(sha(DEFAULT/"norm_stats.json")==manifest["norm_sha256"],"norm")
    rgb_bytes = joint_bytes = samples = frames = 0
    for i,e in enumerate(manifest["episodes"]):
        name = f"{i:03d}"
        shard = DEFAULT/(name+".npz")
        require(e["id"]==name and sha(shard)==e["sha256"],name)
        joint_bytes += shard.stat().st_size
        for view in VIEWS:
            src = f"videos/observation.images.{view}/chunk-000/file-{name}.mp4"
            path = CACHE/name/(view+".npy")
            receipt = e["videos"][view]
            if rows is not None:
                require(receipt["source"]==rows[src]["lfs"]["sha256"],src)
            require(sha(path)==receipt["sha256"],src)
            x = np.load(path,mmap_mode="r",allow_pickle=False)
            require(x.dtype==np.uint8 and x.shape==(receipt["samples"],224,224,3) and
                    len(x)==e["anchors"]+manifest["pre"]+1 and receipt["frames"]==e["frames"],src)
            rgb_bytes += path.stat().st_size
            samples += len(x)
            frames += e["frames"]
        if i%100==0:
            print(i,flush=True)
    report = dict(source=source,manifest_sha256=sha(DEFAULT/"manifest.json"),decoded_frames=frames,
                  rgb_frames=samples,rgb_bytes=rgb_bytes,joint_bytes=joint_bytes,verified_videos=1002)
    if converted_only:
        audit = json.loads((DEFAULT/"audit.json").read_bytes())
        require(all(audit[k]==v for k,v in report.items()),"converted copy differs from audit")
    else:
        save(DEFAULT/"verified_files.json",report)
    print(report)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-only",action="store_true")
    verify(**vars(parser.parse_args()))
