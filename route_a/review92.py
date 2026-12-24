"""Compile an offline report from verified, held-out simulator episodes."""
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .audit92 import read, require
from .build92 import ROOT as STATIC, digest
from .build_drag92 import ROOT
from .drag92 import PRE, TASKS


def png(pixels):
    buf = BytesIO()
    Image.fromarray(pixels).save(buf,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def load_review():
    info = {}
    for name,root in (("feedback92",STATIC), ("drag92",ROOT)):
        out = Path("outputs")/name
        info[name] = json.loads((out/"audit.json").read_bytes())
        require(digest(root/"manifest.json")==info[name]["manifest"],name)
    rows = {r["id"]:r for r in json.loads((ROOT/"manifest.json").read_bytes())["episodes"]}
    scenes = []
    for task in TASKS:
        for g in range(45,50):
            for b in range(4):
                label = ("画八字" if task=="eight" else "往返制动")+f" · 布局 {g} · 分支 {b}"
                sample = dict(label=label,series=[])
                for offset in (0,4,8):
                    k = f"{task}_{g:02}_{b+offset}"
                    d = read(ROOT/"episodes"/(k+".npz"),rows[k]["sha256"])
                    tau = read(ROOT/"loads"/(k+".npz"),rows[k]["load_sha256"])["interval_nm"]
                    if offset==0:
                        sample.update(images=[png(d[name][0]) for name in ("overview","wrist_d405")])
                    series = [20*np.diff(d["state"][1:PRE+1,2]),tau[1:PRE,2],
                              1000*(d["sent"][PRE:PRE+12,0]-d["state"][PRE,0]),
                              1000*(d["sent"][PRE:PRE+12,2]-d["state"][PRE,2])]
                    sample["series"].append([np.asarray(x,float).round(5).tolist() for x in series])
                scenes.append(sample)
    info["scenes"] = scenes
    return info


def build():
    dst = Path("outputs/feedback92/review.html")
    template = Path("scripts/review92.html").read_text(encoding="utf8")
    data = json.dumps(load_review(),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    dst.write_text(template.replace("/*DATA*/null",data),encoding="utf8")
    print(dst,dst.stat().st_size)


if __name__=="__main__":
    build()
