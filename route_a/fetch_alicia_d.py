"""Download a pinned LeRobot snapshot with per-object validation and restart support."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import ssl
import subprocess
import time
from urllib.request import getproxies

REPO = "scaling-robotics/alicia-dataset-test"
REV = "b34eb8f266ef6d081fc05e67645d62b88d007a8e"
ROOT = Path("datasets/alicia_d")
RAW = ROOT/"raw"


def valid(data, row):
    if len(data) != row["size"]:
        return False
    if "lfs" in row:
        return hashlib.sha256(data).hexdigest() == row["lfs"]["sha256"]
    prefix = f"blob {len(data)}".encode() + bytes([0])
    return hashlib.sha1(prefix+data).hexdigest() == row["blobId"]


def fetch(row,http):
    import urllib3
    name = row["rfilename"]
    dest = RAW/name
    if not dest.resolve().is_relative_to(RAW.resolve()):
        raise ValueError(name)
    if dest.exists() and valid(dest.read_bytes(),row):
        return "cached"
    dest.parent.mkdir(parents=True,exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}"
    tmp = dest.with_suffix(dest.suffix+".part")
    for attempt in range(6):
        try:
            if attempt < 3:
                res = http.request("GET",url,timeout=urllib3.Timeout(connect=15,read=60),
                                   retries=urllib3.Retry(total=4,redirect=4,connect=0,read=0))
                if res.status != 200:
                    raise ValueError(f"HTTP {res.status}")
                data = res.data
                if not valid(data,row):
                    raise ValueError("digest mismatch")
                tmp.write_bytes(data)
            else:
                subprocess.run(["curl","-fsSL","--max-time","150","-o",str(tmp),url],
                               check=True,stderr=subprocess.DEVNULL)
                if not valid(tmp.read_bytes(),row):
                    raise ValueError("digest mismatch")
            tmp.replace(dest)
            return "downloaded"
        except Exception as exc:
            print(name,attempt,type(exc).__name__,str(exc)[:30] if type(exc)==ValueError else "",flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(name)


def main(workers):
    import urllib3
    proxy = getproxies().get("https")
    options = dict(ssl_context=ssl.create_default_context(), maxsize=32, num_pools=16)
    http = urllib3.ProxyManager(proxy, **options) if proxy else urllib3.PoolManager(**options)
    ROOT.mkdir(parents=True,exist_ok=True)
    index = ROOT/"snapshot.json"
    if not index.exists():
        url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
        payload = json.loads(http.request("GET",url).data)
        if payload["sha"] != REV:
            raise ValueError("revision")
        index.write_text(json.dumps(payload))
    source = json.loads(index.read_bytes())
    rows = source["siblings"]
    if source["sha"] != REV or len(rows)!=2008 or len({r["rfilename"] for r in rows})!=2008:
        raise ValueError("Invalid snapshot")
    def order(row):
        name = row["rfilename"]
        return (-1,name) if "file-" not in name else (int(Path(name).stem[-3:]),name)
    total = 0
    start = time.monotonic()
    failures = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(fetch,row,http):row for row in sorted(rows,key=order)}
        for i,job in enumerate(as_completed(jobs),1):
            if job.exception():
                failures.append(jobs[job]["rfilename"])
            else:
                total += jobs[job]["size"]
            if i%20==0 or i==len(rows):
                print(i,total,round(time.monotonic()-start,2),len(failures),flush=True)
    if failures:
        raise RuntimeError(failures)
    (ROOT/"verified.json").write_text(json.dumps(dict(repo=REPO,revision=REV,files=len(rows),bytes=total)))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=12)
    main(**vars(parser.parse_args()))
