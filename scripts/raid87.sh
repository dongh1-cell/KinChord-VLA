#!/usr/bin/env bash
# Run from the private persistent bundle. Only the Python environment stays on the system disk.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
bundle="$PWD"
raid="$(dirname "$bundle")"
ram="/dev/shm/kinchord-vla-87-$(id -u)"
source_dir="${VLA_ENV_ROOT:-$HOME/KinChord-VLA/phase87}"
test -x "$source_dir/.venv/bin/python"
test "$(stat -c %u:%a "$raid")" = "$(id -u):700"
test "$(stat -c %d "$raid")" != "$(stat -c %d "$source_dir")"
mkdir -p "$ram" "$raid/outputs/six87"
test ! -L "$ram"
test "$(stat -c %u:%a "$ram")" = "$(id -u):700"
exec 9>"$raid/outputs/six87/storage.lock"
flock -n 9 || exit 3
test ! -e "$raid/outputs/six87/STOP"
test "$(df -Pk "$raid" | awk 'END {print $4}')" -gt 16777216
test "$(df -Pk "$ram" | awk 'END {print $4}')" -gt 4194304
sha256sum --quiet -c bundle.sha256
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$ram" PYTHONNOUSERSITE=1
"$source_dir/.venv/bin/python" -BSu - "$raid" "$ram" "$source_dir" <<'PY'
import base64, hashlib, json, os, sys, tarfile
from pathlib import Path
raid, ram, source = map(Path,sys.argv[1:])
sys.path.insert(0,str(source/"stage/crclib"))
import google_crc32c
items = json.loads(Path("files_crc.json").read_bytes())["items"]
if len(set(i["name"] for i in items)) != 20:
    raise ValueError("Base object list")
for i in items:
    rel = Path(i["name"]).relative_to("checkpoints/pi05_base/params")
    if ".." in rel.parts:
        raise ValueError(rel)
    path = raid/"weights/pi05_base/params"/rel
    k = "md5Hash" if "md5Hash" in i else "crc32c"
    h = hashlib.md5() if k=="md5Hash" else google_crc32c.Checksum()
    with path.open("rb") as src:
        for b in iter(lambda:src.read(4<<20),b""):
            h.update(b)
    if path.stat().st_size!=int(i["size"]) or base64.b64encode(h.digest()).decode()!=i[k]:
        raise ValueError(f"Invalid weight file {rel}")
print("Verified 20 base objects")
for name in ("phase87.tar","refs.tar"):
    with tarfile.open(name,"r:") as tar:
        for member in tar:
            if not member.isfile():
                continue
            data = tar.extractfile(member).read()
            dest = ram/member.name
            if not dest.resolve().is_relative_to(ram):
                raise ValueError(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
for link,target in [(ram/".venv",source/".venv"),(ram/"weights",raid/"weights"),
                    (ram/"outputs/six87",raid/"outputs/six87")]:
    if not link.is_symlink():
        link.symlink_to(target,target_is_directory=True)
    if link.resolve()!=target.resolve():
        raise ValueError(link)
PY
mkdir -p "$ram"/{stage,.cache/home}
cp train87.py parallel87.py dataset9a.py "$ram/route_a/"
cp phase87_four.sh "$ram/scripts/"
cd "$ram"
export HOME="$ram/.cache/home" XDG_CONFIG_HOME="$ram/.cache/config"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec bash scripts/phase87_four.sh "$@"
