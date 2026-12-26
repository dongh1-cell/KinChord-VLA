"""Yield to other jobs on the shared Linux workstation. Only our job reads STOP."""
from pathlib import Path
import json, os, shutil, subprocess, sys, time

root = Path("datasets/alicia_m_augment96")
lock = Path(os.environ["VLA_EXPERIMENT_LOCK"])
allow = int(os.environ["VLA_RESIDENT_PID"])

def resource_check(own_group=None):
    if not lock.is_file() or f":{lock.stat().st_ino} " in Path("/proc/locks").read_text():
        return "shared lock busy or missing"
    if shutil.disk_usage(".").free < 12*1024**3:
        return "low free disk"
    if int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 16*1024**2:
        return "low available memory"
    apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],
        text=True,timeout=8).splitlines()
    for line in apps:
        if not line.strip():
            continue
        pid = int(line.strip())
        try:
            if own_group is not None and os.getpgid(pid)==own_group:
                continue
            if pid==allow and b"lerobot.async_inference.policy_server" in Path(f"/proc/{pid}/cmdline").read_bytes():
                continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        return "another GPU job"
    return None

def main():
    if (root/"STOP").exists() or (root/"audit.json").exists():
        raise SystemExit("stopped or already complete")
    reason=resource_check()
    if reason:
        raise SystemExit(reason)
    args=[sys.executable,"-Bu",str(Path(__file__).with_name("augment96.py")),"--build","--workers","6","--root",str(root)]
    p=subprocess.Popen(args, start_new_session=True)
    print(time.strftime("%FT%T%z"),"started",p.pid,flush=True)
    while p.poll() is None:
        time.sleep(4)
        if p.poll() is not None:
            break
        try:
            reason=resource_check(p.pid)
        except Exception as error:
            reason="resource query "+type(error).__name__
        if reason:
            print("Yield:",reason,flush=True)
            if root.is_dir():
                (root/"STOP").touch()
                break
    rc=p.wait()
    print(time.strftime("%FT%T%z"),"exit",rc,flush=True)
    if rc==0 and (root/"audit.json").is_file():
        a=json.loads((root/"audit.json").read_bytes())
        print("verified",a["generated"],"retained",a["retained"],"windows",a["windows"],flush=True)
    return rc

if __name__=="__main__":
    sys.exit(main())
