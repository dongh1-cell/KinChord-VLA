"""Private lock and read-only checks for unrelated users of the workstation."""
from pathlib import Path
import fcntl,os,shutil,subprocess,time

def status_check():
    lock=Path(os.environ['VLA_EXPERIMENT_LOCK'])
    if not lock.is_file() or f':{lock.stat().st_ino} ' in Path('/proc/locks').read_text():
        return 'shared lock busy or missing'
    if Path('STOP').exists():
        return 'stop requested'
    if shutil.disk_usage('.').free < 15*1024**3:
        return 'disk'
    if int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) < 12*1024**2:
        return 'host memory'
    def query(field):
        return subprocess.check_output(['nvidia-smi','--query-'+field,'--format=csv,noheader,nounits'],text=True,timeout=6).strip()
    for line in query('compute-apps=pid').splitlines():
        if not line: continue
        pid=int(line)
        if pid==os.getpid(): continue
        if pid==int(os.environ['VLA_RESIDENT_PID']) and b'lerobot.async_inference.policy_server' in Path(f'/proc/{pid}/cmdline').read_bytes():
            continue
        return 'another GPU process'
    temp,free=map(int,query('gpu=temperature.gpu,memory.free').split(','))
    if temp>83 or free<4096:
        return 'temperature or memory'
    return None

def acquire():
    global handle
    handle=open('checkpoints/run.lock','a+')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check(True)

last=0
def check(force=False):
    global last
    if force or time.monotonic()-last>5:
        why=status_check()
        if why: raise RuntimeError('YIELD '+why)
        last=time.monotonic()
