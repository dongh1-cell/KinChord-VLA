"""Serial matched F training and endpoint simulation. No jobs submitted to other nodes."""
import sys,os,subprocess,time,json,fcntl
from pathlib import Path
import guard98

def event(state,**kw):
    row=dict(state=state,pid=os.getpid(),time=time.time(),**kw)
    print(json.dumps(row),flush=True)
    p=Path('logs/queue.tmp')
    p.write_text(json.dumps(row)+'\n')
    p.replace('logs/queue.json')

def colocation():
    if Path('STOP').exists():
        event('stopped')
        sys.exit(0)
    try:
        reason=guard98.status_check()
        mem=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
        if mem<56*1024**2:reason=reason or 'need 56 GiB available before starting'
    except Exception as e:
        reason=str(e)
    return reason

def submit(label,args):
    while True:
        why=colocation()
        if why:
            event('waiting',task=label,reason=why)
            time.sleep(90)
            continue
        with open('logs/'+label+'.log','ab',buffering=0) as out:
            p=subprocess.Popen([sys.executable,'-Bu',*args],stdout=out,stderr=subprocess.STDOUT)
            event('running',task=label,child=p.pid)
            code=p.wait()
        if code==0:
            event('finished',task=label)
            return
        if code==75:
            event('paused',task=label)
            if not Path('STOP').exists():time.sleep(60)
            continue
        event('error',task=label,code=code)
        sys.exit(code or 1)

def main():
    from verify98 import quick,read,require
    guard=open('logs/queue.lock','a+')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    quick()
    for target in (5,100,5760,11520,17280,23040,28800,34560):
        for side in ('old','new'):
            root=Path('runs')/side/'full'
            meta=root/'restart98.json'
            status=root/'status.json'
            def done():
                if target==34560:
                    return status.exists() and read(status)['stage']=='DONE' and (root/'best.zip').is_file()
                return meta.exists() and read(meta)['step']>=target and (root/'restart98.bin').is_file()
            if not done():
                submit(f'{side}_{target}',['fit98.py',side,str(target)])
                require(done(),f'incomplete {side} {target}')
    for part in ('val','test'):
        for side in ('old','new'):
            root=Path('runs')/side
            if not (root/part/'results.json').exists():
                submit(f'{side}_{part}',['eval98.py',str(root),part])
            require(len(read(root/part/'results.json'))==240,'evaluation rows')
    submit('comparison',['compare98.py'])
    event('done')

if __name__=='__main__':main()
