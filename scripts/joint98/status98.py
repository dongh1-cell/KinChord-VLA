"""Read-only experiment receipts. Works without JAX."""
from pathlib import Path
from datetime import datetime
import json,statistics,sys
import os
import shutil
os.chdir(Path(__file__).resolve().parent)

def read(path):
    return json.loads(path.read_bytes()) if path.exists() else None
def rows(path):
    with path.open() as f:
        for line in f:
            if line.startswith('{"stage"'):
                try:yield json.loads(line)
                except ValueError:pass
def arm(side):
    root=Path('runs')/side/'full'
    state=read(root/'status.json') or {}
    out=dict(stage=state.get('stage','pending'),step=state.get('step',0))
    cfg=read(root/'config.json')
    if cfg:
        out['init']=cfg['inputs'][cfg['physics']]
        out['params']=cfg['scope']
    out['checkpoint']=(read(root/'restart98.json') or {}).get('step',0)
    out['validation']=[read(p) for p in sorted(root.glob('val_*.json'))]
    logfiles=sorted(Path('logs').glob(side+'_[0-9]*.log'),key=lambda p:p.stat().st_mtime)
    updates={}
    for file in logfiles:
        for r in rows(file):
            if r['stage']=='training':
                updates[r['step']]={k:r[k] for k in ('step','batch_hash','loss','action','encoder_grad','decoder_grad',
                                      'backbone_grad','prefix_grad','lr','seconds','host_update','peakGiB','time')}
    if updates:
        out['first']=updates[1]
        out['last']=updates[max(updates)]
        out['median_sec']=statistics.median([r['seconds'] for r in list(updates.values())[-10:]])
    return out,updates,cfg
def main():
    output=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),queue=read(Path('logs/queue.json')),
                free_disk_gib=round(shutil.disk_usage('.').free/2**30,2))
    queue=output['queue'] or {}
    output['queue_active']=Path('/proc',str(queue.get('pid',-1))).exists()
    output['old'],u,a=arm('old')
    output['new'],v,b=arm('new')
    if a and b:
        def shared(cfg):
            cfg=dict(cfg)
            del cfg['run']
            phys=Path(cfg.pop('physics'))
            cfg['inputs']={k:v for k,v in cfg['inputs'].items() if Path(k).parent!=phys.parent}
            return cfg
        assert shared(a)==shared(b) and a['physics']!=b['physics']
        output['shared_config_match']=True
        common=sorted(u.keys() & v.keys())
        assert all(u[i]['batch_hash']==v[i]['batch_hash'] and u[i]['lr']==v[i]['lr'] for i in common)
        output['logged_batches_matched']=len(common)
    if '--short' in sys.argv:
        print(output['time'],queue)
        for side in ('old','new'):
            s=output[side]
            print(side,s['stage'],s['step'],'stored',s['checkpoint'],'recent_s',round(s.get('median_sec',0),2))
            if s['validation']:print(s['validation'][-1])
    else:
        print(json.dumps(output,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
