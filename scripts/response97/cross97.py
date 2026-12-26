"""Swap only the encoder or the decoder, using the same frozen validation batch."""
import json
from pathlib import Path
import guard97
guard97.acquire()
from retaincore97 import dataset,evaluate,check,digest
from pack97 import save
from route_a.dyn_eval import restore
import jax, numpy as np
valid=dataset('val')
ref=json.loads(Path('reports/final97.json').read_bytes())
models={}
for title,name in [('base','pretrained/physics01'),('candidate','checkpoints/retain97')]:
    p=Path(name)/'best.msgpack'
    check(digest(p)==ref[title]['sha256'],'checkpoint')
    models[title]=restore(p)
report={}
for enc,dec in [('base','base'),('candidate','base'),('base','candidate'),('candidate','candidate')]:
    guard97.check(True)
    p=dict(models[dec],encoder=models[enc]['encoder'])
    metrics=evaluate(p,valid)
    k='enc_'+enc+'_dec_'+dec
    report[k]=metrics
    print(k,metrics['natural'],flush=True)
for name in ('base','candidate'):
    for key in ('velocity','torque','tcp_mm','brier'):
        a=ref[name]['scores']['natural'][key]
        b=report[f'enc_{name}_dec_{name}']['natural'][key]
        check(abs(a-b)/a<.005,(name,key))
save(Path('reports/cross97.json'),report)
