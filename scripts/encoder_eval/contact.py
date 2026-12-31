"""Additional shortcut check chosen from TRAIN contact frequencies at fixed task and time."""
from pack import emit, manifest, root, history, extend_history, labels, digest, TASKS
from probes import arrays, metrics, readout, features, table, save
import numpy as np

def pack_fixed():
    rows=[]
    path=root('smooth93')
    t=66
    at=10+t
    for r in manifest('smooth93'):
        if r['task']!='insert' or r['group']>=45:continue
        f=path/'episodes'/(r['id']+'.npz')
        z=path/'loads'/f.name
        assert digest(f)==r['sha256'] and digest(z)==r['load_sha256']
        with np.load(f) as a,np.load(z) as l:
            assert str(l['parent'])==r['sha256']
            tau=l['interval_nm']
            d={k:a[k] for k in ('sent','state','edges','tcp','force500')}
            h=extend_history(history(d,at,tau,l['dynamics'][...,0]),at,l['torque_peak'])[0]
            y=labels('insert',d,tau,at)
            target=int(l['contact'][at-1])
            assert target==int(d['force500'][(at-1)*25:at*25,0].mean()>.01)
            rows.append(dict(h=h,y=y,k=TASKS.index('insert'),g=r['group'],b=r['branch'],t=t,contact=target))
    assert len(rows)==360
    emit('contact',rows)

def evaluate():
    d=arrays('contact')
    g,y=d['g'],d['contact']
    a=g<40
    b=~a
    print('train',np.bincount(y[a]),'val',np.bincount(y[b]))
    rows=[]
    details={}
    for tag,x in features(d,'contact').items():
        pred=readout(x,a,b,y,False)
        s=metrics('f1',pred,y[b])
        print(tag,s)
        rows.append(dict(task='insert66',feature=tag,train=int(a.sum()),val=int(b.sum()),**s))
        details[tag]=dict(by_layout={str(i):metrics('f1',pred[g[b]==i],y[g==i]) for i in range(40,45)})
    table('contact_probes',rows)
    save('contact_details',details)

if __name__=='__main__':
    import sys
    if sys.argv[1]=='pack':pack_fixed()
    else:evaluate()
