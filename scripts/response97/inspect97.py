"""Final checkpoint reload, cross-layout diagnostics and task ablations, no optimizer."""
from pathlib import Path
import sys,json,os
import guard97
guard97.acquire()
import numpy as np
from retaincore97 import dataset,evaluate,predict,metrics,check,digest,OUT,BATCH,jax
from pack97 import save,TASKS
from route_a.joint89 import physical_params
from route_a.dyn_eval import restore

def inspect(label,path,expected,valid,stress):
    check(digest(path)==expected,'weights')
    phy=physical_params(path,False)
    sizes={k:sum(x.size for x in jax.tree.leaves(v)) for k,v in phy.items()}
    p=restore(path)
    check(all(np.isfinite(v).all() for v in jax.tree.leaves(p)),'finite')
    scores,out=evaluate(p,valid,True)
    h,y,task,src,_=valid
    g=np.concatenate([np.load(OUT/(k+'-val.npz'),allow_pickle=False)['index'][:,1]
                      for k in dict.fromkeys(src.tolist())])
    source=(src!='replay')&(src!='fork97')
    def take(ix):
        return metrics({k:v[ix] for k,v in out.items()},y[ix])
    groups={str(i):take(source&(g==i)) for i in range(40,45)}
    held={}
    delta={k:scores['natural'][k]-reference['natural'][k] for k in reference['natural']}
    print('reload_diff',label,delta,flush=True)
    a=stress
    pieces=[]
    for i in range(0,len(a['y']),BATCH):
        guard97.check()
        ix=np.arange(i,i+BATCH)%len(a['y'])
        pred,z=predict(p,a['h'][ix],a['y'][ix,:,:6])
        pieces.append(jax.device_get(pred))
    res=jax.tree.map(lambda *xs:np.concatenate(xs)[:len(a['y'])],*pieces)
    for k in sorted(set(a['tag'].tolist())):
        mask=a['tag']==k
        held[k]=metrics({n:v[mask] for n,v in res.items()},a['y'][mask])
    ix=a['tag']=='other_axis'
    check(np.array_equal(a['h'][ix][::2],a['h'][ix][1::2]),'intervention history')
    for k,r in [('velocity',slice(6,12)),('torque',slice(12,18))]:
        truth=a['y'][ix,:5,r]
        error=res[k][ix,:5]-truth
        held['other_axis'][k+'_delta_mae']=float(abs(error[::2]-error[1::2]).mean())
        held['other_axis'][k+'_null_mae']=float(abs(truth[::2]-truth[1::2]).mean())
    state=dict(sha256=expected,modules=sizes,reload_difference=delta,transfer_verified=True,scores=scores,by_group=groups,stress=held)
    print(label,expected,scores['natural'],scores['replay'],flush=True)
    return state

if __name__=='__main__':
    tag=sys.argv[1]
    folder=Path('checkpoints')/tag
    rec=json.loads((folder/'best.json').read_bytes())
    check(rec['epoch']>0 and json.loads((folder/'status.json').read_bytes())['stage']=='DONE','selection')
    z=Path('datasets/diagnostic97.npz')
    check(digest(z)==json.loads(Path('reports/diagnostic97.json').read_bytes())['sha256'],'stress hash')
    with np.load(z,allow_pickle=False) as a: stress={k:a[k] for k in a.files}
    valid=dataset('val')
    frozen=json.loads(Path('reports/frozen.json').read_bytes())
    output=dict(selected=tag,epoch=rec['epoch'],stress=digest(z))
    reference=frozen['scores']
    output['base']=inspect('source',Path('pretrained/physics01/best.msgpack'),frozen['weights'],valid,stress)
    epoch=json.loads((folder/f"epoch{rec['epoch']}.json").read_bytes())
    check(epoch['eligible'] and epoch['sha256']==rec['sha256'],'gate')
    reference=epoch['scores']
    output['candidate']=inspect(tag,folder/'best.msgpack',rec['sha256'],valid,stress)
    save(Path('reports/final97.json'),output)
