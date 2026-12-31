"""Read-only checks on the evidence. Exact enumeration of 5-layout bootstrap samples."""
import csv
import json
import hashlib
import itertools
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
from probes import arrays, OUT, MODELS, FEATURES, table, save
from infer import WEIGHTS,MODES

def read(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def layout_intervals():
    idx=np.array(list(itertools.product(range(5),repeat=5)))
    out=[]
    def record(source,task,key,a,b):
        delta=np.array(b)-np.array(a)
        lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
        out.append(dict(source=source,task=task,metric=key,delta_mean=delta.mean(),
                        lower=lo,upper=hi,negative=int((delta<0).sum()),positive=int((delta>0).sum())))
    for name in ('pulse','base','contact'):
        details=json.loads((OUT/(name+'_details.json')).read_text())
        if name=='contact':
            details={'insert66':details}
        for task,info in details.items():
            for k in info['old']['by_layout']['40']:
                a,b=([info[m]['by_layout'][str(i)][k] for i in range(40,45)] for m in MODELS)
                record('probe',task,k,a,b)
    for name in ('counterfactual','sensitivity'):
        rows=read(name)
        for mode in (MODES if name=='sensitivity' else ['paired']):
            for k in (['velocity','torque','tcp_mm','velocity_other','torque_other'] if name=='counterfactual'
                      else ['velocity','torque','tcp_mm','brier']):
                a,b=([float(r[k]) for r in rows if r.get('mode','paired')==mode and r['model']==m and r['group'].startswith('layout')]
                     for m in MODELS)
                assert len(a)==len(b)==5
                record(name,mode,k,a,b)
    table('layout_intervals',out)

def check():
    for p,h in WEIGHTS.values():assert sha(p)==h
    for name,n in {'base':4536,'contact':360,'pulse':800,'fork':480,'timeline':240}.items():
        d=arrays(name)
        assert len(d['h'])==n and np.max(d['g'])<=44
        assert not d['h'][:,-1,6:18].any()
        assert (d['y'][:,:,27].sum(1)==np.minimum(20,80-d['t'])).all()
        for m in MODELS:
            data=arrays(m+'_'+name)
            assert data['pred'].shape==(n,20,16) and data['z'].shape==(n,7,512)
            assert all(np.isfinite(x).all() for x in data.values())
    d=arrays('pulse')
    for t in [24,30]:
        a,b=[(d['positive']==i)&(d['t']==t) for i in (0,1)]
        np.testing.assert_array_equal(d['h'][a,:,6:12],d['h'][b,:,6:12])
        np.testing.assert_array_equal(d['y'][a,:,:6],d['y'][b,:,:6])
        for key in ['k','g','b','angle']:np.testing.assert_array_equal(d[key][a],d[key][b])
    d=arrays('base')
    drag=d['kind']=='drag'
    for j in [1,2]:
        a,b=[drag&(d['b']//4==i) for i in (0,j)]
        np.testing.assert_array_equal(d['h'][a,:,6:12],d['h'][b,:,6:12])
        for field in ['g','k','t']:np.testing.assert_array_equal(d[field][a],d[field][b])
    assert len(read('counterfactual'))==60 and len(read('pair_errors'))==720
    assert len(read('cross'))==24
    for row in read('cross'):
        if row['encoder']!=row['decoder'] or row['group']!='all':continue
        ref=next(r for r in read('counterfactual') if r['model']==row['encoder'] and r['group']=='all')
        for k in ('velocity','torque','velocity_other','velocity_direct','torque_direct','torque_other','tcp_mm'):
            assert abs(float(row[k])-float(ref[k]))<1e-6
    assert len(read('sensitivity'))==252
    for source,tasks in [('base',8),('pulse',2),('contact',1)]:
        tab=read(source+'_probes')
        assert len(tab)==len(FEATURES)*tasks and {r['feature'] for r in tab}==set(FEATURES)
        assert all(np.isfinite(float(v)) for row in tab for k,v in row.items() if k not in ('feature','task') and v)
    for method in ('pca','umap','timeline','coupling'):
        assert (OUT/(method+'.png')).stat().st_size>10000
    for m in MODELS:
        y=arrays(m+'_base')['pred'][arrays('variation_index')['ids']]
        for tag in MODES[1:]:
            v=arrays(m+'_'+tag)['pred']
            assert y.shape==v.shape and np.isfinite(v).all() and abs(v-y).max()>1e-6
    layout_intervals()
    result=dict(status='PASS',train=[0,39],validation=[40,44],untouched=[45,49],
        python=platform.python_version(),packages={k:version(k) for k in ('jax','jaxlib','flax','numpy','scipy','mujoco','scikit-learn','matplotlib','umap-learn')},
        files={f.name:sha(f) for f in sorted(OUT.glob('*')) if f.suffix in ['.json','.csv','.npz','.png'] and f.name!='audit.json'},
        source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py')) if not f.name.startswith('.')},
        upstream={str(f):sha(f) for f in [Path(x) for x in ('route_a/dynamics.py','route_a/pack93.py','route_a/joint89.py','route_a/feedback92.py','scripts/response97/pack97.py','scripts/response97/challenge97.py')]})
    save('audit',result)
    print('PASS',len(result['files']),'files')
if __name__=='__main__':check()
