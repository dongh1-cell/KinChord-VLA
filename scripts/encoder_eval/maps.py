"""Fit dimensionality reductions on training layouts, transform only validation rows."""
import sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from probes import arrays,OUT,MODELS,table

def project(name):
    from umap import UMAP
    d=arrays(name)
    frames={'pulse':d['t']==24} if name=='pulse' else {
        'smooth': d['kind']=='smooth',
        'drag':d['kind']=='drag',
        'contact':(d['kind']=='smooth')&(d['k']>=3)}
    rows=[]
    for m in MODELS:
        a=arrays(m+'_'+name)['z']
        # Same preprocessing in each plot. No outcomes or labels enter the fit.
        z=a.reshape(len(a),-1)
        for tag,mask in frames.items():
            train=mask&(d['g']<40)
            test=mask&(d['g']>=40)
            pca=PCA(n_components=32,svd_solver='randomized',random_state=3101)
            pca.fit(z[train])
            u=pca.transform(z[train])
            v=pca.transform(z[test])
            assert np.isfinite(u).all() and np.isfinite(v).all()
            for method,points in [('PCA',v[:,:2]),('UMAP',UMAP(
                    n_neighbors=25,min_dist=.25,n_jobs=1,random_state=3101,
                    transform_seed=3101).fit(u).transform(v))]:
                assert np.isfinite(points).all()
                for i,(x,y) in zip(np.flatnonzero(test),points,strict=True):
                    rows.append(dict(source=tag,model=m,method=method,layout=d['g'][i],
                        episode_branch=d['b'][i],task=d['k'][i],t=d['t'][i],index=i,x=x,y=y,
                        pca2=float(pca.explained_variance_ratio_[:2].sum())))
            print(m,tag,u.shape,v.shape,flush=True)
    table(name+'_maps',rows)

if __name__=='__main__':
    for source in sys.argv[1:]:project(source)
