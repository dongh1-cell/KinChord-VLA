import numpy as np
import jax.numpy as jnp
from collections import Counter

from route_a.motion85 import init_projection, prefix
from route_a.motion_data import SEEDS, plan, required, validation, visual_delta
from route_a.motion_protocol import SCENES, speed
from route_a.motion_report import paired_interval


def test_paired_sampling():
    assert Counter(speed(i) for i in SCENES)=={0.:120,-.04:60,.04:60,-.06:60,.06:60,-.05:40,.05:40}
    req=required()
    assert len(req)==960
    for s in SEEDS:
        small,large=plan(s,False),plan(s,True)
        assert len(small)==len(large)==2400
        assert [(a,t) for a,_,t in small]==[(a,t) for a,_,t in large]
        x,y=({i for _,i,_ in k} for k in (small,large))
        assert len(x)==180 and len(y)==900 and x<y and y.isdisjoint(SCENES)
        assert y.isdisjoint({i for _,i,_ in validation()})
        for task,i,t in small+large+validation():
            assert {t,max(t-4,0)}.issubset(req[task,i])


def test_visual_motion_and_masks():
    old=np.zeros((30,30,3),np.uint8)
    old[3:9,4:10,0]=220
    new=np.roll(old,3,axis=1)
    np.testing.assert_array_equal(visual_delta(old,new,True),[1,0,1,1])
    np.testing.assert_array_equal(visual_delta(old,new,True,"zero"),[0,0,1,1])
    np.testing.assert_array_equal(visual_delta(old,new,False),np.zeros(4))
    np.testing.assert_array_equal(visual_delta(old,np.zeros_like(old),True),[0,0,1,0])
    p=init_projection(42,64)
    x=jnp.array([[1.,0.,1.,1.],[0.,0.,0.,0.]])
    tok,mask,pos=prefix(p,x)
    assert pos=="reserved" and tok.shape==(2,7,64)
    assert mask[0,0] and mask.sum()==1 and not prefix(p,x,False)[1].any()
    assert not tok[:,1:].any()


def test_scene_resampling():
    row=[1,0,1,-1,0,1]
    strata=[0,0,0,1,1,1]
    single=paired_interval([row],strata)
    triple=paired_interval([row]*3,strata)
    assert single["scene_ci95"]==triple["scene_ci95"]
    assert triple["scenes"]==6 and triple["seeds"]==3
