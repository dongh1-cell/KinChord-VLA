import ctypes as c
import numpy as np
import jax.numpy as jnp
import jax,optax
lib=c.CDLL('./adam98.so')
lib.adam.argtypes=[c.c_size_t]+[c.c_void_p]*4+[c.c_int]+[c.c_float]*5
lib.adam.restype=None
lib.castbf.argtypes=[c.c_size_t,c.c_void_p,c.c_void_p]
lib.castbf.restype=None

def cast(x):
    y=np.empty(x.shape,dtype=jnp.bfloat16)
    assert x.flags.c_contiguous and x.dtype==np.float32
    lib.castbf(x.size,x.ctypes.data,y.ctypes.data)
    return y

def step_one(p,m,v,g,h,rate):
    assert p.shape==m.shape==v.shape==g.shape and all(a.flags.c_contiguous for a in (p,m,v,g))
    assert p.dtype==m.dtype==v.dtype==np.float32 and g.dtype in (np.float32,jnp.bfloat16)
    lib.adam(p.size,p.ctypes.data,m.ctypes.data,v.ctypes.data,g.ctypes.data,g.dtype==jnp.bfloat16,*h,rate)

def coeff(step,norm,lr):
    return max(1.,norm),1-np.float32(.9)**np.int32(step),1-np.float32(.999)**np.int32(step),lr

def test():
    rng=np.random.default_rng(98)
    p=[rng.normal(size=n).astype(np.float32)*.01 for n in (19,142600)]
    m,v=([np.zeros_like(a) for a in p] for _ in range(2))
    rates=(.2,10.)
    ref=[jnp.array(a.copy()) for a in p]
    schedule=optax.warmup_cosine_decay_schedule(1.e-6,1.e-5,200,34560,1.e-6)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adam(schedule))
    state=tx.init(ref)
    for i in range(10):
        g=[rng.normal(size=x.shape).astype(np.float32)*(.0001 if i%2 else 1.) for x in p]
        expected=g[1].astype(jnp.bfloat16)
        g[1]=cast(g[1])
        np.testing.assert_array_equal(g[1],expected)
        grad=[jnp.asarray(a,dtype=jnp.float32) for a in g]
        changes,state=tx.update(grad,state,ref)
        ref=[x+d*r for x,d,r in zip(ref,changes,rates)]
        h=coeff(i+1,float(optax.global_norm(grad)),float(schedule(i)))
        for a,b,d,e,r in zip(p,m,v,g,rates): step_one(a,b,d,e,h,r)
    err=max(float(np.max(np.abs(np.asarray(a)-b))) for a,b in zip(ref,p))
    print('Adam comparison against Optax, max abs parameter error',err)
    assert err<5e-8
if __name__=='__main__':test()
