"""Stream already-computed dense gradients through a fixed CUDA pinned staging buffer."""
import ctypes as c
import numpy as np
import jax.numpy as jnp
from cpu98 import step_one

class Stream:
    def __init__(self):
        with open('/proc/self/maps') as maps:
            library=next(row.split()[-1] for row in maps if 'libcudart.so' in row)
        self.rt=c.CDLL(library)
        self.ptr=c.c_void_p()
        self.rt.cudaMemcpy.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t,c.c_int]
        self.rt.cudaMallocHost.argtypes=[c.POINTER(c.c_void_p),c.c_size_t]
        self.rt.cudaFreeHost.argtypes=[c.c_void_p]
        self.capacity=64*1024**2
        if self.rt.cudaMallocHost(c.byref(self.ptr),self.capacity):
            raise MemoryError('pinned allocation')
        self.data=np.ctypeslib.as_array((c.c_uint8*self.capacity).from_address(self.ptr.value))
    def close(self):
        if self.ptr.value:
            self.rt.cudaFreeHost(self.ptr)
            self.ptr=c.c_void_p()
    def update(self,p,mu,nu,g,h,rate):
        if g.shape!=p.shape or g.dtype not in (jnp.bfloat16,np.float32):
            raise ValueError('unexpected gradient shape or type')
        layout=g.layout.device_local_layout
        if (layout is None or layout.major_to_minor!=tuple(range(g.ndim)) or getattr(layout,'_tiling',())
              or len(g.devices())!=1 or next(iter(g.devices())).platform!='gpu' or g.nbytes<32768):
            step_one(p,mu,nu,np.asarray(g),h,rate)
            return
        # Called only after block_until_ready on the entire gradient tree. g stays alive here.
        source=g.addressable_data(0).unsafe_buffer_pointer()
        view=self.data.view(g.dtype)
        stride=g.dtype.itemsize
        flat=[a.reshape(-1) for a in (p,mu,nu)]
        for i in range(0,g.size,view.size):
            k=min(view.size,g.size-i)
            err=self.rt.cudaMemcpy(self.ptr,source+i*stride,k*stride,2)
            if err:raise RuntimeError(('cudaMemcpy device to host',err))
            step_one(*(a[i:i+k] for a in flat),view[:k],h,rate)

if __name__=='__main__':
    import guard98,jax
    guard98.acquire()
    rng=np.random.default_rng(98)
    for dtype in (np.float32,jnp.bfloat16):
        g=rng.normal(size=(18,1024,2048)).astype(dtype)
        layout=jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(jax.devices()),('data',)),jax.sharding.PartitionSpec())
        gpu=jax.device_put(g,layout).block_until_ready()
        stream=Stream()
        def init():return [np.zeros(g.shape,np.float32) for _ in range(3)]
        h=(1.234,.1,.001,1e-5)
        original=init()
        step_one(*original,g,h,10.)
        streamed=init()
        stream.update(*streamed,gpu,h,10.)
        assert all(np.array_equal(x,y) for x,y in zip(original,streamed))
        stream.close()
        print('exact update',dtype,flush=True)
