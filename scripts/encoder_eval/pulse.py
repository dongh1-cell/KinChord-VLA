"""Matched lateral force perturbations. Keep actuator commands byte-identical."""
import numpy as np
from pack import OUT, emit, root, manifest, digest, history, extend_history, labels, TASKS
from route_a.feedback92 import Simulator, WARM

class Pulse(Simulator):
    def start(self,s,load_n):
        self.clock=-WARM
        return super().start(s,load_n)

    def step(self,u,trace=True):
        if trace:
            self.d.xfrc_applied[self.tool,:2]=self.vector if 20<=self.clock<24 else 0.
            self.clock+=1
        return super().step(u,trace)

def build():
    out=[]
    for k in [0,1]:
        task=TASKS[k]
        sim=Pulse(task,render=False)
        try:
            for r in manifest('smooth93'):
                g,b=r['group'],r['branch']
                if g>=45 or r['task']!=task or (b%4+g)%2:continue
                if (OUT/'STOP').exists():raise InterruptedError
                p=root('smooth93')/'episodes'/(r['id']+'.npz')
                assert digest(p)==r['sha256']
                with np.load(p) as f:u=f['sent'][WARM:]
                angle=np.random.default_rng([3101,g,b%4,k]).uniform(0,2*np.pi)
                vector=np.array([np.cos(angle),np.sin(angle)])*2.5
                for j in (0,1):
                    sim.vector=j*vector
                    d,_=sim.run(g,b,mode='replay',replay=u)
                    assert not any(w.number for w in sim.d.warning)
                    np.testing.assert_array_equal(d['sent'][WARM:],u)
                    if j==0:
                        clean=d
                    else:
                        np.testing.assert_array_equal(clean['state'][:WARM+21],d['state'][:WARM+21])
                        np.testing.assert_array_equal(clean['sent'],d['sent'])
                        assert np.max(np.abs(d['state'][WARM+24]-clean['state'][WARM+24]))>1e-6
                    tau=d['interval_nm'].astype('f')
                    for t in ([24] if g<40 else [24,30]):
                        at=WARM+t
                        h=extend_history(history(d,at,tau,d['dynamics'][...,0]),at)[0]
                        y=labels(task,d,tau,at)
                        out.append(dict(h=h,y=y,k=k,g=g,b=b,t=t,positive=j,angle=angle,
                                    mm=np.linalg.norm(d['tcp'][at]-clean['tcp'][at])*1000))
                if len(out)%100==0:print(task,len(out),flush=True)
        finally:sim.close()
    assert len(out)==800
    emit('pulse',out)

if __name__=='__main__':build()
