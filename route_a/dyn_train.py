"""KinChord-only pretraining. Run after dyn_audit. Checkpoints are atomic and resumable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import flax.serialization as ser
from flax import jax_utils
import jax
import jax.numpy as j
import numpy as np
import optax
from .dynamics import Dynamics,objective,prepare

SEED = 9031
BATCH = 200
PER_EPOCH = 1800
STEPS = 12*PER_EPOCH


def save(path,blob):
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read(root,rehearse):
    if rehearse:
        files = [(0,'train'),(18,'val')]
    else:
        meta = json.loads((root/'manifest.json').read_text())
        if meta['split']!=dict(train=90000,val=5000,test=5000):
            raise ValueError('split')
        files = []
        for i,r in enumerate(meta['shards']):
            expected = {18:'val',19:'test'}.get(i%20,'train')
            if r['id']!=i or r['split']!=expected:
                raise ValueError('split')
            if expected!='test':
                files.append((i,expected))
    train = np.empty((200 if rehearse else 90000,201,92),np.float32)
    val = np.empty((200 if rehearse else 5000,201,92),np.float32)
    counts = {'train':0,'val':0}
    for i,s in files:
        file = root/f'{i:04}.npz'
        if not rehearse and hashlib.sha256(file.read_bytes()).hexdigest()!=meta['shards'][i]['sha256']:
            raise ValueError(file)
        with np.load(file,allow_pickle=False) as f:
            start = counts[s]
            (train if s=='train' else val)[start:start+200] = f['data']
            counts[s] += 200
    if counts!=dict(train=len(train),val=len(val)):
        raise ValueError('incomplete')
    return train,val


def schedule(n,epoch):
    # Cycle through 148 distinct anchors per trajectory, sampling four strata per epoch.
    rng = np.random.default_rng(SEED)
    offset = rng.integers(0,37,(n,4))
    starts = ((offset+epoch*13)%37+37*np.arange(4)).reshape(-1)
    order = np.random.default_rng(SEED+epoch).permutation(n*4)
    return order//4,starts[order]


def windows(data,ids,starts,devices):
    batch = data[ids[:,None],starts[:,None]+np.arange(54)]
    return batch.reshape(devices,-1,54,92)


def main(root,out,smoke,resume):
    rehearse = smoke
    out.mkdir(exist_ok=True,parents=True)
    dev = jax.local_device_count()
    if dev!=4 or jax.default_backend()!='gpu':
        raise RuntimeError('Expected four GPUs')
    model = Dynamics()
    key = jax.random.PRNGKey(SEED)
    lr = optax.warmup_cosine_decay_schedule(1e-6,2e-4,600,STEPS,1e-5)
    tx = optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,weight_decay=.01))
    dummy = prepare(j.zeros((1,54,92)),j.zeros((1,32,6),bool),j.ones(1,bool))
    params = jax.jit(model.init)(key,dummy)['params']
    state = (params,tx.init(params))
    cfg = dict(seed=SEED,devices=dev,batch=BATCH,steps=STEPS,smoke=rehearse,
               params={k:sum(x.size for x in jax.tree.leaves(v)) for k,v in params.items()},
               source={n:hashlib.sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                       for n in ('dyn_train','dynamics')},
               manifest=None if rehearse else hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest())
    print(json.dumps(cfg),flush=True)
    config = out/'config.json'
    if config.exists() and (not resume or cfg!=json.loads(config.read_text())):
        raise ValueError('Use a fresh run or resume the exact configuration')
    save(config,json.dumps(cfg,indent=2).encode())
    start,best = 0,float('inf')
    ckpt = out/'resume.msgpack'
    if resume:
        start,best,state = ser.from_bytes((start,best,state),ckpt.read_bytes())
        print('restored',start,best,flush=True)
    state = jax_utils.replicate(state)
    del params
    train,val = read(root,rehearse)
    print('loaded',len(train),len(val),flush=True)

    def update(state,rows,key):
        p,opt = state
        fn = lambda w:objective(model,w,rows,key,True)
        (_,metrics),grads = jax.value_and_grad(fn,has_aux=True)(p)
        grads = jax.lax.pmean(grads,'rank')
        metrics['norm'] = optax.global_norm(grads)
        updates,opt = tx.update(grads,opt,p)
        return (optax.apply_updates(p,updates),opt),jax.lax.pmean(metrics,'rank')

    update = jax.pmap(update,axis_name='rank',donate_argnums=(0,))
    validate = jax.pmap(lambda p,x:objective(model,p,x,key,False)[1])
    anchors = np.random.default_rng(SEED+1000).integers(0,148,len(val))
    clock = time.monotonic()

    def report(stage,step,m):
        rec = dict(stage=stage,step=step,seconds=round(time.monotonic()-clock,2),
                   **{k:float(np.mean(v)) for k,v in m.items()})
        blob = json.dumps(rec,allow_nan=False)
        print(blob,flush=True)
        save(out/'status.json',blob.encode())
        return rec

    def evaluate(step):
        nonlocal best
        stats = []
        for i in range(0,len(val),BATCH):
            x = windows(val,np.arange(i,i+BATCH),anchors[i:i+BATCH],dev)
            stats.append(jax.device_get(validate(state[0],x)))
        rec = report('validation',step,jax.tree.map(lambda *x:np.mean(x),*stats))
        if rec['loss']<best:
            best = rec['loss']
            host = jax.device_get(jax_utils.unreplicate(state[0]))
            save(out/'best.msgpack',ser.to_bytes(host))
            save(out/'best.json',json.dumps(rec).encode())

    if not start:
        evaluate(0)
    epoch = -1
    end = start+3 if rehearse else STEPS
    for i in range(start,end):
        if (out/'STOP').exists():
            print('stopped',i,flush=True)
            return
        e,b = divmod(i,len(train)*4//BATCH)
        if epoch!=e:
            epoch = e
            order,starts = schedule(len(train),e)
        ix = slice(b*BATCH,(b+1)*BATCH)
        x = windows(train,order[ix],starts[ix],dev)
        state,m = update(state,x,jax.random.split(jax.random.fold_in(key,i+1),dev))
        step = i+1
        if step<=5 or step%25==0 or rehearse:
            report('train',step,jax.device_get(m))
        if step in (25,200) or step%900==0 or step==end:
            evaluate(step)
        if step%900==0 or step==end or step==200:
            host = jax.device_get(jax_utils.unreplicate(state))
            save(ckpt,ser.to_bytes((step,best,host)))
            del host
            print('saved',step,flush=True)
    print('DONE',end,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    main(**vars(parser.parse_args()))
