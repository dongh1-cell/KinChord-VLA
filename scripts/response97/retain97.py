"""Single-GPU continuation of physics01. No pi05 parameters or optimizer imported."""
import argparse,os,sys,json,time,math
from pathlib import Path
import guard97
guard97.acquire()
import numpy as np
import jax, optax
from flax import serialization as ser
from retaincore97 import teacher_targets, dataset,cost,evaluate,SEED,BATCH
from route_a.dyn_train import save as bytesave
from route_a.dyn_eval import restore
from pack97 import check,digest,save

def select(m,baseline):
    # Predeclared validation criterion. Retain the baseline if every candidate fails.
    def ratio(sub,k):
        return m[sub][k]/max(1.e-9,baseline[sub][k])
    eligible=all(ratio('replay',k)<=1.10 for k in ('velocity','torque'))
    eligible=eligible and all(ratio('natural',k)<=1.05 for k in ('velocity','torque','tcp_mm'))
    score=sum(ratio('natural',k)*v for k,v in [('velocity',.30),('torque',.30),('tcp_mm',.15),('brier',.10)])
    score+=.075*(ratio('paired','velocity_delta_mae')+ratio('paired','torque_delta_mae'))
    return float(score),bool(eligible)

def run(args):
    if not args.train or args.epochs not in range(1,7) or not (0<args.peak<=3e-5):
        raise ValueError('Explicit bounded training required')
    check(jax.default_backend()=='gpu' and len(jax.local_devices())==1,'GPU')
    start=time.monotonic()
    base=Path('pretrained/physics01/best.msgpack')
    baseline=json.loads(Path('reports/frozen.json').read_bytes())
    check(baseline['causal'] and baseline['weights']==digest(base)=='a9e4f13d3d1ee7b4be8089254d55c4085829a90d45abc290aa7e11e234683883','frozen preflight')
    out=Path('checkpoints')/args.tag
    check(out.parent==Path('checkpoints') and args.tag.isalnum(),'tag')
    train=dataset('train')
    valid=dataset('val')
    check(baseline['validation']==valid[-1],'validation changed')
    h,y,task,src,hashes=train
    n=len(h)
    steps=math.ceil(n/BATCH)
    plan=dict(seed=SEED,batch=BATCH,steps_per_epoch=steps,epochs=args.epochs,peak=args.peak,
              train=n,val=len(valid[0]),train_sha=hashes,val_sha=valid[-1],model='physics01',
              source={f:digest(Path('route_a')/(f+'.py')) for f in ('dynamics','dyn_train')},
              scripts={f:digest(Path(f+'.py')) for f in ('retaincore97','retain97','guard97')},
              weights=digest(base),params=baseline['params'],smoke=False,devices=1,
              selection='predeclared_validation_with_retention_guard',train_sources={k:int((src==k).sum()) for k in sorted(set(src))})
    out.mkdir(exist_ok=args.resume)
    if args.resume:
        check(json.loads((out/'config.json').read_bytes())==plan,'resume mismatch')
    else:
        save(out/'config.json',plan)
    p=restore(base)
    y=teacher_targets(p,h,y,src)
    learning_rate=optax.warmup_cosine_decay_schedule(args.peak*.1,args.peak,80,steps*args.epochs,args.peak*.1)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(learning_rate,weight_decay=.01))
    state=(p,tx.init(p))
    done,best,number=0,1.,0
    if args.resume:
        done,best,number,state=ser.from_bytes((done,best,number,state),(out/'resume.msgpack').read_bytes())
    state=jax.device_put(state)
    del p
    @jax.jit
    def update(state,h,y,key):
        params,opt_state=state
        loss,g=jax.value_and_grad(cost)(params,h,y,key)
        updates,opt_state=tx.update(g,opt_state,params)
        return (optax.apply_updates(params,updates),opt_state),loss,optax.global_norm(g)
    def report(**k):
        stats=jax.devices()[0].memory_stats()
        stamp=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),seconds=round(time.monotonic()-start,3),
                   peak_bytes=stats.get('peak_bytes_in_use'),**k)
        print(json.dumps(stamp,allow_nan=False),flush=True)
        save(out/'status.json',stamp)
    report(stage='start',step=done*steps,best_epoch=number)
    for epoch in range(done+1,args.epochs+1):
        order=np.random.default_rng(SEED+epoch).permutation(n)
        # Every window once, and a padded final microbatch whose extra rows have no loss.
        losses=[]
        padded=np.resize(order,steps*BATCH)
        for i,ix in enumerate(padded.reshape(steps,BATCH)):
            guard97.check()
            step=(epoch-1)*steps+i+1
            batch_y=y[ix]
            batch_h=h[ix]
            if i==steps-1 and steps*BATCH!=n:
                tail=n% BATCH
                batch_y[tail:,:,27:]=0.
                batch_h[tail:,:,22]=0.
            state,value,norm=update(state,batch_h,batch_y,jax.random.fold_in(jax.random.key(SEED),step))
            loss,gn=map(float,(value,norm))
            check(math.isfinite(loss+gn),'nonfinite update')
            losses.append(loss)
            if i==0 or (i+1)%100==0 or i==steps-1:
                report(stage='train',step=step,epoch=epoch,loss=float(np.mean(losses[-100:])),grad=gn,best_epoch=number)
        guard97.check(True)
        scores=evaluate(state[0],valid)
        score,ok=select(scores,baseline['scores'])
        snapshot=out/f'epoch{epoch}.msgpack'
        host=jax.device_get(state)
        bytesave(snapshot,ser.to_bytes(host[0]))
        sha=digest(snapshot)
        if ok and score<best:
            best,number=score,epoch
            # This is always inside a new directory. Never replace the reference model.
            bytesave(out/'best.msgpack',snapshot.read_bytes())
            save(out/'best.json',dict(epoch=number,step=step,sha256=sha,score=score))
        save(out/f'epoch{epoch}.json',dict(epoch=epoch,step=step,selection_score=score,eligible=ok,sha256=sha,
                                          scores=scores,train_loss=float(np.mean(losses))))
        bytesave(out/'resume.msgpack',ser.to_bytes((epoch,best,number,host)))
        del host
        report(stage='val',step=step,epoch=epoch,validation=score,eligible=ok,best_epoch=number,
               task_v=scores['natural']['velocity'],task_tau=scores['natural']['torque'],
               old_v=scores['replay']['velocity'],old_tau=scores['replay']['torque'])
    report(stage='DONE',step=args.epochs*steps,best_epoch=number,best_score=best)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--train',action='store_true')
    cli.add_argument('--tag',default='retain97')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--epochs',default=3,type=int)
    cli.add_argument('--peak',default=1.0e-5,type=float)
    run(cli.parse_args())
