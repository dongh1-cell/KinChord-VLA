"""Paired fixed-window validation at a shared step. Run locally on status98 JSON, no JAX."""
from pathlib import Path
import argparse, json, math
keys=('normalized_joint_mae','velocity_mae_rad_s','actuator_mae_nm')
names=('归一化关节 MAE','速度 MAE（rad/s）','力矩 MAE（N·m）')

def extract(s,step):
    if not s['shared_config_match'] or s['logged_batches_matched']<5:
        raise ValueError('Unmatched runs')
    if s['old']['init']==s['new']['init']:
        raise ValueError('Same initialization')
    scores={}
    for side in ('old','new'):
        if s[side]['params']!='full' or s[side]['checkpoint']<step:
            raise ValueError('Missing full model or checkpoint')
        by_step={r['step']:r for r in s[side]['validation']}
        if len(by_step)!=len(s[side]['validation']) or 0 not in by_step or step not in by_step:
            raise ValueError('Missing or duplicate validation step')
        for i in (0,step):
            r=by_step[i]
            if r['windows']!=240 or not all(math.isfinite(r[k]) and r[k]>0 for k in keys):
                raise ValueError('Unverified validation')
            scores[side,i]=r
    return scores

def rows(s,step):
    scores=extract(s,step)
    out=[]
    for k,name in zip(keys,names):
        a,b,c,d=(scores[arm,n][k] for n in (0,step) for arm in ('old','new'))
        out.append(dict(metric=name,key=k,old0=a,new0=b,old=c,new=d,
                        old_change_pct=100*(c/a-1),new_change_pct=100*(d/b-1),
                        initial_difference_pct=100*(b/a-1),difference_pct=100*(d/c-1),
                        difference=d-c,change_of_difference=(d-c)-(b-a)))
    return out

def table(results,step):
    text=[f'| 误差指标 | 旧组第 0 步 | 新组第 0 步 | 旧组第 {step} 步 | 新组第 {step} 步 | 第 {step} 步新组相对旧组 |',
          '|---|---:|---:|---:|---:|---:|']
    for r in results:
        text.append('| {metric} | {old0:.5f} | {new0:.5f} | {old:.5f} | {new:.5f} | {difference_pct:+.2f}% |'.format(**r))
    return '\n'.join(text)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot',type=Path)
    p.add_argument('--step',type=int,default=100)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    s=json.loads(args.snapshot.read_bytes())
    result=rows(s,args.step)
    print(json.dumps(result,ensure_ascii=False,indent=2) if args.json else table(result,args.step))
