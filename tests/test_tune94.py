"""Queue-level tests use small inputs only. No CUDA calls."""
import json
from pathlib import Path
import pytest
from route_a import runtime94
from route_a.queue94 import profile, validation_keys, TASKS, command, WINDOWS, EPOCHS
from route_a.report94 import compare, cohort, sha


@pytest.mark.parametrize('cards,batch,steps', [(4,4,34560),(3,6,23040)])
def test_profiles_keep_budget_and_ablations(cards,batch,steps):
    a,b,c,d,e,f = [profile(k,cards) for k in 'ABCDEF']
    for config in (a,b,c,d,e,f):
        assert config['batch']==batch and config['steps']==steps
        assert config['batch']*config['steps']==WINDOWS*EPOCHS
        assert config['batch']*config['eval_batches']==240
        assert config['every']*batch==WINDOWS
        assert config['resume_every']*2==steps
        assert config['windows93'] and config['fixed_final94'] and config['scope']=='full'
        assert config['cards94']==cards and 'control_seven' not in config
    assert a['pi05_base'] and 'physics' not in a and 'loads' not in a
    assert b['fair_joint32'] and b['torque_weight']==.03
    assert c==dict(b,shape93=True) and d==dict(c,physics93=d['physics93'])
    assert e==dict(d,dataset='smooth93',loads='datasets/alicia_m_smooth93/loads')
    assert f==dict(e,recovery93='datasets/alicia_m_recovery93')
    assert '--tiny' not in command('C',Path('sample'),cards)
    assert command('A',Path('sample'),cards,stage='val')[-1]=='40'


def test_balanced_validation_sample():
    keys=[(task+'_00_'+str(i),t) for task in TASKS for i in range(30) for t in (12,24)]
    sample=validation_keys(keys,240)
    for t in TASKS:
        assert sum(k.startswith(t) for k,_ in sample)==40
    with pytest.raises(ValueError):
        validation_keys(keys[:-2]+[('eight_00_0',1),('eight_00_0',2)],240)


def test_idle_cards_and_yield_on_driver_failure_or_foreign_pid(monkeypatch):
    devices=[[str(i),'GPU-'+str(i),'GeForce RTX 4090','49000','0'] for i in range(4)]
    apps=[]
    monkeypatch.setattr(runtime94,'smi',lambda q:devices if q.startswith('gpu=') else apps)
    assert len(runtime94.cards_ready(4))==4
    apps.append(['GPU-1','27'])
    with pytest.raises(runtime94.Yielded):
        runtime94.cards_ready(4)
    assert len(runtime94.cards_ready(4,27))==4
    apps.append(['GPU-2','42'])
    with pytest.raises(runtime94.Yielded):
        runtime94.cards_ready(4,27)
    apps.clear()
    devices[0]=['Unable to determine the device handle for GPU0']
    with pytest.raises(runtime94.Yielded):
        runtime94.cards_ready(3)


def test_common_success_metrics():
    def row(ok,x):
        return dict(success=ok,feedback_boundary=x,command_boundary=x,jerk40_boundary=x)
    before={'a':row(True,3),'b':row(True,6),'c':row(False,6)}
    after={'a':row(True,2),'b':row(False,1),'c':row(True,3)}
    cmp=compare(before,after)
    assert cmp['gained']==cmp['lost']==cmp['common_success']==1
    assert cmp['delta_all']['command_boundary']==-3
    assert cmp['delta_common']['command_boundary']==-1
    with pytest.raises(ValueError):
        compare(before,{'a':row(True,1)})


def test_no_incomplete_reports(tmp_path):
    d=tmp_path/'val'
    d.mkdir()
    (tmp_path/'full').mkdir()
    cfg=tmp_path/'full/config.json'
    cfg.write_text('{}')
    p=dict(mode='intact',rollout_seed=8801,partition='val',paired_noise=True,
           weights='w',dataset='feedback92',config=sha(cfg),mujoco='2.3.7',
           evaluator=sha(Path('route_a/evaluate88.py')))
    (d/'protocol.json').write_text(json.dumps(p))
    (d/'results.json').write_text('[]')
    with pytest.raises(ValueError,match='Missing or duplicated'):
        cohort(tmp_path,'val',profile('A'),'w')
