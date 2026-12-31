"""Build a portable, self-contained report from verified CSVs and figures."""
import base64
import csv
import json
from pathlib import Path

root=Path('outputs/encoder_eval')
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def image(tag,alt):
    encoded=base64.b64encode((root/(tag+'.png')).read_bytes()).decode('ascii')
    return f'<img src="data:image/png;base64,{encoded}" alt="{alt}">'
def grid(header, rows):
    out='<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in header)+'</tr></thead><tbody>'
    for row in rows:out+='<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>'
    return out+'</tbody></table></div>'
def f(value,places=4):
    return f'{float(value):.{places}f}'
def gain(a,b):
    return f'{(float(b)/float(a)-1)*100:+.1f}%'
names={'payload':'轻重载 · 准确率','load_N':'载荷 · MAE (N) ↓','heavy_N':'重载内部 · MAE (N) ↓','damping':'阻尼等级 · 准确率','coupling':'耦合正负 · 准确率',
        'contact':'接触 · 正类 F1','insert66':'插入固定时刻 · 正类 F1','motion':'运动状态 · 宏 F1','command_offset':'指令偏移 · AUC',
        'pulse':'横向外力 · AUC','pulse_lag':'撤力 300 ms · AUC'}
feature_names={'task_time':'任务与时刻','current':'当前角度','command':'历史指令','feedback':'角度与力矩','raw':'原始历史',
               'inputs':'编码器输入','old_global':'旧全局','new_global':'新全局','old':'旧编码器','new':'新编码器'}
modes={'normal':'原始历史','shuffle':'打乱顺序','swap':'成对交换','no_torque':'去力矩','no_command':'去指令通道',
       'short8':'保留 8 步','no_edges':'去全部边','no_cross':'去非对角边','zero_tokens':'物理 token 置零'}
groups={'all':'合计','smooth':'轻重载轨迹','drag':'等强度反向耦合','eight':'画八字','brake':'制动','push':'推块','drawer':'抽屉','wipe':'擦拭','insert':'插入'}
probes={(r['task'],r['feature']):r for s in ('base','contact','pulse') for r in read(s+'_probes')}
def metric(t):
    return {'load_N':'mae','heavy_N':'mae','contact':'f1','insert66':'f1','motion':'macro_f1','command_offset':'auc','pulse':'auc','pulse_lag':'auc'}.get(t,'acc')
def probe_table(cols):
    rows=[]
    for k,v in names.items():
        r=probes[k,'new']
        rows.append([v,r['train']+' / '+r['val']]+[f(probes[k,m][metric(k)],3) for m in cols])
    return grid(['读出项目','训练 / 验证']+[feature_names[m] for m in cols],rows)
cf={(r['group'],r['model']):r for r in read('counterfactual')}
sen={(r['group'],r['model'],r['mode']):r for r in read('sensitivity')}
def pair_table():
    rows=[]
    for key,txt in [('velocity','速度 · 全部'),('velocity_direct','速度 · 被干预轴'),('velocity_other','速度 · 其他轴'),
                    ('torque','力矩 · 全部'),('torque_direct','力矩 · 被干预轴'),('torque_other','力矩 · 其他轴'),('tcp_mm','末端 · mm')]:
        n,a,b=[cf['all',m][key] for m in ('null','old','new')]
        rows.append([txt,f(n,6),f(a,6),f(b,6),gain(a,b),gain(n,b)])
    return grid(['响应差的误差 ↓','预测无变化','旧整套','新整套','新对旧','新对无变化'],rows)
def cross_table():
    rows=[]
    for r in read('cross'):
        if r['group']!='all':continue
        arms={'old':'旧','new':'新'}
        rows.append([arms[r['encoder']],arms[r['decoder']]]+
                    [f(r[k],6) for k in ('velocity_direct','velocity_other','torque_direct','torque_other','tcp_mm')])
    return grid(['编码器','解码器','直接轴速度','其他轴速度','直接轴力矩','其他轴力矩','末端 mm'],rows)
def history_table(g):
    rows=[]
    for tag,label in modes.items():
        a,b=[sen[g,m,tag] for m in ('old','new')]
        rows.append([label,f(a['velocity']),f(b['velocity']),f(a['torque']),f(b['torque']),
                     f(a['tcp_mm'],2),f(b['tcp_mm'],2),f(a.get('brier') or 0) if a.get('brier') else '—',
                     f(b.get('brier') or 0) if b.get('brier') else '—'])
    return grid(['历史处理','旧速度','新速度','旧力矩','新力矩','旧末端','新末端','旧 Brier','新 Brier'],rows)
def intervals():
    rows=[]
    for a in read('layout_intervals'):
        k=a['task']
        if a['source']=='probe' and a['metric']!=metric(k):continue
        if a['source']=='sensitivity' and k!='normal':continue
        label=names[k] if k in names else ('干预差分' if k=='paired' else '正常响应')+' · '+a['metric']
        rows.append([label,f(a['delta_mean'],5),f(a['lower'],5),f(a['upper'],5),a['negative'],a['positive']])
    return grid(['新减旧','均值','2.5%','97.5%','差值为负的布局数','差值为正的布局数'],rows)

CSS="""
*{box-sizing:border-box}body{margin:0;background:#edf2f5;font:16px/1.8 system-ui,'PingFang SC',sans-serif;color:#172f43}main{max-width:1200px;margin:auto;background:white}
header{background:#132c40;color:white;padding:44px 5% 34px}header small{letter-spacing:2px;color:#90d7cb}h1{font-size:clamp(24px,4vw,40px);line-height:1.35;margin:18px 0}
header p{color:#e3ecf1;max-width:940px;margin:0}section{margin:0 5%;padding:32px 0 38px;border-bottom:1px solid #d4dee4}
h2,h3{line-height:1.4;margin:0 0 16px}h2{font-size:24px}h3{margin-top:25px;font-size:18px}strong{color:#06796e}a{color:#03736c;text-decoration:none}
nav{background:#f1f6f8;padding:12px 5%;display:flex;gap:25px;flex-wrap:wrap;font-size:14px;font-weight:600}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}
th,td{padding:9px 10px;text-align:right;border-bottom:1px solid #e1eaef}td:first-child,th:first-child{text-align:left}
th{background:#1f4055;color:white;font-weight:500}tbody tr:nth-child(even){background:#f5f9fb}tr:hover td{background:#e5f5f1}
img{max-width:100%;height:auto;display:block;margin:8px auto}p{margin:12px 0}summary{cursor:pointer;color:#006f65;font-weight:bold;padding:9px 0}
details{margin:15px 0;padding:4px 16px;background:#f5f9fb}aside{padding:14px 20px;background:#eaf6f3;border-left:4px solid #008579;margin:14px 0}
em{font-style:normal;color:#81512e}.small{font-size:14px;color:#526779}.switch input{display:none}.switch label{cursor:pointer;display:inline-block;padding:5px 16px;border:1px solid #d4e0e7;font-size:14px}
.switch input:checked+label{background:#00796d;color:#fff}.panel{display:none}#p:checked~.pc,#u:checked~.um{display:block}
@media print{body{background:white;font-size:11pt}header{background:white;color:#172f43}header p,header small{color:#456}nav,.switch label{display:none}.panel{display:block}tr,img{break-inside:avoid}summary{display:none}th,td{font-size:8pt;padding:4px}th{background:#dde;color:#172f43}}
"""
def report(notes):
    s=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KinChord | 新旧物理编码器配对评测</title><style>{CSS}</style><main>
<header><small>KINCHORD-VLA　 /　冻结物理模型评测　 /　2026.12.31</small>
<h1>物理信息能否被读出，又能否用于预测？</h1><p>{notes['intro']}</p></header>
<nav><a href="#features">01　线性探针</a><a href="#cf">02　反事实响应</a><a href="#hs">03　历史敏感性</a><a href="#viz">04　特征图</a><a href="#limits">复核与边界</a></nav>
<section id="features"><h2>01　冻结编码器，比较相同的线性读出方法</h2>
<p>训练布局 00–39 只用于拟合线性读出器和降维。验证布局 40–44 用于下表，不读取 45–49 的轨迹。比较旧权重 base01 与新权重 retain97 第三轮。此前开发已经看过这五个验证布局。</p>
{probe_table(['task_time','current','command','feedback','raw','inputs','old','new'])}
<p class="small">除载荷 MAE 越低越好，其余分数越高越好。任务与时刻只用于排查标签捷径。原始历史含角度、指令、力矩。编码器输入包括派生节点与边特征。新旧两列使用 7 × 512 个特征。</p>
<aside>{notes['probe']}</aside>
<details><summary>展开全局 token 与全部 token 的对照</summary>{probe_table(['old_global','new_global','old','new'])}</details>
<p>{notes['load']}</p>
<p>常规接触标签来自抽屉、插入、擦拭任务，取上一个 50 ms 区间的平均接触力是否大于 0.01 N。在训练布局检查接触频率后，追加了第 66 步的插入测试。两组在 40 个验证样本上全对，仅用历史指令或当前角度也能全对。</p>
<p>指令偏移来自 recovery93 的主动偏移。横向外力来自单独重放的画八字、制动任务。给同一条指令轨迹附加 2.5 N、持续 200 ms 的工具横向力。在 40 对验证轨迹中，末端偏离中位数在撤力时为 2.15 mm，300 ms 后为 0.079 mm。延迟测试沿用撤力时拟合的读出器。</p>
<p>{notes['force']}</p>
</section>
<section id="cf"><h2>02　改变一个关节的指令，预测反馈变化</h2>
<p>六项任务各 40 对回放。每对保留完全相同的输入历史，在候选指令的一个关节上施加正、负两个方向的 5 步脉冲，单侧峰值 0.004 或 0.008 rad。每个关节 40 对。比较正负指令之间的预测响应差与仿真响应差，取前 5 步。速度单位 rad/s，力矩单位 N·m，末端用三维距离。</p>
{pair_table()}<aside>{notes['fork']}</aside>
<h3>固定解码器，单独更换编码器</h3>{cross_table()}
<p>无论固定哪套解码器，换上新编码器后直接轴速度误差都下降，其他轴的速度误差都增加。用缓存的 7 个 token 重放原搭配，输出与直接前向计算完全相同。交叉组合衡量接口兼容性和表征利用，无法消除组件在预训练阶段共同适配的影响。</p>
<p class="small">同一套压力测试在此前的 GPU 记录中，整体速度和力矩差分误差分别下降约 2.4% 和 3.5%。本次 Linux CPU 重放得到 1.7% 和 3.5%。两次模拟的零变化基线接近一致，模型输出存在数值差异，原因尚未单独定位。所有相对变化均在本次同一后端内计算。</p>
{image('coupling','各关节响应矩阵')}
</section>
<section id="hs"><h2>03　固定未来指令，改变历史信息</h2>
<p>每套模型在相同的 320 个窗口上各跑 9 种条件。240 个来自六项任务的成对轻重载轨迹，80 个来自高阻尼、耦合方向相反的试探。速度、力矩分别取六轴 MAE，末端取平均欧氏距离（mm），Brier 衡量接触概率误差。全部指标越低越好。</p>
{history_table('all')}
<aside>{notes['sens']}</aside>
<details><summary>展开轻重载轨迹与高阻尼耦合轨迹</summary><h3>轻重载轨迹</h3>{history_table('smooth')}<h3>等强度、反向耦合的试探</h3>{history_table('drag')}</details>
<p>打乱顺序时保留最后两行与填充。交换时替换整段配对历史。去指令仅屏蔽编码器内的指令通道，解码器始终使用原样本的候选指令和首步指令差。置零保留解码器结构。遮挡可能制造偏离训练分布的输入，退化幅度不能直接当作部署收益。</p>
</section>
<section id="viz"><h2>04　物理特征如何分布和随时间变化</h2><div class="switch">
<input type="radio" name="m" id="p" checked><label for="p">PCA</label>
<input type="radio" name="m" id="u"><label for="u">UMAP</label>
<div class="panel pc">{image('pca','PCA 验证集投影')}</div><div class="panel um">{image('umap','UMAP 验证集投影')}</div></div>
<p class="small">投影先用训练布局拟合 32 个主成分。PCA 显示前两轴，UMAP 基于 32 维投影再次拟合。高维探针与二维分布回答不同问题。</p>
{image('timeline','抽屉任务各关节表征和物理反馈时间序列')}<p>{notes['timeline']}</p></section>
<section id="limits"><h2>复核与边界</h2>
<p>下表按布局分别计算新减旧，再对 5 个布局取等权平均。穷举有放回的 5⁵ 个布局重采样序列，报告百分位范围。只有五个布局，区间仅描述本批场景波动。非线性指标按布局平均可能与合并表不同。</p>
<details><summary>展开按布局统计的差值和范围</summary>{intervals()}</details>
<p>所有物理模型权重冻结。仅线性探针有拟合。反事实及历史实验使用各自配套的解码器。输入是真实仿真历史，未来指令已给定。没有加载 π0.5 动作专家、执行策略闭环或更新模型权重。</p>
<aside>{notes['conclusion']}</aside>
<p class="small">Linux CPU · MuJoCo 2.3.7 · JAX 0.5.3 · 详细样本索引、分布局结果与校验摘要见附件。</p>
</section></main></html>"""
    (root/'report.html').write_text(s,encoding='utf-8')

if __name__=='__main__':report(json.loads((root/'notes.json').read_text()))
