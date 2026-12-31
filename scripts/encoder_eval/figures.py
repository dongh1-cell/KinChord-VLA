"""Regenerate the figures from the Linux result tables and frozen embeddings."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap,LogNorm
from matplotlib.lines import Line2D
from scipy.special import expit
from probes import OUT, arrays, MODELS, table

font='Noto Sans CJK SC'
if font not in {a.name for a in fm.fontManager.ttflist}: font='Noto Sans CJK JP'
ink='#182e43'
muted='#54697b'
old='#607b9a'
new='#008579'
warm='#d65732'
grey='#dce5ec'
bg='#f4f8fa'
palette=[new,warm,'#7c5fb1','#d09519','#2969b3','#ca6295']
plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'axes.unicode_minus':False,
    'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':ink,
    'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':grey,'text.color':ink,
    'axes.titlecolor':ink,'axes.titleweight':'bold','savefig.facecolor':'white'})
def get(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def finish(f,name):
    f.savefig(OUT/(name+'.png'),dpi=155,facecolor='white')
    plt.close(f)
def title(f,h,s):
    f.text(.05,.94,h,weight='bold',fontsize=19,va='top')
    f.text(.05,.877,s,color=muted,fontsize=11,va='top')

def draw_maps():
    base=arrays('base')
    pulse=arrays('pulse')
    rows=get('base_maps')+get('pulse_maps')
    specs=[
        ('smooth','工具载荷',['轻载','重载'],lambda i:base['b'][i]//4),
        ('drag','阻尼与耦合方向',['低阻','高阻 −','高阻 +'],lambda i:base['b'][i]//4),
        ('contact','最近一次接触',['未接触','接触'],lambda i:int(base['force'][i]>.01)),
        ('smooth','任务',['画八字','制动','推块','抽屉','擦拭','插入'],lambda i:base['k'][i]),
        ('pulse','同指令外力',['无外力','有外力'],lambda i:pulse['positive'][i])]
    for method in ['PCA','UMAP']:
        fig,ax=plt.subplots(2,5,figsize=(16,7.8))
        fig.subplots_adjust(left=.075,right=.97,top=.755,bottom=.18,wspace=.14,hspace=.18)
        title(fig,'物理表征在未参与探针拟合的布局上如何分布',method+' 投影  /  仅在训练布局上拟合，图中每个点为一个验证窗口。各模型与各数据集单独拟合，坐标方向不可跨图比较。')
        for col,(s,label,names,key) in enumerate(specs):
            for r,m in enumerate(MODELS):
                ax0=ax[r,col]
                v=[a for a in rows if a['model']==m and a['method']==method and a['source']==s]
                X=np.array([[float(a['x']),float(a['y'])] for a in v])
                cat=np.array([key(int(a['index'])) for a in v])
                for ci,name in enumerate(names):
                    ix=cat==ci
                    ax0.scatter(*X[ix].T,color=palette[ci],s=20,alpha=.68,linewidth=.35,edgecolor='white',label=name)
                ax0.set(xticks=[],yticks=[],facecolor=bg)
                for edge in ax0.spines.values():edge.set_visible(False)
                if method=='PCA':
                    ax0.text(.97,.03,'两轴 %.1f%%'%(float(v[0]['pca2'])*100),fontsize=8,ha='right',transform=ax0.transAxes,
                        bbox=dict(fc='white',alpha=.86,ec='none',pad=1.5))
                if col==0:ax0.set_ylabel(['旧编码器','新编码器'][r],fontsize=12,labelpad=9)
                if r==0:ax0.set_title(label+'   n='+str(len(X)),fontsize=11,pad=10)
                if r==1:ax0.legend(ncol=min(len(names),3),loc='upper center',bbox_to_anchor=(.5,-.035),
                                    columnspacing=.7,handletextpad=.3,handlelength=1,frameon=False,fontsize=9)
        fig.text(.05,.047,'投影仅用于观察分布。类别能否在新布局上被读出，另用高维特征的线性探针检验。',color=muted)
        finish(fig,method.lower())

def trajectory():
    d=arrays('timeline')
    signals=[]
    for k,task in [(3,'抽屉'),(0,'画八字'),(1,'制动')]:
        ix=d['k']==k
        assert np.array_equal(d['t'][ix],np.arange(80))
        t=d['t'][ix]/20
        c=np.maximum(d['force'][ix],0)
        h=d['h'][ix]
        tau=h[:,-2,12:18]
        variations={}
        probs={}
        for m in MODELS:
            a=arrays(m+'_timeline')
            z=a['z'][ix]
            variations[m]=np.linalg.norm(np.diff(z,axis=0,prepend=z[:1]),axis=-1)/np.maximum(np.linalg.norm(z,axis=-1),1e-8)
            probs[m]=expit(a['pred'][ix,0,15])
        for i in range(len(t)):
            for m in MODELS:
                signals.append(dict(task=task,model=m,t=int(d['t'][ix][i]),time_s=t[i],
                    prev_force_N=c[i] if k==3 else '',tau_norm=np.linalg.norm(tau[i]),
                    next_contact_prob=probs[m][i] if k==3 else '',**{str(j+1):x for j,x in enumerate(variations[m][i])}))
        if k!=3:continue
        fig,axes=plt.subplots(5,1,figsize=(12,9.8),sharex=True,gridspec_kw={'height_ratios':[1,1,1,1.35,1.35]})
        fig.subplots_adjust(left=.155,right=.91,top=.81,bottom=.105,hspace=.24)
        title(fig,'一次抽屉操作中的反馈与表征变化','布局 40  /  轻载分支 0  /  20 Hz  /  每个时刻根据过去的反馈和给定的下一条指令预测接触。')
        axes[0].plot(t,c,color=ink,lw=1.7,label='上一区间平均接触力')
        axes[0].set_ylabel('接触力（N）')
        axes[1].plot(t,np.linalg.norm(tau,axis=1),color=ink,lw=1.7)
        axes[1].set_ylabel('六轴力矩范数\n（N·m）')
        axes[2].step(t,d['y'][ix,0,29],where='post',color=ink,lw=1.1,ls='--',label='下一区间实测')
        for m,label,color in [('old','旧模型',old),('new','新模型',new)]:
            axes[2].plot(t,probs[m],color=color,lw=1.7,label=label)
        axes[2].set_ylabel('预测接触概率')
        axes[2].legend(frameon=False,ncol=3,loc='center right',bbox_to_anchor=(1,.54),fontsize=9)
        for a in axes[:3]:
            a.grid(axis='y',color=grey,alpha=.7)
            a.fill_between(t,0,1,where=c>.01,transform=a.get_xaxis_transform(),color=new,alpha=.055)
        cmap=LinearSegmentedColormap.from_list('z',['#eff6f7','#89d6c3',new,'#173f55'])
        vmax=np.quantile(np.stack(list(variations.values())),.99)
        for m,a,txt in zip(MODELS,axes[3:],['旧编码器','新编码器']):
            im=a.imshow(variations[m].T,aspect='auto',extent=[-.025,3.975,7.5,.5],cmap=cmap,vmin=0,vmax=vmax)
            a.set_yticks([1,2,3,4,5,6,7],['J1','J2','J3','J4','J5','J6','全局'],fontsize=8)
            a.set_ylabel(txt+'\n相邻步变化',labelpad=12)
        cb=fig.colorbar(im,cax=fig.add_axes([.928,.107,.012,.352]),extend='max')
        cb.ax.tick_params(labelsize=8)
        axes[4].set_xlabel('时间（秒）')
        fig.text(.06,.028,'热图为相邻 token 差值的范数除以当前范数，首帧置零，两图共用色阶，超过合并第 99 百分位的值饱和。',color=muted,fontsize=9)
        finish(fig,'timeline')
    table('temporal_signals',signals)

def transfer():
    a=json.loads((OUT/'gain.json').read_text())
    fig,ax=plt.subplots(2,3,figsize=(12.8,9.6))
    fig.subplots_adjust(left=.10,right=.87,top=.785,bottom=.12,wspace=.20,hspace=.25)
    title(fig,'改变一个关节的指令，六个关节怎样响应','240 对反事实回放  /  每行是受扰指令关节，每列是响应关节。每个格为 5 步绝对响应差之和除以绝对指令差之和，再对 40 对样本取均值。')
    cmap=LinearSegmentedColormap.from_list('g',['#f0f6f8','#9cd4ca','#20847e','#18384c'])
    for r,field in enumerate(['velocity','torque']):
        v=[np.array(a[m+'_'+field]) for m in ['truth','old','new']]
        norm=LogNorm(vmin=max(min(np.min(x[x>0]) for x in v),1e-5),vmax=np.max(v))
        for i,x in enumerate(v):
            panel=ax[r,i]
            im=panel.imshow(np.maximum(x,norm.vmin),norm=norm,cmap=cmap)
            for j,k in np.ndindex(x.shape):
                val=x[j,k]
                fmt=('%.2g'%val) if val>=.001 else ('%.0e'%val)
                panel.text(k,j,fmt,ha='center',va='center',fontsize=8,color='white' if norm(max(val,norm.vmin))>.64 else ink)
            joints=[f'J{j+1}' for j in range(6)]
            panel.set_xticks(range(6),joints)
            panel.set_yticks(range(6),joints)
            if r==0:panel.set_title(['MuJoCo 实测','旧编码器与解码器','新编码器与解码器'][i],pad=13)
            if i==0:panel.set_ylabel(['速度响应（1/s）','力矩响应（N·m/rad）'][r],labelpad=12)
        fig.colorbar(im,cax=fig.add_axes([.89,.50 if r==0 else .13,.014,.276]))
    fig.text(.06,.033,'每行图使用相同的对数色阶。非对角元素衡量跨关节的预测响应，不能直接解释为模型注意力或机械臂质量矩阵。',color=muted,fontsize=10)
    finish(fig,'coupling')

if __name__=='__main__':
    import sys
    for mode in sys.argv[1:]:
        {'maps':draw_maps,'timeline':trajectory,'gain':transfer}[mode]()
