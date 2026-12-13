"""Editable EJOR visual candidates from local frozen inputs; no model fitting.

Run with the existing graphics interpreter. No SciPy, downloads, or new packages.
All jitter is deterministic display-only vertical displacement of full observations.
"""
from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
for name, sub in [('MPLCONFIGDIR', 'cache'), ('TEMP', 'tmp'), ('TMP', 'tmp')]:
    (HERE / sub).mkdir(exist_ok=True)
    os.environ[name] = str(HERE / sub)
import json, math, hashlib, itertools, re, argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Circle, Wedge
from matplotlib.path import Path as MPath
from matplotlib.text import Text

BLUE, ORANGE, GREEN, PURPLE, RED = '#77ADD3', '#FFB26F', '#7FC97F', '#BFA4D7', '#E76C7E'
PALETTE = [BLUE, ORANGE, GREEN, PURPLE, RED]
PALE = ['#E5EFF8', '#FFEEE2', '#E5F3E4', '#F4EFF8', '#FAE4E6']
GRAY = '#969DA5'
METHODS = ['independent', 'random', 'degree_greedy', 'fee_greedy', 'graph_aware', 'degree3_xor']
MC = dict(zip(METHODS, [GRAY, PURPLE, ORANGE, RED, BLUE, GREEN]))
MN = dict(zip(METHODS, ['Independent', 'Random', 'Degree greedy', 'Fee greedy', 'Graph aware', 'XOR']))
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 8.5, 'text.color': 'black',
    'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
    'axes.edgecolor': '#777777', 'axes.linewidth': .6, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.unicode_minus': True, 'savefig.facecolor': 'white',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
REGISTRY = []
def load(name):
    return json.loads((HERE / 'inputs' / (name + '.json')).read_text(encoding='utf-8'))
PUB = load('PUBLIC_STUDIES')
ORD = load('ORDINAL_AND_COUPLING')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, F): return str(x)
    raise TypeError(type(x).__name__)
def number(x, pos=None):
    if x == 0: return '0'
    if round(x) != 0 and math.isclose(x, round(x), abs_tol=1e-9, rel_tol=1e-12): return str(int(round(x)))
    if abs(x) < .0001 or abs(x) >= 100000:
        a, b = f'{x:.4e}'.split('e')
        return a + 'e' + str(int(b))
    return f'{x:.4f}'
def percent(x, pos=None):
    return number(100*x) + '%'
def axis(ax, x=None, y=None, integerx=False, integery=False):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3, width=.6, pad=3)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(number))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(number))
    if integerx: ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=5))
    if integery: ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=5))
    ax.grid(axis='y', color='#ededed', linewidth=.5, zorder=0)
    if x: ax.set_xlabel(x)
    if y: ax.set_ylabel(y)
def tag(ax, text):
    ax.text(.025, .965, text, ha='left', va='top', transform=ax.transAxes, fontsize=9, color='black')
def legend(fig, handles, ncol=4, y=.02):
    return fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,y),
                      ncol=ncol, frameon=False, handlelength=1.8, columnspacing=1.4,
                      labelcolor='black')
def handle(label, color, marker='o', ls='None', hollow=False):
    return Line2D([], [], label=label, color=color, marker=marker, ls=ls,
                  markersize=4.5, markerfacecolor='white' if hollow else color,
                  markeredgewidth=.8, linewidth=1.2)
def ecdf(ax, values, color, label=None, ls='-', lw=1.5):
    v = np.asarray(values, float)
    assert len(v) and np.isfinite(v).all()
    u, n = np.unique(v, return_counts=True)
    xx = np.r_[u[0], u]
    yy = np.r_[0, np.cumsum(n)/len(v)]
    ax.step(xx, yy, where='post', color=color, lw=lw, ls=ls, label=label)
    return dict(values=v.tolist(), sample_count=len(v))
def diag(ax, x, y):
    lo, hi = min(min(x),min(y)), max(max(x),max(y))
    pad = max((hi-lo)*.09, 1e-5)
    ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad], color='#b0b0b0', lw=.8, ls='--', zorder=0)
    ax.set_xlim(lo-pad,hi+pad); ax.set_ylim(lo-pad,hi+pad*2)
def cloud(ax, values, row, color, width=.28, point_size=2.5, offset=0):
    """Observed sample + empirical quantile spans; no density or confidence claim."""
    v=np.asarray(values,float); assert len(v) and np.isfinite(v).all()
    n=len(v); order=np.argsort(v,kind='stable')
    j=np.empty(n); j[order]=(((np.arange(n)*.61803398875)%1)-.5)*2*width
    ax.scatter(v,row+offset+j,s=point_size,c=color,alpha=.42,edgecolors='none',zorder=2)
    q=np.quantile(v,[0,.05,.25,.5,.75,.95,1])
    ax.plot(q[[1,5]],[row+offset]*2,color=color,lw=1,zorder=3)
    ax.plot(q[[2,4]],[row+offset]*2,color=color,lw=4,solid_capstyle='round',zorder=3)
    ax.scatter([q[3]],[row+offset],s=15,facecolors='white',edgecolors='black',lw=.5,zorder=4)
    return dict(values=v.tolist(), empirical_quantiles=q.tolist())
def save(fig, stem, title, zh, old, family, sources, values, notes):
    assert len(title.split()) <= 20
    fig.canvas.draw()
    for obj in fig.findobj(Text):
        if obj.get_text():
            assert not any(c in obj.get_text() for c in ['•','·','|']), obj.get_text()
            obj.set_color('white' if colors.to_rgba(obj.get_color())[:3] == (1.,1.,1.) else 'black')
            obj.set_fontfamily('Times New Roman')
            assert obj.get_fontsize() >= 8, (stem, obj.get_text(), obj.get_fontsize())
    for ext in ['pdf','svg','png']:
        fig.savefig(FIG/(stem+'.'+ext), dpi=300, bbox_inches='tight', pad_inches=.07)
    (FIG/(stem+'.values.json')).write_text(json.dumps(values,ensure_ascii=False,default=serial,separators=(',',':')),encoding='utf-8')
    entry=dict(id=stem,title=title,theme_zh=zh,current_figures=old,chart_family=family,
               homogeneous_panels=True,sources=sources,notes=notes,
               size_inches=fig.get_size_inches().tolist(),
               files={ext:dict(path='figures/'+stem+'.'+ext,sha256=sha(FIG/(stem+'.'+ext))) for ext in ['pdf','svg','png','values.json']})
    REGISTRY.append(entry)
    disk=HERE/'FIGURE_REGISTRY.json'
    merged={r['id']:r for r in json.loads(disk.read_text(encoding='utf-8'))} if disk.exists() else {}
    merged[stem]=entry
    disk.write_text(json.dumps(sorted(merged.values(),key=lambda r:r['id']),ensure_ascii=False,indent=2),encoding='utf-8')
    plt.close(fig)
    print(stem, title, flush=True)

def public_law(family, batch, method, seed):
    src=PUB['median'] if family=='gf4_xor' else PUB['binary41'] if family=='binary41' else PUB['compact']
    laws=src[batch]['laws']
    if family in ['gf4','binary']: laws=[r for r in laws if r['family']==family]
    a=[r for r in laws if r['method']==method and r.get('seed') in [seed,None]]
    assert len(a)==1,(family,batch,method,seed)
    return a[0]
FAMS=['gf4_xor','gf4','binary','binary41']
FN=['GF4 XOR','GF4 S4','Binary 37','Binary 41']

def observed():
    rows=load('OBSERVED_POINTS')['points']; caps=[50,52,53,56,69,126]
    fig,axs=plt.subplots(2,3,figsize=(6.65,5.45)); fig.subplots_adjust(left=.1,right=.99,bottom=.2,top=.99,wspace=.3,hspace=.32)
    marks={32:'o',128:'s',512:'^'}; vals=[]
    for i,(ax,cap) in enumerate(zip(axs.flat,caps)):
        rs=[r for r in rows if r['case'].startswith(f'netease_c{cap}_')]
        for method in METHODS[1:]:
            for m,mark in marks.items():
                q=[r for r in rs if r['method']==method and f'_m{m}_' in r['case']]
                ax.scatter([r['expected_contact_saving_percent'] for r in q], [r['capacity_saving'] for r in q],
                           s=20,c=MC[method],marker=mark,edgecolors='black',linewidths=.25,alpha=.8,zorder=3)
        axis(ax,integery=True); ax.set_xscale('symlog',linthresh=.01,linscale=.7)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(number))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.axvline(0,c='#888888',lw=.65); ax.axhline(0,c='#888888',lw=.65)
        ax.margins(x=.13,y=.2);tag(ax,f'({chr(97+i)}) Capability {cap}')
        left,right=ax.get_xlim()
        ax.xaxis.set_major_locator(ticker.FixedLocator([v for v in [-1,-.1,0,1,10] if left<=v<=right][::1]))
        ticks=ax.get_xticks().tolist()
        if len(ticks)>3:
            neg=[v for v in ticks if v<0];pos=[v for v in ticks if v>0]
            ax.xaxis.set_major_locator(ticker.FixedLocator((neg[:1] if neg else [])+[0]+(pos[-1:] if pos else [])))
        if i>=3: ax.set_xlabel('Mean participation saving (%)')
        if i%3==0: ax.set_ylabel('Capacity saving (people)')
        vals.extend(rs)
    handles=[handle(MN[m],MC[m]) for m in METHODS[1:]]+[handle(str(m)+' tasks','white',mark) for m,mark in marks.items()]
    for h in handles[-3:]:h.set_markeredgecolor('black')
    legend(fig,handles,4,.015)
    save(fig,'V01_observed_tradeoffs','Observed participation and capacity tradeoffs','真实众包六类任务的均值与容量联合权衡',[12],
         'joint scatter',['OBSERVED_POINTS.json'],vals,
         'All six observed capability groups, both starts and all five candidate methods are retained. Shapes encode 32, 128 and 512 tasks. Horizontal symlog has a 0.01 percentage-point linear neighborhood. Negative and zero savings are observations, not omitted values. Historical answered-worker pairs define fixed two-person subpanels.')

def capacity_ecdfs():
    fig,axs=plt.subplots(2,4,figsize=(6.65,4.55));fig.subplots_adjust(left=.085,right=.99,bottom=.2,top=.99,wspace=.24,hspace=.25)
    vals=[]
    styles=[('canonical',GRAY,':'),('random',PURPLE,'--'),('graph_aware',BLUE,'-')]
    for i,ax in enumerate(axs.flat):
        row,col=divmod(i,4);seed=20261201+row; fam=FAMS[col]
        ind=[r.get('independent_three_capacity',r.get('independent_cap')) for r in (PUB['median'] if fam=='gf4_xor' else PUB['compact'])]
        ecdf(ax,ind,GRAY,'Independent',lw=1.1)
        vals.append(dict(family=fam,start=row+1,method='independent',capacity=ind))
        for method,c,ls in styles:
            v=[public_law(fam,b,method,seed)['capacity'] for b in range(32)]
            ecdf(ax,v,c,ls=ls);vals.append(dict(family=fam,start=row+1,method=method,capacity=v))
        axis(ax,integerx=True);ax.set_ylim(-.04,1.18);ax.set_yticks([0,.5,1]);ax.yaxis.set_major_formatter(ticker.FuncFormatter(percent))
        tag(ax,f'({chr(97+i)}) {FN[col]}\nStart {row+1}')
        if row==1:ax.set_xlabel('Capacity (people)')
        if col==0:ax.set_ylabel('Cumulative batches')
        else:ax.set_yticklabels([])
    legend(fig,[handle('Independent',GRAY,ls='-',marker=''),handle('Canonical',GRAY,ls=':',marker=''),
                handle('Random',PURPLE,ls='--',marker=''),handle('Graph aware',BLUE,ls='-',marker='')],4)
    save(fig,'V02_capacity_distributions','Capacity distributions across design families','四种合法设计与两个起点的八面板容量分布',[15],
         'empirical CDF',['PUBLIC_STUDIES.json'],vals,
         'Each empirical curve uses all 32 fixed MultiPref batches. Both design starts and all methods are shown. Steps represent batch distributions, not confidence bands. All methods use 3 of 4 opinions per task; the independent statistical reference has the same query count.')

def role_coupling():
    d=ORD['coupling'];pairs=d['joint_seed_pairs'];directions=np.asarray(d['directions']);cost=np.asarray(d['route_costs'])
    assert directions.shape==(8,4)
    joint=np.zeros((8,8),int)
    for i,j in pairs:joint[i,j]+=1
    assert len(pairs)==16 and (joint.sum(0)==2).all() and (joint.sum(1)==2).all()
    joined=np.array([list(directions[i])+list(directions[j]) for i,j in pairs])
    assert np.allclose(joined.mean(0),0) and np.allclose(joined.T@joined/16,np.eye(8))
    fig,axs=plt.subplots(1,2,figsize=(6.65,4.0));fig.subplots_adjust(left=.04,right=.96,bottom=.09,top=.99,wspace=.28)
    for k,ax in enumerate(axs):
        links=list(itertools.product(range(8),repeat=2)) if k==0 else pairs
        total=len(links); yc=np.arange(8)[::-1]
        usedL=Counter();usedR=Counter()
        per=.115 if k==0 else .46
        for i,j in links:
            y1=yc[i]-.46+(usedL[i]+.5)*per; y2=yc[j]-.46+(usedR[j]+.5)*per
            usedL[i]+=1;usedR[j]+=1
            verts=[(.15,y1),(.43,y1),(.57,y2),(.85,y2)]
            path=MPath(verts,[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4])
            ax.add_patch(PathPatch(path,lw=72/total,edgecolor=PALETTE[i%5],facecolor='none',alpha=.55 if k else .38))
        for s,x in enumerate([.1,.9]):
            for i,y in enumerate(yc):
                ax.add_patch(plt.Rectangle((x-.018,y-.46),.036,.92,fc=PALETTE[i%5],ec='none'))
                ax.text(x+(-.045 if s==0 else .045),y,str(i+1),ha='right' if s==0 else 'left',va='center',fontsize=8)
        ax.set_xlim(-.04,1.04);ax.set_ylim(-.68,8.12);ax.axis('off')
        ax.text(.05,7.8,f'({chr(97+k)}) '+('Independent' if k==0 else 'Coupled'),fontsize=9)
        ax.text(.1,-.64,'Role A',ha='center');ax.text(.9,-.64,'Role B',ha='center')
    save(fig,'V03_role_alluvial','Coupling two role-specific route laws','独立与耦合角色路线的双面板流向图',[9],
         'weighted alluvial',['ORDINAL_AND_COUPLING.json'],dict(independent_pairs=list(itertools.product(range(8),repeat=2)),coupled_pairs=pairs,route_costs=cost),
         'Each role uses the same eight equiprobable routes on a disjoint five-person, four-task pool. Link width is joint probability, 1/64 or 1/16; all original route marginals remain 1/8. These are two fixed role laws, not 256 independent endpoint choices. Mean contacts remain 23/4 and peak contacts change from 8 to 7; both eight-dimensional second moments equal I8.')

TRAIN_ORDER=['hard','soft','full_votes_reference','independent_one_per_role','covariance_preserving','uniform_resource_projection','minimum_squared_load','minimum_squared_gradient_load','canonical_characters','random_characters','graph_aware_characters']
TRAIN_NAMES=['Hard labels','Soft labels','Full votes','Independent','Moment matched','Uniform projection','Load objective','Gradient objective','Canonical','Random','Graph aware']
def development_matrix():
    fig,axs=plt.subplots(1,2,figsize=(6.65,4.6));fig.subplots_adjust(left=.2,right=.89,bottom=.14,top=.97,wspace=.13)
    matrices=[]; selections=[]
    for s in [20261201,20261202]:
        runs=[next(r for r in PUB['training_research_runs'] if r['method']==m and r['seed']==s) for m in TRAIN_ORDER]
        a=np.array([[1000*(r['history'][0]['development_soft_ce']-q['development_soft_ce']) for q in r['history']] for r in runs])
        matrices.append(a);selections.append([r['selected_step']//32 for r in runs])
    vmax=max(abs(a).max() for a in matrices)
    if min(a.min() for a in matrices)>=0:
        cm=colors.LinearSegmentedColormap.from_list('gain',['white',PALE[0],BLUE]);norm=colors.Normalize(vmin=0,vmax=vmax)
    else:
        cm=colors.LinearSegmentedColormap.from_list('gain',[RED,'white',BLUE]);norm=colors.TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax)
    for i,(ax,a) in enumerate(zip(axs,matrices)):
        mesh=ax.pcolormesh(np.arange(6)-.5,np.arange(12)-.5,a,cmap=cm,norm=norm,edgecolors='white',linewidth=.8,rasterized=False)
        ax.scatter(selections[i],np.arange(11),s=25,facecolors='none',edgecolors='black',lw=.9)
        ax.set_ylim(11.1,-1.25);ax.set_xticks(range(5),[0,32,64,96,128]);ax.set_yticks(range(11),TRAIN_NAMES if i==0 else ['']*11)
        ax.tick_params(length=0);ax.set_xlabel('Update');tag(ax,f'({chr(97+i)}) Seed {i+1}')
        for sp in ax.spines.values():sp.set_visible(False)
    cax=fig.add_axes([.92,.22,.018,.6]);cb=fig.colorbar(mesh,cax=cax);cb.solids.set_rasterized(False);cb.set_label('CE improvement × 1000');cb.ax.yaxis.set_major_formatter(ticker.FuncFormatter(number))
    save(fig,'V04_development_checkpoints','Development performance at every saved checkpoint','二十二次训练的完整检查点矩阵',[20],
         'checkpoint matrix',['PUBLIC_STUDIES.json'],dict(methods=TRAIN_ORDER,seeds=[20261201,20261202],updates=[0,32,64,96,128],ce_gains_times1000=matrices,selected_columns=selections),
         'Every saved checkpoint from all 22 first-wave fits is shown. Cells display initial CE minus checkpoint CE, scaled by 1000; white circles select the actual chosen checkpoint. No interpolated checkpoints or uncertainty estimates are added. Both seeds use the same 256 development pairs from 232 prompts.')

def ordinal_scores():
    methods=['ordinal_mean_full4','ordinal_median_full4','ordinal_median_ind3','ordinal_median_graph3','ordinal_median_compact3']
    names=['Mean 4','Median 4','Independent 3','Graph 256','Graph 128']
    method_colors=[ORANGE,RED,GRAY,BLUE,GREEN]
    refs=['base_lm_sum','base_lm_mean','constant'];refnames=['Base sum','Base mean','Constant']
    fig,axs=plt.subplots(2,2,figsize=(6.65,5.4));fig.subplots_adjust(left=.16,right=.98,bottom=.15,top=.99,wspace=.22,hspace=.3)
    values=[]
    for i,ax in enumerate(axs.flat):
        row,col=divmod(i,2);split=['multipref','helpsteer'][col]; metric=['soft_consensus_ce','consensus_mse'][row]
        for k,m in enumerate(methods):
            for ss,seed in enumerate([20261201,20261202]):
                a=[next(q for q in ORD['model_rows'] if q['split']==split and q['method']==m and q['seed']==seed and q['calibrated']==c)[metric] for c in [0,1]]
                y=k+(-.12 if ss==0 else .12)
                ax.plot(a,[y,y],color=method_colors[k],lw=.9)
                ax.scatter(a,[y,y],s=22,marker='o' if ss==0 else 's',facecolors=['white',method_colors[k]],edgecolors=method_colors[k],lw=.9,zorder=3)
                values.append(dict(split=split,metric=metric,method=m,seed=seed,raw=a[0],calibrated=a[1]))
        for j,m in enumerate(refs):
            v=next(q[metric] for q in ORD['references'] if q['split']==split and q['method']==m)
            ax.scatter(v,5.35+j*.7,s=25,marker='D',facecolors=GRAY,edgecolors='black',lw=.3)
        axis(ax);ax.grid(axis='y',visible=False);ax.set_ylim(7.45,-1.1)
        ax.set_yticks(list(range(5))+[5.35,6.05,6.75],names+refnames if col==0 else ['']*8)
        ax.axhline(4.7,color='#dddddd',lw=.7)
        ax.set_xlabel('Cross entropy' if row==0 else 'Consensus MSE')
        tag(ax,f'({chr(97+i)}) '+('MultiPref' if col==0 else 'HelpSteer2-Preference'))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(3))
    legend(fig,[handle('Raw','black',hollow=True),handle('Calibrated','black'),handle('Seed 1','black','o',hollow=True),handle('Seed 2','black','s',hollow=True)],4,.015)
    save(fig,'V05_ordinal_scores','Ordinal predictions with complete model references','五种训练法两个种子与三个强参照的原始校准得分',[21],
         'calibration dumbbell',['ORDINAL_AND_COUPLING.json'],dict(fits=values,references=ORD['references']),
         'All 40 split-specific fit and calibration records and six reference records are shown. Open markers are raw, filled markers calibrated; segments join the same fitted model and are not intervals. Circle/square encode the two fixed seeds. MultiPref has 505 prompts and HelpSteer2-Preference 176. Reference diamonds are calibrated scores without a sampling-resource claim.')

def ordinal_intervals():
    labels=['Graph 256 vs mean 4','Graph 256 vs median 4','Graph 256 vs independent 3','Graph 128 vs graph 256']
    fig,axs=plt.subplots(2,2,figsize=(6.65,4.75));fig.subplots_adjust(left=.28,right=.98,bottom=.13,top=.99,wspace=.25,hspace=.29)
    vals=[]
    for i,ax in enumerate(axs.flat):
        row,col=divmod(i,2);split=['multipref','helpsteer'][col];key=['ce','mse'][row]
        rs=[r for r in ORD['contrasts'] if r['split']==split]
        for j,r in enumerate(rs):
            mid=r[key+'_gain']*1000;lo,hi=np.array(r[key+'_interval'])*1000
            ax.plot([lo,hi],[j,j],c=PALETTE[j],lw=2)
            ax.scatter(mid,j,s=30,c=PALETTE[j],marker='D' if j==3 else 'o',edgecolors='black',lw=.35,zorder=3)
            vals.append(dict(split=split,metric=key,contrast=j,gain=mid,interval=[lo,hi]))
        axis(ax);ax.grid(axis='y',visible=False);ax.axvline(0,c='#888888',lw=.8,ls='--')
        ax.set_yticks(range(4),labels if col==0 else ['']*4);ax.set_ylim(3.6,-1.1)
        ax.set_xlabel(('CE' if row==0 else 'MSE')+' gain × 1000')
        tag(ax,f'({chr(97+i)}) '+('MultiPref' if col==0 else 'HelpSteer2-Preference'))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
    save(fig,'V06_ordinal_intervals','Paired ordinal prediction contrasts','八个完整序数比较的分指标区间',[22],
         'interval forest',['ORDINAL_AND_COUPLING.json'],vals,
         'The two coordinates are now separate same-type interval panels. Gain is baseline loss minus candidate loss. Graph 256 is the three-query primary design; Graph 128 is a distinct supplementary comparison. CE primary-family intervals are nominal simultaneous 95%; MSE and supplementary intervals retain their original marginal definitions in the attached source records. The prompt bootstrap averages the two selected fits within each prompt; intervals are marginal, not a joint confidence region.')

def public_joint():
    fig,axs=plt.subplots(2,2,figsize=(6.65,5.5));fig.subplots_adjust(left=.095,right=.98,bottom=.16,top=.99,wspace=.23,hspace=.29)
    vals=[]
    for i,(ax,fam) in enumerate(zip(axs.flat,FAMS)):
        base=[r.get('independent_three_capacity',r.get('independent_cap')) for r in (PUB['median'] if fam=='gf4_xor' else PUB['compact'])]
        for j,seed in enumerate([20261201,20261202]):
            y=[public_law(fam,b,'graph_aware',seed)['capacity'] for b in range(32)]
            ax.scatter(base,y,s=26,marker=['o','D'][j],facecolors=BLUE if j==0 else 'white',alpha=.8,edgecolors=BLUE,lw=.7,zorder=3)
            vals.append(dict(family=fam,start=j+1,independent=base,graph_aware=y))
        axis(ax,integerx=True,integery=True);diag(ax,base,[q for r in vals[-2:] for q in r['graph_aware']])
        tag(ax,f'({chr(97+i)}) {FN[i]}');ax.set_xlabel('Independent capacity');ax.set_ylabel('Graph aware capacity')
    legend(fig,[handle('Start 1',BLUE),handle('Start 2',BLUE,'D',hollow=True),handle('Equal capacity',GRAY,'','--')],3)
    save(fig,'V07_public_capacity_pairs','Paired capacity comparisons across coding families','三十二批次逐一配对的容量比较',[6],
         'paired scatter',['PUBLIC_STUDIES.json'],vals,
         'Every point is one of 32 fixed MultiPref batches, with both design starts in each of four families. All comparisons use 3072 opinions over the batch sequence. The dashed diagonal is equality; points are paired, not independent repetitions across design families. The GF4 XOR peak is 83 versus independent 94; no global-optimum claim is inferred.')

def batch_gap_matrix():
    fig,axs=plt.subplots(2,2,figsize=(6.65,5.05));fig.subplots_adjust(left=.14,right=.9,bottom=.14,top=.99,wspace=.14,hspace=.24)
    vals=[]; arrays=[]
    for fam in FAMS:
        base=np.array([r.get('independent_three_capacity',r.get('independent_cap')) for r in (PUB['median'] if fam=='gf4_xor' else PUB['compact'])])
        a=np.array([base-np.array([public_law(fam,b,m,seed)['capacity'] for b in range(32)]) for m,seed in [('canonical',20261201),('random',20261201),('random',20261202),('graph_aware',20261201),('graph_aware',20261202)]])
        arrays.append(a);vals.append(dict(family=fam,capacity_savings=a))
    lo=min(a.min() for a in arrays);hi=max(a.max() for a in arrays)
    if lo>=0:
        cm=colors.LinearSegmentedColormap.from_list('saving',['white',PALE[2],GREEN]);norm=colors.Normalize(vmin=0,vmax=hi)
    else:
        cm=colors.LinearSegmentedColormap.from_list('saving',[RED,'white',GREEN]);norm=colors.TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi)
    for i,(ax,a) in enumerate(zip(axs.flat,arrays)):
        m=ax.pcolormesh(np.arange(33)-.5,np.arange(6)-.5,a,cmap=cm,norm=norm,edgecolors='white',linewidth=.35,rasterized=False)
        ax.set_xlim(-.5,31.5);ax.set_ylim(4.5,-1.25);ax.set_xticks([0,7,15,23,31],[1,8,16,24,32])
        ax.set_yticks(range(5),['Canonical','Random 1','Random 2','Graph 1','Graph 2'] if i%2==0 else ['']*5)
        ax.tick_params(length=0);ax.set_xlabel('Batch');tag(ax,f'({chr(97+i)}) {FN[i]}')
        for sp in ax.spines.values():sp.set_visible(False)
    ca=fig.add_axes([.93,.22,.015,.58]);cb=fig.colorbar(m,cax=ca);cb.solids.set_rasterized(False);cb.set_label('Capacity saving');cb.locator=ticker.MaxNLocator(integer=True,nbins=5);cb.update_ticks()
    save(fig,'V08_batch_capacity_map','Capacity savings for every public batch','全部批次与五种起点策略的容量差矩阵',[14],
         'signed batch matrix',['PUBLIC_STUDIES.json'],vals,
         'Cells are independent capacity minus candidate capacity, in people. All 32 batches, canonical design and both starts of random and graph-aware laws are retained. White means zero; orange-red means an adverse difference. Batches are identifiers, not a time axis, so no sequential trend is implied. The CSV-equivalent JSON retains every integer cell.')

def identity_loads():
    d=load('IDENTITY_LAW');w=np.array(d['counts']);p=np.array([float(F(x)) for x in d['probabilities']])
    assert w.shape[1]==5 and np.all(w.sum(1)==10) and abs(p.sum()-1)<1e-12
    assert np.allclose(p@w,2) and np.allclose(p@(w*(w-1)),18/5)
    fig,axs=plt.subplots(1,5,figsize=(6.65,3.25));fig.subplots_adjust(left=.07,right=.99,bottom=.23,top=.98,wspace=.16)
    vals=[]
    sym=Counter({0:F(1,5),1:F(1,5),3:F(3,5)})
    for i,ax in enumerate(axs):
        named={k:float(sum(p[w[:,i]==k])) for k in range(int(w[:,i].max())+1)}
        assert abs(sum(named.values())-1)<1e-12
        for j,(pmf,c) in enumerate([(sym,ORANGE),(named,BLUE)]):
            for k,v in pmf.items():
                if v:ax.scatter(j,k,s=240*float(v),facecolors=c,edgecolors='black',lw=.4,zorder=3)
        axis(ax,integery=True);ax.set_xticks([0,1],['Sym','Named']);ax.set_xlim(-.6,1.6);ax.set_ylim(-.35,5.15)
        ax.set_yticks(range(5),range(5) if i==0 else ['']*5);tag(ax,f'({chr(97+i)}) Person {i+1}')
        if i==0:ax.set_ylabel('Assigned tasks')
        vals.append(dict(person=i+1,named=named,symmetric=sym))
    legend(fig,[handle('Reviewer symmetric',ORANGE),handle('Identity preserving',BLUE)],2)
    save(fig,'V09_identity_workloads','Identity-specific workload probabilities','异质费用与个人限额下五位评审者的工作量概率',[1],
         'probability bubble',['IDENTITY_LAW.json'],dict(named_law=d,workload_probabilities=vals),
         'Bubble area is exact probability on the same scale in all panels. The named law is one saved attaining witness, not the unique optimizer. Both designs have ten tasks, capacity four and the same one- and two-task inclusion moments. Reviewer-symmetric probabilities average the saved occupancy pattern [0,1,3,3,3] over identities. Fees are [1/2,1,1,2,4]; named expected fee is 19/3 versus 34/5. Symmetry is a constrained comparator, not independent sampling.')

def identity_comparisons():
    rows=[r for r in load('PANEL_GRID')['rows'] if r['fee_exact'] is not None and r['symmetric_fee_exact'] is not None]
    assert len(rows)==174
    assert sum(F(r['fee_exact'])<F(r['symmetric_fee_exact']) for r in rows)==14
    fig,axs=plt.subplots(1,3,figsize=(6.65,3.25));fig.subplots_adjust(left=.09,right=.99,bottom=.23,top=.99,wspace=.3)
    vals=[]
    for i,(ax,fee) in enumerate(zip(axs,['unit','forward','reverse'])):
        rs=[r for r in rows if r['fee']==fee]
        counts=Counter((float(F(r['symmetric_fee_exact'])),float(F(r['fee_exact']))) for r in rs)
        for (x,y),n in counts.items():ax.scatter(x,y,s=13+18*math.sqrt(n),c=PALETTE[i],alpha=.8,edgecolors='black',lw=.45)
        x=[float(F(r['symmetric_fee_exact'])) for r in rs];y=[float(F(r['fee_exact'])) for r in rs]
        axis(ax);diag(ax,x,y);tag(ax,f'({chr(97+i)}) '+['Equal fees','Forward fees','Reverse fees'][i])
        ax.set_xlabel('Symmetric minimum fee')
        if i==0:ax.set_ylabel('Named minimum fee')
        vals.extend(rs)
    legend(fig,[handle('Equal fee',GRAY,'','--')]+[Line2D([],[],ls='None',marker='o',color='black',mfc='white',ms=math.sqrt(13+18*math.sqrt(n)),label=str(n)+(' cell' if n==1 else ' cells')) for n in [1,4,16]],4)
    save(fig,'V10_identity_comparisons','Identity-preserving and symmetric minimum fees','一百七十四个同硬约束比较中的费用优势与持平',[2],
         'frequency scatter',['PANEL_GRID.json'],vals,
         'All 174 cells feasible for both named and optimized reviewer-symmetric laws are included: 14 strict improvements and 160 equal optima. Each comparison fixes tasks, queries, hard staffing budget, individual limits and moments. Coincident cells share a bubble; legend gives its count. Fees and limits remain identity-specific. The diagonal denotes equal optimal fee, not a fitted relationship.')

def panel_regret_density():
    named=load('PANEL_OUTCOMES');ind=[r for r in load('INDEPENDENT_OUTCOMES') if r['method']=='independent']
    lookup={(r['canonical'],r['weight_id'],r['r']):r for r in ind};assert len(named)==len(ind)==42045
    fig,axs=plt.subplots(1,2,figsize=(6.65,3.65));fig.subplots_adjust(left=.09,right=.87,bottom=.16,top=.99,wspace=.24)
    vals=[]
    cm=colors.LinearSegmentedColormap.from_list('frequency',[PALE[0],BLUE,GREEN])
    hbs=[]
    for j,(ax,track) in enumerate(zip(axs,['aesthetics','descriptions'])):
        rs=[r for r in named if r['track']==track]
        x=np.array([lookup[(r['canonical'],r['weight_id'],r['r'])]['expected_regret'] for r in rs])*1000
        named_y=np.array([r['expected_regret'] for r in rs])*1000
        y=named_y-x
        hb=ax.hexbin(x,y,gridsize=28,mincnt=1,bins='log',cmap=cm,linewidths=.2,edgecolors='white',zorder=2)
        hbs.append(hb)
        axis(ax);ax.axhline(0,c='#888888',lw=.65);ax.margins(x=.1,y=.23)
        tag(ax,f'({chr(97+j)}) '+track.capitalize());ax.set_xlabel('Independent regret × 1000')
        if j==0:ax.set_ylabel('Regret difference × 1000')
        vals.append(dict(track=track,independent_regret_times1000=x,named_regret_times1000=named_y,difference_times1000=y,configurations=len(rs)))
    for h in hbs:h.set_clim(1,max(float(q.get_array().max()) for q in hbs))
    ca=fig.add_axes([.91,.22,.018,.57]);cb=fig.colorbar(hb,cax=ca);cb.solids.set_rasterized(False);cb.set_label('Configurations per hexagon')
    cb.ax.yaxis.set_major_formatter(ticker.FuncFormatter(number))
    save(fig,'V11_regret_density','Nonlinear choice effects under matched query budgets','全部配置的基准遗憾与正负选择差异密度',[3,5],
         'hexagonal frequency map',['PANEL_OUTCOMES.json','INDEPENDENT_OUTCOMES.json'],vals,
         'All 42,045 matched asset-panel × fixed-weight × query-budget configurations are retained. Vertical difference is named-law regret minus independent regret. Hexagon color counts configurations on a logarithmic scale; it is not a density estimate or confidence measure. The 79 aesthetics and 80 descriptions panels are grouping units, not 42,045 independent samples. Equal linear score covariance does not imply equal nonlinear choice regret. r=5 zero-regret cells remain at the origin. Independent is a same-query statistical comparator and can violate tight staffing or personal limits.')

def regret_clouds():
    named=load('PANEL_OUTCOMES');all_old=load('INDEPENDENT_OUTCOMES');ind=[r for r in all_old if r['method']=='independent']
    subset=[r for r in all_old if r['method']=='budget_moment']
    lookup={(r['canonical'],r['weight_id'],r['r']):r for r in ind}
    fig,axs=plt.subplots(2,2,figsize=(6.65,6.35));fig.subplots_adjust(left=.1,right=.98,bottom=.12,top=.99,wspace=.2,hspace=.26)
    vals=[]
    for j,ax in enumerate(axs.flat):
        row,col=divmod(j,2);track=['aesthetics','descriptions'][col];sample=named if row==0 else subset
        for r in range(1,6):
            rs=[q for q in sample if q['track']==track and q['r']==r]
            v=np.array([q['expected_regret']-lookup[(q['canonical'],q['weight_id'],r)]['expected_regret'] for q in rs])*10000
            vals.append(dict(method='identity_count_lp' if row==0 else 'budget_moment',track=track,r=r,**cloud(ax,v,r,PALETTE[r-1],point_size=.65,width=.24)))
        axis(ax);ax.axvline(0,c='#888888',lw=.7,ls='--');ax.set_ylim(.4,6.05);ax.set_yticks(range(1,6));ax.set_xlabel('Regret difference × 10000')
        ax.set_xscale('symlog',linthresh=.1,linscale=.8);ax.xaxis.set_major_formatter(ticker.FuncFormatter(number))
        ax.xaxis.set_major_locator(ticker.FixedLocator([-100,-1,0,1,100]));ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        if col==0:ax.set_ylabel('People queried per criterion')
        tag(ax,f'({chr(97+j)}) '+track.capitalize()+'\n'+('Named design' if row==0 else 'Subset design'))
    save(fig,'V12_regret_distributions','Choice regret differences across query budgets','五档查询预算的完整正负遗憾差分布',[3,10],
         'empirical quantile cloud',['PANEL_OUTCOMES.json','INDEPENDENT_OUTCOMES.json'],vals,
         'The top row compares identity-preserving count laws with independent; the bottom row compares the saved compact/subset budget laws with independent. These are different high-order distributions, not interchangeable names. All 42045 configurations for each design are retained at the identical asset panel, weights and budget, with display-only vertical spreading. Difference is coordinated regret minus independent regret. Thick spans are empirical quartiles, thin spans 5th–95th percentiles and open dots medians, not confidence intervals. r=5 is an exact atom at zero. Horizontal symlog is linear within 0.1 units after ×10000 scaling.')

def occupancy_independent(m,p=5):
    counts={0:1}
    for t in range(m):
        nxt=defaultdict(int)
        for k,v in counts.items():nxt[k]+=v*k;nxt[k+1]+=v*(p-k)
        counts=nxt
    return {k:F(v,p**m) for k,v in counts.items() if v}

def native_probabilities():
    rows=load('NATIVE_FRONTIER')['rows'];ms=[2,3,4,5,6,8,10,16];vals=[]
    fig,axs=plt.subplots(1,2,figsize=(6.65,3.7));fig.subplots_adjust(left=.08,right=.98,bottom=.21,top=.99,wspace=.16)
    for j,ax in enumerate(axs):
        for k,m in enumerate(ms):
            if j==0:pmf=occupancy_independent(m)
            else:
                q=min([r for r in rows if r['track']=='aesthetics' and r['tasks']==m],key=lambda r:(F(r['exact_mean']),r['capacity_limit'],r['load_limit']))
                pmf={int(k):F(v) for k,v in q['activation_distribution'].items()}
            assert sum(pmf.values())==1
            for n,p in pmf.items():ax.scatter(k,n,s=210*float(p),c=GRAY if j==0 else BLUE,edgecolors='black',lw=.4,zorder=3)
            vals.append(dict(method='independent' if j==0 else 'exchangeable',m=m,activation_probability=pmf))
        axis(ax,integery=True);ax.set_yticks(range(1,6));ax.set_xticks(range(8),ms);ax.set_ylim(.5,6.15);ax.set_xlim(-.65,7.6);ax.set_xlabel('Tasks per session')
        if j==0:ax.set_ylabel('Active people')
        tag(ax,f'({chr(97+j)}) '+['Independent','Exchangeable'][j])
    handles=[Line2D([],[],marker='o',ls='None',color='black',mfc='white',ms=math.sqrt(210*v),label=number(v)) for v in [.1,.5,1]]
    legend(fig,handles,3)
    save(fig,'V13_native_occupancy','Complete activation distributions in five-person cohorts','八种任务规模下五人队列的完整激活人数概率',[4],
         'probability bubble',['NATIVE_FRONTIER.json'],vals,
         'Bubble area is probability, with identical size scaling in both panels. Independent occupancy is derived by the exact five-worker occupancy recurrence; exchangeable distributions use the certified minimum-mean cells, with the lowest available hard capacity and load bound among mean-optimal cells. All eight registered task sizes include the no-mean-gain m=2 boundary. Session activation events are distinct from unique people across sessions.')

def session_distributions():
    fig,axs=plt.subplots(2,2,figsize=(6.65,5.1));fig.subplots_adjust(left=.09,right=.98,bottom=.17,top=.99,wspace=.18,hspace=.28)
    vals=[]
    for r in range(1,6):
        combos=list(itertools.combinations(range(5),r));rts=np.array(list(itertools.product(range(len(combos)),repeat=5)),dtype=np.int16)
        W=np.zeros((len(rts),5),int)
        for t in range(5):
            for v in range(5):W[:,v]+=np.array([v in c for c in combos],int)[rts[:,t]]
        independent=Counter(zip((W>0).sum(1).tolist(),W.max(1).tolist()))
        independent={k:F(v,len(rts)) for k,v in independent.items()}
        d=load('BUDGET_'+str(r));coord=defaultdict(F)
        for q in d['routes']:
            w=np.bincount([v for a in q['route'] for v in a],minlength=5)
            coord[(int((w>0).sum()),int(w.max()))]+=F(q['integer_weight'],d['denominator'])
        assert sum(independent.values())==sum(coord.values())==1
        for method,pmf in [('independent',independent),('subset',coord)]:
            for metric in [0,1]:
                j=(0 if method=='independent' else 2)+metric;ax=axs.flat[j]
                marg=defaultdict(F)
                for k,v in pmf.items():marg[k[metric]]+=v
                for y,p in marg.items():ax.scatter(r,y,s=260*float(p),c=GRAY if method=='independent' else GREEN,edgecolors='black',lw=.4,zorder=3)
                vals.append(dict(method=method,r=r,metric=['active_people','maximum_load'][metric],probabilities=marg))
    for i,ax in enumerate(axs.flat):
        axis(ax,integerx=True,integery=True);ax.set_xticks(range(1,6));ax.set_yticks(range(1,6));ax.set_xlim(.45,5.55);ax.set_ylim(.5,6.15)
        ax.set_xlabel('People queried per task');ax.set_ylabel('Active people' if i%2==0 else 'Maximum personal load')
        tag(ax,f'({chr(97+i)}) '+('Independent' if i<2 else 'Subset coordinated'))
    legend(fig,[Line2D([],[],marker='o',ls='None',color='black',mfc='white',ms=math.sqrt(260*v),label=number(v)) for v in [.1,.5,1]],3)
    save(fig,'V14_staffing_load_probabilities','Activation and workload distributions across query budgets','五档排名束预算的预留人数和个人负荷完整概率',[11],
         'probability bubble',['BUDGET_1.json','BUDGET_2.json','BUDGET_3.json','BUDGET_4.json','BUDGET_5.json'],vals,
         'Exact marginal distributions are derived from all saved subset-law routes and all independent r-subset assignments to five tasks on five reviewers. The largest independent enumeration has 100000 assignments, without new labels or model evaluation. Bubble area is probability and white space zero. A query is one ranking bundle, not a single derived pair. The independent law is a same-budget statistical reference; its maximum personal workload can exceed the coordinated hard limit.')

def graph_computation():
    rows=load('GRAPH_RECORDS');lookup={(r['case_id'],r['seed'],r['fee_scenario']):r for r in rows if r['method']=='independent'}
    fig,axs=plt.subplots(2,3,figsize=(6.65,5.3));fig.subplots_adjust(left=.11,right=.99,bottom=.16,top=.99,wspace=.27,hspace=.28)
    vals=[]
    for i,(ax,method) in enumerate(zip(axs.flat,METHODS)):
        rs=[r for r in rows if r['method']==method and r['fee_scenario']=='unit']
        for source,marker in [('netease','o'),('enron_proxy','s'),('synthetic_enron_fitted','^')]:
            q=[r for r in rs if r['source']==source]
            x=[r['end_to_end_policy_seconds'] for r in q]
            y=[100*(1-r['expected_fee']/lookup[(r['case_id'],r['seed'],r['fee_scenario'])]['expected_fee']) for r in q]
            ax.scatter(x,y,s=15 if source=='netease' else 32,c=MC[method],marker=marker,alpha=.66,edgecolors='black',lw=.25,zorder=3)
            vals.extend(dict(case=r['case_id'],seed=r['seed'],method=method,source=source,seconds=a,mean_fee_saving_percent=b) for r,a,b in zip(q,x,y))
        axis(ax);ax.set_xscale('log');ax.xaxis.set_major_formatter(ticker.FuncFormatter(number));ax.set_yscale('symlog',linthresh=.01,linscale=.7);ax.yaxis.set_major_formatter(ticker.FuncFormatter(number))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter());ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        if method=='independent':ax.set_ylim(-.1,.15);ax.set_yticks([-.1,0,.1])
        ax.axhline(0,c='#888888',lw=.6);ax.margins(x=.2,y=.22);tag(ax,f'({chr(97+i)}) {MN[method]}')
        if i>=3:ax.set_xlabel('End to end seconds')
        if i%3==0:ax.set_ylabel('Expected fee saving (%)')
    legend(fig,[handle('Observed NetEase pairs','white','o'),handle('Enron proxy','white','s'),handle('Fitted synthetic','white','^')],3)
    for lg in fig.legends:
        for h in lg.legend_handles:h.set_markeredgecolor('black')
    save(fig,'V15_computation_tradeoffs','Computation and expected cost across all application graphs','一百五十五个应用拓扑中全部方法的计算费用权衡',[7],
         'computation scatter',['GRAPH_RECORDS.json'],vals,
         'All 155 application inputs and both starts are included under unit activation fees. Horizontal position is saved end-to-end construction, validation and output time, not route-draw time or a newly measured benchmark. Vertical differences use the matching independent expected fee. Both zero and adverse savings remain. The vertical symlog linear neighborhood is 0.01 percentage points; horizontal time is logarithmic. Shapes distinguish historical worker-task pairs, a social-network proxy and fitted synthetic topology.')

def screening_distributions():
    rows=load('GRAPH_RECORDS');vals=[]
    fig,axs=plt.subplots(1,2,figsize=(6.65,3.9));fig.subplots_adjust(left=.1,right=.99,bottom=.28,top=.99,wspace=.24)
    for i,(ax,fee) in enumerate(zip(axs,['unit','fixed_hash_fee'])):
        for method in METHODS:
            q=[r for r in rows if r['fee_scenario']==fee and r['method']==method]
            v=[100*max(0,r['expected_fee']-r['weighted_lower_bound'])/r['expected_fee'] for r in q]
            ecdf(ax,v,MC[method],ls='--' if method=='random' else '-',lw=1.1)
            vals.append(dict(fee=fee,method=method,opportunity_bound_percent=v))
        axis(ax);ax.set_xscale('symlog',linthresh=.01,linscale=.7);ax.xaxis.set_major_formatter(ticker.FuncFormatter(number))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(percent));ax.set_yticks([0,.25,.5,.75,1]);ax.set_ylim(-.03,1.15)
        ax.set_xlabel('Remaining fee opportunity bound (%)');tag(ax,f'({chr(97+i)}) '+['Equal fees','Heterogeneous fees'][i])
        if i==0:ax.set_ylabel('Cumulative runs')
    legend(fig,[handle(MN[m],MC[m],marker='',ls='--' if m=='random' else '-') for m in METHODS],3,.01)
    save(fig,'V16_certified_opportunity','Remaining cost opportunity after certified construction','全部候选律的事前可证费用改进空间分布',[8],
         'empirical CDF',['GRAPH_RECORDS.json'],vals,
         'Each method curve contains 155 inputs × two starts, not independent datasets. The horizontal value is candidate expected fee minus the certified degree-moment lower bound, divided by that candidate fee; it bounds further improvement but does not prove it is achievable. This denominator differs from the tolerance grid normalized by independent fee. A candidate is eligible for stopping only when it also meets the selected hard capacity. Logarithmic tails retain all runs; symlog is linear within 0.01 percentage points.')

def order_clouds():
    rows=load('ORDER_REPLAY');vals=[]
    fig,axs=plt.subplots(1,2,figsize=(6.65,4.4));fig.subplots_adjust(left=.1,right=.98,bottom=.17,top=.99,wspace=.2)
    for j,(ax,scope) in enumerate(zip(axs,['MultiPref','Community'])):
        for s,size in enumerate([16,32,64]):
            for k,method in enumerate(['canonical','random','graph']):
                v=[r['independent_cap']-a['capacity'] for r in rows if r['scope']==scope and r['size']==size for a in r['laws'] if a['method']==method]
                assert v,(scope,size,method)
                vals.append(dict(scope=scope,size=size,method=method,**cloud(ax,v,s*3+k,[GRAY,PURPLE,BLUE][k],width=.19,point_size=5)))
        axis(ax,integerx=True);ax.axvline(0,c='#888888',lw=.7,ls='--');ax.set_yticks([1,4,7],[16,32,64]);ax.set_ylim(-.6,10);ax.set_xlabel('Capacity saving (people)')
        if j==0:ax.set_ylabel('Tasks per batch')
        tag(ax,f'({chr(97+j)}) {scope}')
    legend(fig,[handle('Canonical',GRAY),handle('Random',PURPLE),handle('Graph aware',BLUE)],3)
    save(fig,'V17_order_workload_clouds','Capacity savings across batch sizes and orders','两类公开面板六百七十二批次的批大小与排序敏感性',[13],
         'empirical quantile cloud',['ORDER_REPLAY.json'],vals,
         'All 3360 legal-law records from 672 batches are shown, including zero and negative savings, two fixed task orders and both random/design starts. Thick spans are empirical quartiles and thin spans 5th–95th percentiles, not confidence intervals. Within each batch-size band, the three vertically separated method clouds share the same batch size; vertical spreading encodes no additional measurement. The two sources retain their original four-person panels and 3-of-4 query contract.')

def public_gain_clouds():
    fig,axs=plt.subplots(1,2,figsize=(6.65,3.9));fig.subplots_adjust(left=.12,right=.99,bottom=.18,top=.99,wspace=.23)
    vals=[]
    for i,(ax,scope) in enumerate(zip(axs,['MultiPref','Community'])):
        for j,method in enumerate(['canonical','random','graph_aware']):
            v=[]
            if scope=='MultiPref':
                for b,r in enumerate(PUB['median']):
                    for seed in ([20261201] if method=='canonical' else [20261201,20261202]):v.append(r['independent_three_capacity']-public_law('gf4_xor',b,method,seed)['capacity'])
            else:
                for r in PUB['community']:
                    for law in r['laws']:
                        if law['method']==method:v.append(r['independent_capacity']-law['capacity'])
            vals.append(dict(scope=scope,method=method,**cloud(ax,v,j,[GRAY,PURPLE,BLUE][j],point_size=10,width=.23)))
        axis(ax,integerx=True);ax.axvline(0,c='#888888',lw=.7,ls='--');ax.set_yticks(range(3),['Canonical','Random','Graph aware'] if i==0 else ['']*3);ax.set_ylim(-.6,3);ax.set_xlabel('Capacity saving (people)');tag(ax,f'({chr(97+i)}) {scope}')
    save(fig,'V18_public_gain_distributions','Complete public-panel capacity gain distributions','固定原始批次下的完整容量收益分布',[16],
         'empirical quantile cloud',['PUBLIC_STUDIES.json'],vals,
         'All original 32 MultiPref and 64 Community batches and every applicable fixed start are retained. Canonical is counted once per batch. The cloud spans display quantiles, not confidence intervals; spreading prevents coincident integer gains from hiding counts. Community can have local savings while its full-sequence peak remains 96, which is certified optimal under the same moment contract.')

def learning_violins():
    linear=load('LINEAR');logistic=load('LOGISTIC')['rows'];vals=[]
    fig,axs=plt.subplots(2,2,figsize=(6.65,5.3));fig.subplots_adjust(left=.11,right=.99,bottom=.17,top=.99,wspace=.27,hspace=.3)
    for i,ax in enumerate(axs.flat):
        row,col=divmod(i,2);model=['criterion_head','generator_only'][col]
        for r in range(1,6):
            for j,method in enumerate(['independent','moment']):
                if row==0:v=np.array([q['fits'][model]['external-replay'] for q in linear if q['r']==r and q['method']==method])
                else:
                    m=['criterion','generator_pair_only'][col]
                    v=np.array([q['losses']['external-replay']['ce'] for q in logistic if q['r']==r and q['method']==method and q['model']==m])
                assert len(v)==20
                pos=r+[-.16,.16][j];c=[GRAY,GREEN][j]
                # Twenty actual fits support a visual density; constant samples are atoms.
                if np.ptp(v)>1e-13:
                    vv=ax.violinplot([v],positions=[pos],widths=.29,showmeans=False,showextrema=False,bw_method='scott',points=80)
                    for body in vv['bodies']:body.set_facecolor(c);body.set_edgecolor(c);body.set_alpha(.45)
                ax.scatter(pos+np.linspace(-.085,.085,20),np.sort(v),s=6,c=c,edgecolors='black',lw=.2,zorder=3)
                ax.scatter([pos],[v.mean()],s=16,marker='D',c='white',edgecolors='black',lw=.5,zorder=4)
                vals.append(dict(model=model,loss='MSE' if row==0 else 'CE',r=r,method=method,values=v))
        axis(ax,integerx=True);ax.set_xticks(range(1,6));ax.set_xlim(.5,5.5);ax.margins(y=.23)
        tag(ax,f'({chr(97+i)}) '+['Criterion head','Generator head'][col])
        ax.set_xlabel('People queried per criterion');ax.set_ylabel('External MSE' if row==0 else 'External cross entropy')
        ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
    legend(fig,[handle('Independent',GRAY),handle('Subset coordinated',GREEN),handle('Mean','black','D',hollow=True)],3)
    save(fig,'V19_learning_distributions','Grouped prediction performance across repeated collection runs','线性与逻辑预测头四百次拟合的完整种子分布',[17,18],
         'violin with observed fits',['LINEAR.json','LOGISTIC.json'],vals,
         'Every violin uses 20 observed collection seeds at a fixed query budget and head; points are the actual external-replay fit losses and white diamonds their means. Density is a Scott-bandwidth display summary, not uncertainty or an additional sample. Constant samples are shown as atoms. Top panels use 400 saved linear-head fits; bottom panels 400 saved logistic fits. A fixed ridge solution preserves parameter covariance and quadratic risk under the linear contract; the nonlinear CE endpoints are evaluated results, not a consequence of that guarantee. Rankings are reused across optimization epochs, without charging additional queries.')

def realized_collection():
    rows=load('LINEAR');lookup={(q['r'],q['seed'],q['method']):q for q in rows};vals=[]
    fig,axs=plt.subplots(1,2,figsize=(6.65,4.05));fig.subplots_adjust(left=.1,right=.99,bottom=.17,top=.99,wspace=.26)
    for i,(ax,key) in enumerate(zip(axs,['session_contact_events','maximum_personal_session_load'])):
        for r in range(1,6):
            seeds=sorted({q['seed'] for q in rows if q['r']==r});yy=r+(np.arange(20)-9.5)*.022
            for y,s in zip(yy,seeds):
                a=lookup[(r,s,'independent')][key];b=lookup[(r,s,'moment')][key]
                ax.plot([a,b],[y,y],c=PALETTE[r-1],lw=.65,alpha=.65)
                ax.scatter([a,b],[y,y],s=9,facecolors=['white',PALETTE[r-1]],edgecolors=PALETTE[r-1],lw=.6,zorder=3)
                vals.append(dict(metric=key,r=r,seed=s,independent=a,coordinated=b))
        axis(ax,integerx=True);ax.grid(axis='y',visible=False);ax.set_ylim(.45,6.0);ax.set_yticks(range(1,6));tag(ax,f'({chr(97+i)}) '+['Session contacts','Personal workload'][i])
        ax.set_xlabel('Participation events' if i==0 else 'Maximum tasks per person')
        if i==0:ax.set_ylabel('People queried per criterion')
    legend(fig,[handle('Independent','black',hollow=True),handle('Subset coordinated','black')],2)
    save(fig,'V20_realized_collection','Paired participation events in repeated collection runs','二十个固定种子逐一配对的实际回放参与与工作量',[17],
         'paired workload dumbbell',['LINEAR.json'],vals,
         'All 100 independent/coordinated seed pairs use the same registered training tasks and r ranking bundles per criterion. Open and filled endpoints belong to the same collection seed; links are not confidence intervals. The left panel sums session activation events, distinct from unique identities. The right panel is the maximum observed personal session workload, not a measured human working duration. r=5 equal values are retained. For r=2, the identical 614-bundle budget gives average session events 284.6000 versus 247.3000.')

def neural_agreement():
    d=load('NEURAL');methods=['b32_independent_one_per_role','b32_random_characters','b32_graph_aware_characters','base_lm_sum','base_lm_mean','constant']
    names=['Independent','Random','Graph aware','Base sum','Base mean','Constant'];cc=[GRAY,PURPLE,BLUE,ORANGE,GREEN,RED]
    fig,axs=plt.subplots(1,2,figsize=(6.65,3.95));fig.subplots_adjust(left=.18,right=.99,bottom=.18,top=.99,wspace=.18);vals=[]
    for i,ax in enumerate(axs):
        for j,m in enumerate(methods):
            rs=[r for r in d['individual'] if r['method']==m and r['calibrated']==i]
            v=[r['human_vote_agreement'] for r in rs]
            if not v:v=[r['human_vote_agreement'] for r in d['aggregate'] if r['method']==m and r['calibrated']==i]
            assert v
            ax.plot([min(v),max(v)],[j,j],c=cc[j],lw=2)
            for k,x in enumerate(v):ax.scatter(x,j,s=27,marker='o' if k==0 else 's',facecolors=cc[j] if i else 'white',edgecolors=cc[j],lw=1,zorder=3)
            vals.append(dict(calibrated=i,method=m,agreement=v))
        axis(ax);ax.grid(axis='y',visible=False);ax.axvline(.5,c='#aaaaaa',lw=.7,ls='--');ax.set_yticks(range(6),names if i==0 else ['']*6);ax.set_ylim(5.65,-1.1);ax.set_xlim(.405,.55)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(4));ax.set_xlabel('Human vote agreement');tag(ax,f'({chr(97+i)}) '+['Raw','Calibrated'][i])
    legend(fig,[handle('Seed 1','black','o',hollow=True),handle('Seed 2','black','s',hollow=True)],2)
    save(fig,'V21_neural_agreement','Neural preference agreement with all fixed references','原始与预注册校准神经偏好的一致率及完整强参照',[18],
         'seed range plot',['NEURAL.json'],dict(points=vals,paired_contrasts=d['comparisons_report']),
         'The two states retain all fitted methods and all three reference predictors on the same 1024 prompts and 3367 judgments. Markers show the two fixed training seeds; a horizontal segment is their range, not a confidence interval. Reference predictors have a single score. Agreement is with observed human votes, not an objective truth label. Calibrated graph minus independent is −0.9001 percentage points with descriptive 95% interval [−1.9482,0.1449]; the raw contrast is +0.5973 [−0.9521,2.1615]. These do not establish equivalence within 0.1 percentage points.')

def selected_final():
    fig,axs=plt.subplots(1,2,figsize=(6.65,4.7));fig.subplots_adjust(left=.23,right=.99,bottom=.18,top=.99,wspace=.19);vals=[]
    for i,ax in enumerate(axs):
        for j,m in enumerate(TRAIN_ORDER):
            q=next(r for r in PUB['training_research_runs'] if r['method']==m and r['seed']==20261201+i)
            init=q['history'][0]['development_soft_ce'];sel=next(v for v in q['history'] if v['step']==q['selected_step']);fin=q['history'][-1]
            a,b=[1000*(init-v['development_soft_ce']) for v in [sel,fin]]
            ax.plot([a,b],[j,j],c=BLUE,lw=1)
            ax.scatter(a,j,s=23,facecolors='white',edgecolors=BLUE,lw=1,zorder=4);ax.scatter(b,j,s=14,c=GREEN,marker='D',edgecolors='black',lw=.25,zorder=3)
            if q['selected_step']!=128:ax.annotate(str(q['selected_step']),(a,j),xytext=(4,5),textcoords='offset points',fontsize=8)
            vals.append(dict(method=m,seed=q['seed'],selected_step=q['selected_step'],initial_ce=init,selected_gain_times1000=a,final_gain_times1000=b,final_step=128))
        axis(ax);ax.grid(axis='y',visible=False);ax.set_yticks(range(11),TRAIN_NAMES if i==0 else ['']*11);ax.set_ylim(10.7,-1.3);ax.axvline(0,c='#bbbbbb',ls='--',lw=.6);ax.margins(x=.15)
        tag(ax,f'({chr(97+i)}) Seed {i+1}');ax.set_xlabel('CE improvement × 1000')
    legend(fig,[handle('Selected checkpoint',BLUE,hollow=True),handle('Final update 128',GREEN,'D')],2)
    save(fig,'V22_selected_final','Selected and final development performance','二十二个真实拟合的所选与最终检查点改变量',[19],
         'checkpoint dumbbell',['PUBLIC_STUDIES.json'],vals,
         'Each linked pair belongs to one of all 22 first-wave fits. Improvement is relative to that fit’s saved initial development CE. All final values are update 128. Only selected checkpoints other than 128 receive a numeric annotation; unannotated selections are update 128. Initial CE is common and omitted from the plot to avoid repeated long lines. Selected and final points can coincide. Links and the two fixed seeds are not confidence intervals.')

def rho_quantiles():
    cases=PUB['binary_designs']['cases'];methods=['covariance_preserving','uniform_resource_projection','minimum_squared_load','minimum_squared_gradient_load']
    names=['Moment matched','Uniform projection','Load objective','Gradient objective'];vals=[]
    fig,axs=plt.subplots(1,2,figsize=(6.65,3.8));fig.subplots_adjust(left=.22,right=.99,bottom=.16,top=.99,wspace=.18)
    for i,(ax,role) in enumerate(zip(axs,['expert','normal'])):
        for j,m in enumerate(methods):
            v=[r['rho'] for q in cases if q['group']==role for r in q['methods'] if r['method']==m]
            assert len(v)==128
            vals.append(dict(role=role,method=m,**cloud(ax,v,j,[BLUE,ORANGE,PURPLE,RED][j],point_size=6,width=.22)))
        axis(ax);ax.set_xscale('log');ax.xaxis.set_major_locator(ticker.FixedLocator([1,2,4,6]));ax.xaxis.set_major_formatter(ticker.FuncFormatter(number));ax.xaxis.set_minor_formatter(ticker.NullFormatter());ax.axvline(1,c='#999999',ls='--',lw=.7)
        ax.set_yticks(range(4),names if i==0 else ['']*4);ax.set_ylim(-.6,4.1);ax.set_xlabel('Universal second moment factor')
        tag(ax,f'({chr(97+i)}) '+['Expert role','Crowd role'][i])
    save(fig,'V23_universal_factor','Universal second-moment factors across role batches','二百五十六个角色批次的普适二阶矩因子分布',[23],
         'empirical quantile cloud',['PUBLIC_STUDIES.json'],vals,
         'All 128 expert and 128 crowd role batches and all four methods are retained. The universal rho is a worst-direction second-moment factor, not the measured gradient-noise ratio. The covariance-preserving law has rho=1 up to floating roundoff; its constant sample is an atom. Horizontal spacing is logarithmic. Thick spans are empirical quartiles and thin spans 5th–95th percentiles, not confidence intervals.')

def risk_resource_density():
    named=load('PANEL_OUTCOMES');ind=[r for r in load('INDEPENDENT_OUTCOMES') if r['method']=='independent'];look={(r['canonical'],r['weight_id'],r['r']):r for r in ind}
    fig,axs=plt.subplots(2,2,figsize=(6.65,5.25));fig.subplots_adjust(left=.11,right=.88,bottom=.14,top=.99,wspace=.22,hspace=.26);vals=[]
    cm=colors.LinearSegmentedColormap.from_list('riskcounts',[PALE[0],BLUE,GREEN]);hbs=[]
    for i,ax in enumerate(axs.flat):
        row,col=divmod(i,2);track=['aesthetics','descriptions'][col];rs=[r for r in named if r['track']==track]
        x=[];y=[]
        for r in rs:
            ii=look[(r['canonical'],r['weight_id'],r['r'])]
            assert abs(ii['linear_score_mse']-r['linear_score_mse'])<1e-12
            active=5*(1-(1-F(r['r'],5))**(r['query_budget']//r['r'])) if row==0 else F(r['expected_active'])
            x.append(float(active));y.append(1000*r['linear_score_mse'])
        h=ax.hexbin(x,y,gridsize=(20,24),mincnt=1,bins='log',cmap=cm,linewidths=.15,edgecolors='white')
        hbs.append(h)
        axis(ax);ax.margins(x=.14,y=.2);ax.set_xlim(min(x)-.18,5.2);ax.set_ylim(-2,max(y)*1.23)
        tag(ax,f'({chr(97+i)}) '+track.capitalize()+'\n'+('Independent' if row==0 else 'Identity preserving'))
        if row==1:ax.set_xlabel('Expected active people')
        if col==0:ax.set_ylabel('Linear score MSE × 1000')
        vals.append(dict(track=track,method='independent' if row==0 else 'identity_count_lp',expected_active=x,linear_score_mse_times1000=y))
    for hb in hbs:hb.set_clim(1,max(float(q.get_array().max()) for q in hbs))
    ca=fig.add_axes([.92,.23,.015,.58]);cb=fig.colorbar(h,cax=ca);cb.solids.set_rasterized(False);cb.set_label('Configurations per hexagon');cb.ax.yaxis.set_major_formatter(ticker.FuncFormatter(number))
    save(fig,'V24_resource_precision','Participation and finite-panel linear scoring risk','同预算线性得分风险与参与人数的完整配置分布',[3,10],
         'hexagonal frequency map',['PANEL_OUTCOMES.json','INDEPENDENT_OUTCOMES.json'],vals,
         'All matched asset-panel × weight × r configurations are counted. Color counts configurations, not independent samples; r=5 exact-census zero-risk configurations remain. For each paired configuration the full linear score mean/covariance and quadratic risk match, while expected activation differs. This is finite-panel score risk, not neural endpoint performance or nonlinear choice regret. Independent is a statistical reference and can violate coordinated hard staffing/load limits. Each track has a common count color scale across its two methods.')

def control_probabilities():
    fig,axs=plt.subplots(1,3,figsize=(6.65,3.6));fig.subplots_adjust(left=.08,right=.88,bottom=.16,top=.99,wspace=.19);vals=[]
    cm=colors.LinearSegmentedColormap.from_list('probabilities',[ORANGE,'white',BLUE])
    for i,(ax,name) in enumerate(zip(axs,['real','flipped','random'])):
        rs=load('CONTROL_'+name);a=np.array([r['probabilities'] for r in rs]).T
        assert a.shape==(8,5)
        h=ax.pcolormesh(np.arange(6)-.5,np.arange(9)-.5,a,cmap=cm,vmin=0,vmax=1,edgecolors='white',linewidth=.8,rasterized=False)
        ax.set_yticks(range(8),np.arange(1,9) if i==0 else ['']*8);ax.set_xticks(range(5),[r['step'] for r in rs]);ax.set_ylim(7.5,-1.4);ax.tick_params(length=0)
        ax.set_xlabel('Update');tag(ax,f'({chr(97+i)}) '+['Real target','Flipped target','Random target'][i])
        if i==0:ax.set_ylabel('Fixed training example')
        for sp in ax.spines.values():sp.set_visible(False)
        vals.append(dict(condition=name,steps=[r['step'] for r in rs],probabilities=a,own_target_ce=[r['own_target_ce'] for r in rs]))
    ca=fig.add_axes([.92,.2,.016,.6]);cb=fig.colorbar(h,cax=ca,ticks=[0,.5,1]);cb.solids.set_rasterized(False);cb.set_label('Predicted probability');cb.ax.yaxis.set_major_formatter(ticker.FuncFormatter(number))
    save(fig,'V25_learning_controls','Predictions during fixed-example learning controls','八个固定样本三类训练控制的完整概率矩阵',[24],
         'probability matrix',['CONTROL_real.json','CONTROL_flipped.json','CONTROL_random.json'],vals,
         'All eight training examples and five actually saved checkpoints are shown separately for the real, flipped and random targets. Colors use the same [0,1] probability scale; the labels for different conditions are distinct. These are train-fit implementation controls, not a held-out prediction or noninferiority test. No intermediate update values are interpolated and no new neural fit is run.')

def gradient_diagnostics():
    rows=load('GRADIENT')['nonlinear_updates'];updates=['sgd_unclipped','sgd_clip1','sgd_clip0.1','sgd_clip0.01','adam_clip1','adam_clip0.1','adam_clip0.01']
    actual=list(dict.fromkeys(r['update'] for r in rows));assert len(actual)==7
    # The exact saved identifiers are the authority for local clipping spellings.
    updates=actual
    names=['Raw SGD','SGD clip 1','SGD clip 0.1000','SGD clip 0.0100','Adam clip 1','Adam clip 0.1000','Adam clip 0.0100']
    keys=['mean_update_norm','update_covariance_trace','mean_update_difference_from_independent']
    fig,axs=plt.subplots(1,3,figsize=(6.65,4.15));fig.subplots_adjust(left=.22,right=.99,bottom=.22,top=.99,wspace=.25);vals=[]
    for i,(ax,key) in enumerate(zip(axs,keys)):
        for j,u in enumerate(updates):
            for k,law in enumerate(['independent','covariance_preserving']):
                q=next(r for r in rows if r['update']==u and r['law']==law);v=q[key]
                ax.scatter(v,j+[-.12,.12][k],s=22,marker=['o','D'][k],facecolors=GRAY if k==0 else BLUE,edgecolors='black',lw=.3,zorder=3)
                vals.append(dict(metric=key,update=u,law=law,value=v))
        axis(ax);ax.grid(axis='y',visible=False)
        if i<2:
            ax.set_xscale('log');ax.xaxis.set_major_formatter(ticker.FuncFormatter(number));ax.xaxis.set_major_locator(ticker.LogLocator(base=10,numticks=3));ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        else:
            ax.set_xscale('symlog',linthresh=1e-22,linscale=.7);ax.set_xticks([0,1e-12,1e-4]);ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,p:'0' if x==0 else f'{x:.4e}'));ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_yticks(range(7),names if i==0 else ['']*7);ax.set_ylim(6.7,-1.2);ax.tick_params(axis='x',labelrotation=40)
        tag(ax,f'({chr(97+i)}) '+['Mean norm','Covariance trace','Mean discrepancy'][i])
        ax.set_xlabel(['Update norm','Covariance trace','Difference norm'][i])
    legend(fig,[handle('Independent',GRAY),handle('Moment matched',BLUE,'D')],2,.005)
    save(fig,'V26_gradient_updates','Gradient and nonlinear optimizer update diagnostics','固定真实梯度下原始更新裁剪与优化器差异',[24],
         'logarithmic point matrix',['GRADIENT.json'],vals,
         'All seven saved update settings and both complete sampling laws are retained. Raw SGD differences are numerical roundoff, including mean difference 4.4441e−20. Clipping and Adam are nonlinear transformations and can change the update distribution despite matched raw gradient moments. The right axis uses a 1e−22 linear neighborhood to include exact zeros; the other two axes are logarithmic. This is a fixed-parameter diagnostic, not a neural terminal-risk equivalence test.')

def covariance_chords():
    d=load('CHORDS');fig,axs=plt.subplots(2,3,figsize=(6.65,5.15));fig.subplots_adjust(left=.02,right=.98,bottom=.1,top=.99,wspace=.04,hspace=.12)
    vals=[];xy=np.array([[0,1],[1,0],[0,-1],[-1,0]])*.84
    for i,(ax,p) in enumerate(zip(axs.flat,d['panels'])):
        names=p['node_names'];vmax=p['display_width_color_limit']
        for j,ang in enumerate([90,0,270,180]):ax.add_patch(Wedge((0,0),.99,ang-34,ang+34,width=.05,facecolor=PALE[j],edgecolor='none'))
        for term in sorted(p['displayed_pair_terms'],key=lambda t:abs(t['value'])):
            a=names.index(term['from']);b=names.index(term['to']);va=xy[a];vb=xy[b];v=term['value']
            path=MPath([va,va*.12,vb*.12,vb],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4])
            ax.add_patch(PathPatch(path,facecolor='none',edgecolor=BLUE if v>=0 else RED,lw=.5+7*abs(v)/vmax,alpha=.7,ls='-' if v>=0 else '--'))
        for j,(x,y) in enumerate(xy):
            ax.add_patch(Circle((x,y),.095,facecolor=PALETTE[j],edgecolor='black',lw=.4,zorder=3))
            ax.text(x*1.22,y*1.22,names[j],ha='center',va='center',fontsize=9)
        ax.text(-1.25,1.18,f'({chr(97+i)})',fontsize=9)
        ax.set_xlim(-1.3,1.3);ax.set_ylim(-1.2,1.3);ax.set_aspect('equal');ax.axis('off');vals.append(p)
    legend(fig,[handle('Positive',BLUE,'','-'),handle('Negative',RED,'','--')],2,.005)
    save(fig,'V27_covariance_chords','Criterion dependence and fixed-weight variance contributions','四准则协方差及固定权重方差贡献的六面板弦图',[],
         'signed covariance chord',['CHORDS.json'],vals,
         'Panels (a) complete-panel covariance and (b) query-noise covariance are different quantities from the same 10461 complete targets; (c) equal primitive-criterion weights and (d–f) priority weights give the saved weighted variance cross-terms. H/T/S denote helpfulness, truthfulness and harmlessness; O is the overall diagnostic and Z the fixed weighted primitive score. Blue solid and red dashed links encode positive and negative terms. Width is proportional to absolute term within its documented panel scale, with a 0.5-point visibility stroke; no link is filtered. This optional view complements the criterion-weight table and cannot replace the exact diagonal variances or nonlinear choice results.')

JOBS={'observed':observed,'capacity_ecdfs':capacity_ecdfs,'role_coupling':role_coupling,'development_matrix':development_matrix,
      'ordinal_scores':ordinal_scores,'ordinal_intervals':ordinal_intervals,'public_joint':public_joint,'batch_gap_matrix':batch_gap_matrix,
      'identity_loads':identity_loads,'identity_comparisons':identity_comparisons,'panel_regret_density':panel_regret_density,
      'regret_clouds':regret_clouds,'native_probabilities':native_probabilities,'session_distributions':session_distributions,
      'graph_computation':graph_computation,'screening_distributions':screening_distributions,'order_clouds':order_clouds,'public_gain_clouds':public_gain_clouds,
      'learning_violins':learning_violins,'realized_collection':realized_collection,'neural_agreement':neural_agreement,'selected_final':selected_final,
      'rho_quantiles':rho_quantiles,'risk_resource_density':risk_resource_density,'control_probabilities':control_probabilities,
      'gradient_diagnostics':gradient_diagnostics,'covariance_chords':covariance_chords}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--only',nargs='*');a=parser.parse_args()
    if (HERE/'FIGURE_REGISTRY.json').exists():REGISTRY.extend(json.loads((HERE/'FIGURE_REGISTRY.json').read_text(encoding='utf-8')))
    chosen=a.only or list(JOBS)
    # A rerun replaces only the explicitly rebuilt candidates in the manifest.
    old_ids={k['id']:k for k in REGISTRY};REGISTRY.clear()
    for k in chosen:JOBS[k]()
    old_ids.update({k['id']:k for k in REGISTRY})
    (HERE/'FIGURE_REGISTRY.json').write_text(json.dumps(sorted(old_ids.values(),key=lambda r:r['id']),ensure_ascii=False,indent=2),encoding='utf-8')
