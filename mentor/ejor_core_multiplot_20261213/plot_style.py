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

