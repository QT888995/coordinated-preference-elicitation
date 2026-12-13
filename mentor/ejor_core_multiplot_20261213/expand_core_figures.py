"""Expand three frozen-result figure families; no fitting, search, or evaluation."""
from plot_style import *

def symlog_domain(ax, values, margin=.13):
    a=np.asarray(values,float);assert np.isfinite(a).all() and a.min()<a.max()
    trans=ax.xaxis.get_transform();lo,hi=trans.transform([a.min(),a.max()])
    return trans.inverted().transform([lo-margin*(hi-lo),hi+margin*(hi-lo)])

def resource():
    rows=load('GRAPH_RECORDS');base={(r['case_id'],r['seed'],r['fee_scenario']):r for r in rows if r['method']=='independent'}
    caps=[50,52,53,56,69,126];fees=['unit','fixed_hash_fee'];marks={32:'o',128:'s',512:'^'}
    panels={};all_values=[]
    for cap in caps:
        for fee in fees:
            selected=[r for r in rows if r['case_id'].startswith(f'netease_c{cap}_') and r['fee_scenario']==fee and r['method']!='independent']
            points=[]
            for r in selected:
                b=base[(r['case_id'],r['seed'],fee)]
                assert r['queries']==b['queries'] and r['queries'] in marks
                x=100*(b['expected_fee']-r['expected_fee'])/b['expected_fee']
                y=b['hard_capacity']-r['hard_capacity'];assert y>=0
                points.append(dict(case=r['case_id'],start=r['seed'],method=r['method'],tasks=r['queries'],
                    independent_expected_fee=b['expected_fee'],candidate_expected_fee=r['expected_fee'],
                    independent_capacity=b['hard_capacity'],candidate_capacity=r['hard_capacity'],
                    expected_fee_saving_percent=x,capacity_saving_people=y))
            assert len(points)==(280 if cap==69 else 240)
            panels[(cap,fee)]=points
    assert sum(map(len,panels.values()))==2960
    fig,axs=plt.subplots(4,3,figsize=(6.65,8.6))
    fig.subplots_adjust(left=.105,right=.99,bottom=.14,top=.99,wspace=.31,hspace=.34)
    for k,cap in enumerate(caps):
        both=panels[(cap,fees[0])]+panels[(cap,fees[1])]
        ymax=max(p['capacity_saving_people'] for p in both)
        for f,fee in enumerate(fees):
            row,col=k//3+2*f,k%3;ax=axs[row,col];points=panels[(cap,fee)]
            for method in METHODS[1:]:
                for m,marker in marks.items():
                    a=[p for p in points if p['method']==method and p['tasks']==m]
                    ax.scatter([p['expected_fee_saving_percent'] for p in a],[p['capacity_saving_people'] for p in a],
                        s=14,c=MC[method],marker=marker,edgecolors='black',linewidths=.22,alpha=.76,zorder=3)
            axis(ax,integery=True);ax.set_xscale('symlog',linthresh=.01,linscale=.7)
            ax.set_xlim(symlog_domain(ax,[p['expected_fee_saving_percent'] for p in both]))
            ax.xaxis.set_major_locator(ticker.FixedLocator([-.1,0,1,4]));ax.xaxis.set_major_formatter(ticker.FuncFormatter(number))
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            limits=(-max(.3,ymax*.08),max(.7,ymax*1.32));ax.set_ylim(limits)
            ticks=ticker.MaxNLocator(nbins=4,integer=True).tick_values(*limits)
            ax.set_yticks([t for t in ticks if 0<=t<=ymax])
            ax.plot([0,0],[limits[0],ymax*1.08],color='#888888',lw=.65);ax.axhline(0,color='#888888',lw=.65)
            tag(ax,f'({chr(97+row*3+col)}) C{cap} '+('Equal' if f==0 else 'Mixed'))
            if col==0:ax.set_ylabel('Capacity saving (people)')
            all_values.append(dict(panel=chr(97+row*3+col),capability=cap,fee_scenario=fee,records=points))
    fig.supxlabel('Expected activation fee saving (%)',y=.082,fontsize=9)
    hs=[handle(MN[m],MC[m]) for m in METHODS[1:]]+[handle(str(m)+' tasks','black',mark,hollow=True) for m,mark in marks.items()]
    legend(fig,hs,ncol=4,y=.012)
    save(fig,'A_resource_cost_12panels','Participation cost and staffing savings across observed task families',
         '十二子图真实众包结构的费用与硬容量权衡',[], 'joint scatter', ['GRAPH_RECORDS.json'],all_values,
         'All 148 registered inputs within capabilities 50,52,53,56,69,126, both design starts and all five legal candidate methods are included under both fee profiles: 2960 method/start/fee records, not independent samples. Shapes encode 32,128,512 one-opinion queries on fixed two-person subpanels of historical responders. Equal fees are one unit per activated person; heterogeneous fees are the pre-existing fixed hash scenario, not observed business prices. Differences use the matching independent law at the identical query budget and fee profile. Negative and zero fee savings remain. Horizontal symlog is linear within 0.01 percentage points. Axes match between the two fee panels for each capability. The separate full-million and 100000-task inputs remain in the existing scale results rather than these batch-size facets.')

def choice():
    named=load('PANEL_OUTCOMES');old=load('INDEPENDENT_OUTCOMES')
    independent={(r['canonical'],r['weight_id'],r['r']):r for r in old if r['method']=='independent'}
    assert len(named)==len(independent)==42045
    panels={};census=[]
    for track in ['aesthetics','descriptions']:
        for r in range(1,6):
            records=[]
            for q in named:
                if q['track']!=track or q['r']!=r:continue
                b=independent[(q['canonical'],q['weight_id'],r)]
                assert b['query_budget']==q['query_budget'] and abs(b['linear_score_mse']-q['linear_score_mse'])<1e-12
                records.append(dict(panel_id=q['canonical'],weight_id=q['weight_id'],r=r,query_budget=q['query_budget'],
                    independent_regret=b['expected_regret'],named_regret=q['expected_regret'],
                    independent_regret_times1000=1000*b['expected_regret'],
                    regret_difference_times10000=10000*(q['expected_regret']-b['expected_regret'])))
            assert len(records)==(5609 if track=='aesthetics' else 2800)
            if r==5:
                assert all(abs(p['named_regret'])<1e-12 and abs(p['independent_regret'])<1e-12 for p in records)
                census.append(dict(track=track,r=5,configurations=len(records),independent_regret=0,named_regret=0))
            else:panels[(track,r)]=records
    fig,axs=plt.subplots(2,4,figsize=(6.65,5.05))
    fig.subplots_adjust(left=.09,right=.89,bottom=.12,top=.99,wspace=.42,hspace=.26)
    cmap=colors.LinearSegmentedColormap.from_list('relative_frequency',[PALE[0],BLUE,GREEN])
    hbs=[];values=[]
    for c,r in enumerate(range(1,5)):
        both=panels[('aesthetics',r)]+panels[('descriptions',r)]
        xmax=max(p['independent_regret_times1000'] for p in both)
        ymax=max(abs(p['regret_difference_times10000']) for p in both)
        for row,track in enumerate(['aesthetics','descriptions']):
            ax=axs[row,c];a=panels[(track,r)]
            x=np.array([p['independent_regret_times1000'] for p in a]);y=np.array([p['regret_difference_times10000'] for p in a])
            h=ax.hexbin(x,y,gridsize=(18,18),extent=(-.025*xmax,1.04*xmax,-1.04*ymax,1.04*ymax),
                mincnt=1,bins='log',cmap=cmap,edgecolors='white',linewidths=.17)
            count=np.asarray(h.get_array()).copy();assert abs(count.sum()-len(a))<1e-8
            frequency=100*count/len(a);h.set_array(frequency);hbs.append(h)
            axis(ax);ax.set_xlim(-.04*xmax,1.10*xmax);ax.set_ylim(-1.13*ymax,1.34*ymax)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(3));ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.axhline(0,c='#777777',lw=.65)
            tag(ax,f'({chr(97+row*4+c)}) '+('Aesthetics' if row==0 else 'Descriptions')+f' r{r}')
            values.append(dict(panel=chr(97+row*4+c),track=track,r=r,configurations=len(a),records=a,
                hexagon_centers=h.get_offsets(),hexagon_counts=count,hexagon_percent=frequency))
    lo=min(float(h.get_array().min()) for h in hbs);hi=max(float(h.get_array().max()) for h in hbs)
    for h in hbs:h.set_norm(colors.LogNorm(vmin=lo,vmax=hi))
    cax=fig.add_axes([.935,.23,.016,.58]);cb=fig.colorbar(hbs[-1],cax=cax);cb.solids.set_rasterized(False)
    cb.set_label('Configurations within panel (%)',fontsize=8.5);cb.ax.yaxis.set_major_formatter(ticker.FuncFormatter(number));cb.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    fig.supxlabel('Independent choice regret × 1000',y=.025,fontsize=9)
    fig.supylabel('Regret difference × 10000',x=.012,fontsize=9)
    assert sum(p['configurations'] for p in values)==33636
    save(fig,'B_choice_regret_8panels','Nonlinear choice effects across professional panels and query budgets',
         '八子图专业多准则面板的非线性选择影响',[], 'hexagonal frequency map',
         ['PANEL_OUTCOMES.json','INDEPENDENT_OUTCOMES.json'],dict(panels=values,census_reference=census),
         'Columns are r=1,2,3,4 ranking respondents per criterion; rows are the 79 aesthetics and 80 descriptions matched-input professional panels. Aesthetics uses five criteria and descriptions four, so query budgets are 5r and 4r ranking bundles. Each panel includes its full fixed weight grid. Positive vertical difference means the identity-preserving count law has higher regret than the matched independent law; negative means lower. The full one-task/two-task contract preserves linear score covariance but not nonlinear argmax regret. Each hexagon counts configurations, normalized by its own panel count; the common logarithmic color scale is percentage, not a confidence estimate. Axes match within each budget column. The 8409 r=5 configurations have complete-census regret zero and remain in the numeric reference rather than two empty panels. Independent is a same-query statistical reference and may violate tight staffing or workload constraints.')

def learning():
    linear=load('LINEAR');logistic=load('LOGISTIC')['rows']
    splits=['training-design','development','external-replay'];names=['Training','Development','External replay']
    combinations=[('linear','criterion_head','Criterion MSE'),('linear','generator_only','Generator MSE'),
                  ('logistic','criterion','Criterion CE'),('logistic','generator_pair_only','Generator CE')]
    groups={};values=[]
    for row,(kind,model,label) in enumerate(combinations):
        for col,split in enumerate(splits):
            for r in range(1,6):
                for method in ['independent','moment']:
                    if kind=='linear':
                        a=[(q['seed'],q['fits'][model][split]) for q in linear if q['r']==r and q['method']==method]
                    else:
                        a=[(q['seed'],q['losses'][split]['ce']) for q in logistic if q['model']==model and q['r']==r and q['method']==method]
                    a=sorted(a);assert len(a)==20 and len({s for s,v in a})==20 and np.isfinite([v for s,v in a]).all()
                    groups[(row,col,r,method)]=a
    fig,axs=plt.subplots(4,3,figsize=(6.65,8.45),sharey='row')
    fig.subplots_adjust(left=.12,right=.99,bottom=.115,top=.99,wspace=.17,hspace=.32)
    for row,(kind,model,label) in enumerate(combinations):
        pooled=np.array([v for (rr,col,r,m),a in groups.items() if rr==row for s,v in a]);spread=pooled.max()-pooled.min();assert spread>0
        limits=(pooled.min()-.12*spread,pooled.max()+.29*spread)
        for col,split in enumerate(splits):
            ax=axs[row,col]
            for r in range(1,6):
                for j,method in enumerate(['independent','moment']):
                    a=groups[(row,col,r,method)];v=np.array([v for s,v in a]);pos=r+[-.16,.16][j];color=[GRAY,GREEN][j]
                    atom=bool(np.ptp(v)<=1e-13)
                    if not atom:
                        viol=ax.violinplot([v],positions=[pos],widths=.29,showmeans=False,showextrema=False,bw_method='scott',points=80)
                        for body in viol['bodies']:body.set_facecolor(color);body.set_edgecolor(color);body.set_alpha(.45)
                    # Horizontal spreading separates actual seeds inside a fixed budget category.
                    ax.scatter(pos+np.linspace(-.083,.083,20),np.sort(v),s=5.5,c=color,edgecolors='black',linewidths=.18,zorder=3)
                    ax.scatter(pos,v.mean(),s=16,marker='D',c='white',edgecolors='black',lw=.5,zorder=4)
                    values.append(dict(panel=chr(97+row*3+col),kind=kind,head=model,loss='MSE' if kind=='linear' else 'CE',split=split,
                        r=r,method=method,seeds=[s for s,v in a],losses=v,constant_atom=atom,mean=v.mean()))
            axis(ax);ax.set_xticks(range(1,6));ax.set_xlim(.5,5.5);ax.set_ylim(limits)
            ticks=ticker.MaxNLocator(4).tick_values(*limits)
            ax.set_yticks([t for t in ticks if pooled.min()<=t<=pooled.max()])
            tag(ax,f'({chr(97+row*3+col)}) '+names[col])
            if col==0:ax.set_ylabel(('Linear ' if kind=='linear' else 'Logistic ')+label,fontsize=8.5)
            if row<3:ax.tick_params(labelbottom=False)
    fig.supxlabel('People queried per criterion',y=.065,fontsize=9)
    legend(fig,[handle('Independent',GRAY),handle('Subset coordinated',GREEN),handle('Mean','black','D',hollow=True)],ncol=3,y=.008)
    assert len(values)==120 and sum(len(r['losses']) for r in values)==2400
    save(fig,'C_learning_12panels','Collection budgets and prediction losses across grouped evaluation splits',
         '十二子图采集预算与分组学习表现',[], 'violin with observed fits', ['LINEAR.json','LOGISTIC.json'],values,
         'Rows are linear criterion-head MSE, linear generator-only MSE, logistic criterion-head CE and logistic generator-pair-head CE. Columns are the fixed grouped training, development and external-replay partitions. Every budget/method panel group uses all 20 original collection seeds. There are 400 saved linear fits and 400 saved logistic fits; each is evaluated on three partitions, not three new fits. The 2400 displayed scalar losses are repeated evaluations of those 800 fits. Scott-bandwidth violins summarize actual seed values; observed points and mean diamonds are shown, while constant samples remain atoms. Horizontal point spreading changes no loss or query budget. Rankings collected once are reused during fitting. Independent and subset-coordinated share the query budget; the fixed ridge solution supports the linear/quadratic identity, while logistic CE and neural terminal losses are not guaranteed invariant. This is grouped public-data replay, not a newly sealed confirmation test or an LLM fine-tuning study.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--only',nargs='*',choices=['resource','choice','learning']);args=parser.parse_args()
    jobs={'resource':resource,'choice':choice,'learning':learning}
    for name in args.only or jobs:jobs[name]()
