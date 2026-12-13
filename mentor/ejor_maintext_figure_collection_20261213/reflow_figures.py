"""Reflow three selected 2x2 figures to 1x4, using their saved plotted values."""
from plot_style import *

def ordinal():
    d=load('V05_ordinal_scores.values')
    methods=['ordinal_mean_full4','ordinal_median_full4','ordinal_median_ind3','ordinal_median_graph3','ordinal_median_compact3']
    names=['Mean 4','Median 4','Independent 3','Graph 256','Graph 128']
    cc=[ORANGE,RED,GRAY,BLUE,GREEN]
    refs=['base_lm_sum','base_lm_mean','constant'];rn=['Base sum','Base mean','Constant']
    layout=[('multipref','soft_consensus_ce'),('helpsteer','soft_consensus_ce'),('multipref','consensus_mse'),('helpsteer','consensus_mse')]
    fig,axs=plt.subplots(1,4,figsize=(6.65,3.3));fig.subplots_adjust(left=.175,right=.99,bottom=.24,top=.99,wspace=.2)
    for i,(ax,(split,metric)) in enumerate(zip(axs,layout)):
        for k,method in enumerate(methods):
            for j,seed in enumerate([20261201,20261202]):
                q=next(r for r in d['fits'] if r['split']==split and r['metric']==metric and r['method']==method and r['seed']==seed)
                y=k+[-.12,.12][j];a=[q['raw'],q['calibrated']]
                ax.plot(a,[y,y],c=cc[k],lw=.9)
                ax.scatter(a,[y,y],s=19,marker='o' if j==0 else 's',facecolors=['white',cc[k]],edgecolors=cc[k],lw=.8,zorder=3)
        for j,method in enumerate(refs):
            v=next(r[metric] for r in d['references'] if r['split']==split and r['method']==method)
            ax.scatter(v,5.35+j*.7,s=22,marker='D',facecolors=GRAY,edgecolors='black',lw=.3,zorder=3)
        axis(ax);ax.grid(axis='y',visible=False);ax.axhline(4.7,c='#dddddd',lw=.7)
        ax.set_yticks(list(range(5))+[5.35,6.05,6.75],names+rn if i==0 else ['']*8)
        ax.set_ylim(7.45,-1.7);ax.xaxis.set_major_locator(ticker.MaxNLocator(2))
        ax.set_xlabel('CE' if metric=='soft_consensus_ce' else 'MSE',fontsize=8.5)
        tag(ax,f'({chr(97+i)}) '+('MultiPref' if split=='multipref' else 'HS2-P'))
    legend(fig,[handle('Raw','black',hollow=True),handle('Calibrated','black'),handle('Seed 1','black','o',hollow=True),handle('Seed 2','black','s',hollow=True)],4,.015)
    assert len(d['fits'])==40 and len(d['references'])==6
    save(fig,'V05_ordinal_scores_1x4','Ordinal predictions with complete model references',
         'V05序数预测完整得分横排',[], 'calibration dumbbell', ['V05_ordinal_scores.values.json'],d,
         'Reflow of V05 from 2x2 to 1x4; all saved numerical values are unchanged. Panels are MultiPref CE, HelpSteer2-Preference CE, MultiPref MSE and HelpSteer2-Preference MSE. HS2-P denotes HelpSteer2-Preference. Open markers are raw, filled markers calibrated; circle/square encode the two fixed seeds. The three reference diamonds remain in every applicable panel. Connecting segments join calibration states of the same fit and are not intervals. All 40 fit/metric records and six references are retained.')

def regrets():
    d=load('V12_regret_distributions.values')
    layout=[('identity_count_lp','aesthetics','Aes named'),('identity_count_lp','descriptions','Des named'),
            ('budget_moment','aesthetics','Aes subset'),('budget_moment','descriptions','Des subset')]
    fig,axs=plt.subplots(1,4,figsize=(6.65,3.15));fig.subplots_adjust(left=.095,right=.99,bottom=.2,top=.99,wspace=.22)
    for i,(ax,(method,track,label)) in enumerate(zip(axs,layout)):
        for r in range(1,6):
            q=next(q for q in d if q['method']==method and q['track']==track and q['r']==r)
            v=q['values'];assert v
            cloud(ax,v,r,PALETTE[r-1],point_size=.65,width=.24)
        axis(ax);ax.set_xscale('symlog',linthresh=.1,linscale=.8)
        ax.xaxis.set_major_locator(ticker.FixedLocator([-100,-1,0,1,100]));ax.xaxis.set_major_formatter(ticker.FuncFormatter(number));ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_yticks(range(1,6));ax.set_ylim(.4,6.05);ax.plot([0,0],[.4,5.38],c='#888888',lw=.7,ls='--')
        if i==0:ax.set_ylabel('People queried per criterion',fontsize=8.5)
        ax.text(.025,.965,f'({chr(97+i)}) {label}',transform=ax.transAxes,ha='left',va='top',fontsize=8.5,color='black')
    fig.supxlabel('Regret difference × 10000',y=.045,fontsize=9)
    assert len(d)==20 and sum(len(q['values']) for q in d)==84090
    save(fig,'V12_regret_distributions_1x4','Choice regret differences across query budgets',
         'V12两类采样律与查询预算分布横排',[], 'empirical quantile cloud', ['V12_regret_distributions.values.json'],d,
         'Reflow of V12 from 2x2 to 1x4; all 84090 configuration values remain unchanged. Aes/Des denote aesthetics/descriptions; named/subset denote identity-count and compact/subset laws. Each is compared with the same-budget independent law, with difference coordinated minus independent regret. Thick spans are empirical quartiles, thin spans 5th–95th percentiles, and open dots medians; none are confidence intervals. Both samplers and all five budgets, including the full-census zero atom, remain. The horizontal symlog linear neighborhood is 0.1 after ×10000 scaling. These shared-panel configurations are not independent samples.')

def staffing():
    d=load('V14_staffing_load_probabilities.values')
    layout=[('independent','active_people'),('subset','active_people'),('independent','maximum_load'),('subset','maximum_load')]
    fig,axs=plt.subplots(1,4,figsize=(6.65,3.15));fig.subplots_adjust(left=.09,right=.99,bottom=.25,top=.99,wspace=.4)
    for i,(ax,(method,metric)) in enumerate(zip(axs,layout)):
        for r in range(1,6):
            q=next(q for q in d if q['method']==method and q['metric']==metric and q['r']==r)
            assert sum(F(v) for v in q['probabilities'].values())==1
            for value,p in q['probabilities'].items():
                if F(p):ax.scatter(r,int(value),s=260*float(F(p)),c=GRAY if method=='independent' else GREEN,edgecolors='black',lw=.4,zorder=3)
        axis(ax);ax.set_xticks(range(1,6));ax.set_yticks(range(1,6));ax.set_xlim(.45,5.55);ax.set_ylim(.5,6.4)
        if i in [0,2]:ax.set_ylabel('Active people' if metric=='active_people' else 'Maximum personal load',fontsize=8.5)
        tag(ax,f'({chr(97+i)}) '+('Independent' if method=='independent' else 'Coordinated'))
    fig.supxlabel('People queried per task',y=.15,fontsize=9)
    legend(fig,[Line2D([],[],marker='o',ls='None',color='black',mfc='white',ms=math.sqrt(260*v),label=number(v)) for v in [.1,.5,1]],3,.012)
    save(fig,'V14_staffing_load_probabilities_1x4','Activation and workload distributions across query budgets',
         'V14参与人数与个人负荷概率横排',[], 'probability bubble', ['V14_staffing_load_probabilities.values.json'],d,
         'Reflow of V14 from 2x2 to 1x4, grouping independent/coordinated activation first and independent/coordinated personal workload second. All exact probability masses are unchanged. Bubble area is probability with a common scale; blank positions mean zero. The saved laws cover five reviewers, five tasks and every r=1,...,5 ranking-bundle budget. Coordinated means the original subset-coordinated law. Independent is a same-query statistical reference and can violate the coordinated hard staffing/load bounds. A ranking bundle is the cost unit, not a derived binary pair.')

if __name__=='__main__':
    ordinal();regrets();staffing()
