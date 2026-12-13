"""Prepare complementary tables from already released results; no optimization or training."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict, Counter
from itertools import combinations
from statistics import mean, median
from math import comb, log10
from functools import lru_cache
import csv, hashlib, json, re

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PAPER = ROOT/'mentor/ejor_standalone_20261204'
EXP = PAPER/'expanded_20261204'
FIGS = ROOT/'mentor/ejor_maintext_figure_collection_20261213'
INPUTS = {}
TABLES = []
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def load(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_text(encoding='utf-8'))

def avg(values):
    values=list(values)
    assert values
    return sum(values, F(0))/len(values)

def add(tid, title, zh, headers, rows, formats, context, context_zh, claim, complement, sources, placement='main'):
    assert rows and all(len(r)==len(headers) for r in rows),tid
    assert len(formats)==len(headers)-1
    for row in rows:
        for x in row[1:]:
            if x is not None: F(x)
    TABLES.append(dict(id=tid,title=title,title_zh=zh,headers=headers,rows=rows,formats=formats,
                       context=context,context_zh=context_zh,claim=claim,complement=complement,
                       sources=sources,placement=placement))

def ranking_profiles():
    rel='inputs/TASTE_VALID_TASKS.json'
    tasks=load(EXP/rel)
    canonical=defaultdict(list)
    for t in tasks:canonical[t['canonical']].append(t)
    valid={k for k,ts in canonical.items() if len(ts)==(5 if ts[0]['track']=='aesthetics' else 4)}
    tasks=[t for t in tasks if t['canonical'] in valid]
    assert len(tasks)==715 and len(valid)==159
    groups=defaultdict(list)
    for t in tasks:groups[t['track'],t['dimension'],t['split']].append(t)
    split_name={'training-design':'Train','development':'Dev','external-replay':'External'}
    dims={'color_harmony':'Color harmony','image_quality':'Image quality','layout_balance':'Layout balance',
          'overall_aesthetics':'Overall aesthetics','prompt_alignment':'Prompt alignment',
          'text_image_alignment':'Text-image alignment','creativity':'Creativity'}
    rows=[]
    split_order={'training-design':0,'development':1,'external-replay':2}
    for (track,dim,split),ts in sorted(groups.items(),key=lambda kv:(kv[0][0],kv[0][1],split_order[kv[0][2]])):
        distinct=[];discord=[];top=[];margin=[];dispersion=[]
        for t in ts:
            ranks=t['borda3'];assert len(ranks)==5 and all(sorted(x)==[0,1,2,3] for x in ranks)
            distinct.append(len({tuple(x) for x in ranks}))
            discord.append(F(sum((a[i]-a[j])*(b[i]-b[j])<0 for a,b in combinations(ranks,2) for i,j in combinations(range(4),2)),60))
            top.append(F(max(Counter(row.index(3) for row in ranks).values()),5))
            target=[F(sum(x[j] for x in ranks),15) for j in range(4)]
            ordered=sorted(target,reverse=True);margin.append(ordered[0]-ordered[1])
            popvar=sum((F(x[j],3)-target[j])**2 for x in ranks for j in range(4))/5
            assert popvar==sum((F(a[j]-b[j],3))**2 for a,b in combinations(ranks,2) for j in range(4))/25
            dispersion.append(popvar)
        label=('A ' if track=='aesthetics' else 'D ')+dims.get(dim,dim.replace('_',' ').capitalize())+' / '+split_name[split]
        rows.append([label,len(ts),avg(distinct),avg(discord),avg(top),avg(margin),avg(dispersion)])
    assert len(rows)==27
    add('T01','Professional ranking heterogeneity across grouped splits.','专业排名面板的分组覆盖与意见差异',
        ['Criterion / split','Tasks','Rank types','Pairwise\ndisagreement','Top-vote\nshare','Best-score\nmargin','Score\ndispersion'],rows,
        ['count']+['decimal']*5,
        'A denotes aesthetics and D descriptions. All 159 exact-asset-and-text matched panels are included. Each criterion task has five reviewers and four alternatives. Rank types count distinct complete rankings. Pairwise disagreement is the fraction of reversed alternative pairs across the ten reviewer pairs; top-vote share is the largest first-place vote fraction. Scores use Borda/3, and dispersion is the trace of the five-person population covariance.',
        'A为美学、D为描述；覆盖按完全相同素材与文本匹配的全部159个完整面板。每项准则任务有五名评审者、四个备选方案。排名类型数为不同完整排名的数量；成对分歧为十对人员在六对方案上的逆序比例；最高票份额为最多第一名票数占比。得分使用Borda/3，离散度为五人总体协方差的迹。',
        '说明真实专业队列具有异质意见与任务差异，为面板征询问题提供数据基础；不声称因果或独立确认。',
        '14幅正文图均未展示逐准则、逐分组的数据覆盖和完整意见结构；不重复查询风险、遗憾或学习曲线。',[str(EXP/rel)])

def model_certificates():
    source=load(PAPER/'results/PANEL_FRONTIER_SUMMARY.json')
    groups=defaultdict(list)
    for row in source['rows']:
        if row['r']!=5:groups[row['m'],row['r']].append(row)
    rows=[]
    for (m,r),group in sorted(groups.items()):
        opt=[x for x in group if x['status']=='optimal'];records=[]
        for x in opt:
            record=load(PAPER/'results/panel_frontiers'/f'{x["case"]}.json')
            assert record['exact_primal_dual_equality'] and record['all_column_dual_slacks_nonnegative']
            assert F(record['value'])==F(x['fee_exact'])
            records.append(record)
        k=comb(5,r);states=comb(m+k-1,k-1)
        assert states==source['state_counts'][f'm{m}_r{r}']
        supports=[sum(F(p)>0 for p in x['probabilities']) for x in records]
        rows.append([f'{m} / {r}',k,m*log10(k),states,F(k**m,states),len(opt),mean(supports),max(supports)])
    assert len(rows)==15
    add('T02','Count-program compression and exact solution certificates.','计数模型压缩规模与精确求解证据',
        ['Tasks / r','Query\ntypes','log10\nroutes','Count\nstates','Route/count\nratio','Certified\noptima','Mean saved\nsupport','Maximum\nsupport'],rows,
        ['count','decimal','count','scientific','count','decimal','count'],
        'The cohort has five named reviewers; r is the number queried per task. Every non-census task-count/query-count family in the registered grid is included, with three fee profiles, three limit profiles and five capacity budgets per family. Supports describe the saved optimal count laws, not a unique optimizer or expanded task-route support. Census has a single count state. Exact primal-dual equality holds for every optimum; complete feasibility boundaries are in Appendix Table A1.',
        '队列固定五名具名人员，r为每项任务的询问人数。覆盖登记网格全部非普查的任务数/询问数族，每族包含三种费用、三种个人限额及五档容量。支持规模指保存的最优计数分布，不是唯一最优解或展开后的任务路线支持。普查仅有一个计数状态。全部最优解原始—对偶值精确相等；完整可行性边界见附录表A1。',
        '支持身份保留计数模型以较少状态表达完整公平采样合同，并提供可核验的最优值证书。',
        'V09只展示一种工作量边际，V10展示费用比较；本表展示二者均未传达的状态压缩、证书与保存解支持规模。',
        ['results/PANEL_FRONTIER_SUMMARY.json','results/panel_frontiers/*.json'])

@lru_cache(None)
def price_case(case):return load(PAPER/'results/panel_pricing'/f'{case}.json')

def pricing():
    p=load(PAPER/'results/PANEL_PRICING_SUMMARY.json')
    groups=defaultdict(list)
    for z in p['decisions']:groups[z['m'],z['r'],z['fee_id'],z['limit_id'],z['rho']].append(z)
    raw=[]
    for (m,r,fee,lim,rho),zs in sorted(groups.items(),key=lambda kv:(*kv[0][:-1],F(kv[0][-1]))):
        assert len(zs)==35
        normal=[F(price_case(z['case'])['expected_fee']) for z in zs]
        premiums=[F(price_case(z['case'])['expected_overflow'])*F(z['premium']) for z in zs]
        assert all(F(z['total_scenario_cost'])==a+b+F(rho)*z['reserve'] for z,a,b in zip(zs,normal,premiums))
        raw.append(((m,r,fee,lim),[F(rho),avg(z['reserve'] for z in zs),avg(normal),avg(premiums),avg(F(z['total_scenario_cost']) for z in zs),100*avg(F(z['overflow_probability']) for z in zs)]))
    # Collapse only complete scenario families with identical numerical summaries at all three reservation prices.
    families=defaultdict(list)
    for family,nums in raw:families[family].append(nums)
    merged=defaultdict(list)
    for key,values in families.items():merged[(key[:3],tuple(tuple(v) for v in values))].append(key[3])
    rows=[]
    fee_name={'unit':'Unit','forward':'Forward'}
    for (head,signature),limits in sorted(merged.items(),key=lambda z:str(z[0])):
        m,r,fee=head
        label=f'{m}/{r} {fee_name[fee]} / '+('both limits' if len(limits)==2 else limits[0])
        rows.extend([[label,*nums] for nums in signature])
    add('T03','Reservation and premium decisions across complete price families.','完整报价情景下的预留与超额费用决策',
        ['Tasks/r fee / limits','Reserve\nprice','Mean\nreserve','Mean normal\nfee','Mean extra\nfee','Mean total\nfee','Mean overflow\nprob. (%)'],rows,['decimal']*6,
        'Each row averages all 35 combinations of seven SLA levels and five additional-premium levels at one reservation price. Unit fees are (1,1,1,1,1); forward fees are (0.5000,1,1,2,4). Normal fee, additional overflow premium and reservation charge are separate scenario costs. Summaries use the saved minimizing policies; a cost optimum need not uniquely determine its reserve or cost decomposition. Identical unrestricted/identity-limit families are combined only when all displayed summaries coincide at all three prices. All 840 registered decisions enter the table.',
        '每行在一个预留价格下汇总七档SLA与五档额外费率的全部35种组合。单位费用为(1,1,1,1,1)，顺向费用为(0.5000,1,1,2,4)。常规激活费、额外超额费及预留费是分开的情景成本。汇总对应保存的最小化政策；费用最优不必唯一确定预留量或费用分解。只有两种限额情景在三档价格的所有列均相同才合并。全部840项登记决策均纳入。',
        '支持把合法面板分布转化为可执行的人员预留、超额费率与服务约束选择；费率均是情景参数。',
        'V14展示人数与个人负荷的概率质量，不包含预留价格、SLA或总费用构成；其余正文图亦未展示这些管理决策。',
        ['results/PANEL_PRICING_SUMMARY.json','results/panel_pricing/*.json'])

def family(z):
    cap=re.match(r'netease_c(\d+)_',z['case_id'])
    if cap:return 'Capability '+cap[1]
    return {'netease':'Pooled native','enron_proxy':'Email proxy','synthetic_enron_fitted':'Fitted extension'}[z['source']]

def network_menu():
    cases=load(PAPER/'graph_evidence/inputs/CASE_REGISTRY.json')['cases'];allowed={z['id'] for z in cases}
    data=load(PAPER/'inputs/reference/operational/DEGREE3_AGGREGATE.json')['rows']
    groups=defaultdict(list)
    data=[z for z in data if z['case_id'] in allowed]
    assert len(data)==620
    for z in data:groups[family(z),z['fee_scenario']].append(z)
    rows=[]
    order={f'Capability {v}':i for i,v in enumerate([50,52,53,56,69,126])}
    order.update({'Pooled native':6,'Email proxy':7,'Fitted extension':8})
    for (name,fee),zs in sorted(groups.items(),key=lambda kv:(order[kv[0][0]],kv[0][1]!='unit')):
        comparable=[z for z in zs if z['best_original_feasible_fee'] is not None]
        added=sum(z['new_nondominated_resource_point'] for z in zs)
        rows.append([name+(' / Unit' if fee=='unit' else ' / Hash'),len(zs),len(comparable),sum(z['strict_same_budget_fee_improvement'] for z in zs),sum(z['newly_certified_budget'] for z in zs),F(100*added,len(zs)),avg(z['end_to_end_policy_seconds'] for z in zs)])
    assert sum(x[1] for x in rows)==620 and sum(x[3] for x in rows)==455 and sum(x[4] for x in rows)==68
    add('T04','Additional deployable points in the finite lawful menu.','有限合法菜单中新增的可部署资源点',
        ['Input family / fee','Settings','Comparable\nbudgets','Lower-fee\nsettings','New lower\nbudgets','New-point\nshare (%)','Mean complete\ntime (s)'],rows,
        ['count','count','count','count','decimal','decimal'],
        'All 155 fixed inputs, two starts and two fee profiles are included. Comparable budgets have a feasible original candidate at the new candidate\'s hard budget. New lower budgets are counted separately; a cost comparison is undefined when the original menu is infeasible. New-point share divides lower-fee plus newly feasible settings by all settings, including unchanged and dominated candidates. The 455 lower-fee settings and 68 new budgets are finite-menu improvements, not global optima or independent samples. Times are the complete recorded construction, validation and output runs.',
        '覆盖全部155个固定输入、两个起点及两种费用。可比较预算表示原菜单在新候选硬容量下已有可行方案；原菜单不可行时不定义费用差，新增更低预算单独计数。新点比例以降费与新增可行设置之和除以全部设置，包括不变与受支配候选。455项降费和68项新预算仅相对有限菜单，不是全局最优或独立样本。时间来自完整构造、验证和输出记录。',
        '支持结构XOR候选扩充同一硬预算下的可选运营方案；不宣称其逐例支配旧方法。',
        'A图展示费用/容量的逐点节约；本表展示相同硬预算下的菜单增量、可比情景分母和完整构造成本。',
        ['graph_evidence/inputs/CASE_REGISTRY.json','inputs/reference/operational/DEGREE3_AGGREGATE.json'])

def large_networks():
    methods={'independent':'Independent','random':'Random','degree_greedy':'Degree greedy','fee_greedy':'Fee greedy','graph_aware':'Graph aware','degree3_xor':'XOR'}
    method_order=list(methods)
    rows=[];nraw=0
    for case,label in [('netease_hash100000','100k'),('netease_all_full','999,799')]:
        all_records=[]
        for suffix in ['', '__degree3']:
            data=load(PAPER/'graph_evidence/results/operational'/case.replace(case,case+suffix)/'result.json')
            all_records.extend(data['records'])
        nraw+=len(all_records)
        groups=defaultdict(list)
        for z in all_records:
            method=z['method']
            if method not in methods:
                assert 'degree3' in method or 'xor' in method.lower(),method
                method='degree3_xor'
            groups[z['fee_scenario'],method].append(z)
        for fee in ['unit','fixed_hash_fee']:
            for method in method_order:
                zs=sorted(groups[fee,method],key=lambda z:z['seed']);assert len(zs)==2
                label0=f'{label} '+('U' if fee=='unit' else 'H')+' / '+methods[method]
                rows.append([label0,zs[0]['hard_capacity'],zs[1]['hard_capacity'],avg(z['expected_fee'] for z in zs),
                    1e6*avg(avg(z['route_generation_seconds']) for z in zs),
                    avg(z['preprocessing_seconds'] for z in zs),
                    avg(z['optimization']['optimization_wall_seconds'] for z in zs),
                    1000*avg(z['final_full_support_verification_seconds'] for z in zs),
                    avg(z['end_to_end_policy_seconds'] for z in zs)])
    assert nraw==48 and len(rows)==24
    add('T05','Large observed subpanel resources and complete execution costs.','大规模真实作答子面板的资源与完整执行成本',
        ['Tasks fee / method','Capacity\nstart 1','Capacity\nstart 2','Expected\nfee','Draw\n(µs)','Preparation\n(s)','Search\n(s)','Final check\n(ms)','Total\n(s)'],rows,
        ['count','count']+['decimal']*6,
        'Both fixed starts and every method are retained at 100,000 and 999,799 tasks. U denotes unit activation fees and H fixed hash fees. Each task targets the mean of its two fixed recorded responders, not the original full respondent pool. Capacities are complete-law guarantees. Other columns average the two starts; draw time also averages the recorded repeated route draws. Total includes construction, validation and output; displayed components are selected phases, not an additive decomposition. Hash fees are scenario charges. These are recorded execution measurements, not new timings.',
        '在100,000与999,799项任务上保留全部方法及两个固定起点。U为单位激活费，H为固定哈希费用。每题目标是两名固定历史作答者的均值，不是原完整作答池。容量是完整采样律的保证；其余列对两个起点平均，路线生成另平均已记录的重复抽样。总时间含构造、核验、输出；列出的部分阶段不构成完整相加分解。哈希费用是情景收费，时间是已有执行记录。',
        '支持真实大规模历史作答结构上的可部署性、成本及硬容量保证；同表保留所有合法基线。',
        'A图只包含148个小批次，不包含100k/全量案例；其余正文图不展示构造、路线生成、证书与输出耗时。',
        ['graph_evidence/results/operational/netease_hash100000*/result.json','graph_evidence/results/operational/netease_all_full*/result.json'])

def screening():
    allowed={z['id'] for z in load(PAPER/'graph_evidence/inputs/CASE_REGISTRY.json')['cases']}
    data=load(PAPER/'inputs/reference/operational/FALLBACK_DECISIONS.json')['rows']
    data=[z for z in data if z['case_id'] in allowed and not z['prior_catalog']]
    groups=defaultdict(list)
    for z in data:groups[z['fee_scenario'],z['strategy'],z['relative_tolerance']].append(z)
    rows=[]
    for (fee,strategy,tol),zs in sorted(groups.items(),key=lambda kv:(kv[0][0]!='unit',kv[0][1]!='independent_primary',F(kv[0][2]))):
        stops=sum(z['status']=='certified_stop' for z in zs)
        used=sum(z['shared_phase_accounting_seconds_used'] for z in zs)
        avoided=sum(z['avoided_recorded_work_seconds'] for z in zs)
        full=sum(z['complete_shared_phase_accounting_seconds'] for z in zs)
        assert abs(used+avoided-full)<=1e-8*max(full,1)
        label=('Unit' if fee=='unit' else 'Hash')+' / '+('Independent rule' if strategy=='independent_primary' else 'Sequential rule')
        rows.append([label,100*F(tol),len(zs),stops,F(100*stops,len(zs)),used,avoided,100*avoided/full])
    assert len(rows)==16 and len(data)==19616
    add('T06','Certified stopping and avoided recorded computation.','可证停止决策及避免的已记录计算工作',
        ['Fee / stopping rule','Tolerance\n(%)','Budget\nsettings','Certified\nstops','Stop rate\n(%)','Recorded work\nused (s)','Recorded work\navoided (s)','Work avoided\n(%)'],rows,
        ['decimal','count','count','decimal','decimal','decimal','decimal'],
        'All application budget settings enter each tolerance. The independent rule stops only when independent collection satisfies the hard budget and its certified cost opportunity is within tolerance. The sequential development rule applies the same certificate to the first feasible candidate in the fixed method order. Tolerance is relative to independent expected fee. Used and avoided work sum recorded shared phases; avoided work is not a separately timed speedup. Empty feasible menus require further search unless an infeasibility certificate is available.',
        '每档容忍度覆盖全部应用预算设置。独立规则仅在独立采样满足硬预算且可证费用机会不超过阈值时停止；顺序开发规则按固定方法次序，对首个满足同一证书的可行候选停止。容忍度分母为独立期望费用。已用与避免工作按已记录共享阶段记账，不是另外测得的加速。没有可行候选时继续搜索，除非已有不可行证书。',
        '支持在保证费用机会损失界的同时节省可避免的设计计算；完整展示四档阈值。',
        'V16是候选剩余费用空间的分布，本表增加给定硬预算、容忍度和实际停止策略后的决策率与计算工作账。',
        ['inputs/reference/operational/FALLBACK_DECISIONS.json'])

def appendices():
    grid=load(PAPER/'results/PANEL_FRONTIER_SUMMARY.json')['rows'];groups=defaultdict(list)
    for z in grid:groups[z['m'],z['r']].append(z)
    rows=[]
    for (m,r),zs in sorted(groups.items()):
        counts=[]
        for limit in ['unrestricted','common','identity']:
            byfee=[sum(x['status']=='optimal' for x in zs if x['limits']==limit and x['fee']==fee) for fee in ['unit','forward','reverse']]
            assert len(set(byfee))==1
            counts.append(byfee[0])
        rows.append([f'{m} / {r}',*counts,45-3*sum(counts),sum(z['status']=='optimal' for z in zs)])
    assert sum(r[-1] for r in rows)==264 and sum(r[-2] for r in rows)==591
    add('A1','Complete feasibility boundaries across workload profiles.','全部工作量情景的可行性边界',
        ['Tasks / r','Unrestricted\nfeasible budgets','Common-limit\nfeasible budgets','Identity-limit\nfeasible budgets','Infeasible\nfee-budget cells','Certified\noptimal cells'],rows,['count']*5,
        'Each family has five hard budgets, three workload profiles and three fee profiles. Feasibility is identical across fees, so its three duplicate columns are collapsed. Feasible-budget counts range from zero to five. All 855 cells remain represented. The common individual necessary limit need not be jointly attainable: for 32 tasks and r=4, two limits of 26 imply a nonnegative-product expectation of −28/25, certifying joint infeasibility.',
        '每个任务/预算族包含五档硬预算、三种限额、三种费用。可行性与费用相同，故合并三套重复列；预算可行数取0至5。全部855格均保留。逐人必要限额不保证联合可行：32任务、r=4时，两人限额26导致非负乘积的期望为−28/25，从而不可行。',
        '补充完整可行性与紧限额代价。','正文图只显示相应合法分布与费用比较；本表补足全部不可行边界。',['results/PANEL_FRONTIER_SUMMARY.json'],placement='appendix')
    price=load(PAPER/'results/PANEL_PRICING_SUMMARY.json');g=defaultdict(list)
    for z in price['uncertain']:g[z['m'],z['r'],z['fee_id'],z['limit_id'],tuple(z['interval'])].append(z)
    rows=[]
    for (m,r,fee,lim,interval),zs in sorted(g.items(),key=lambda kv:(*kv[0][:-1],F(kv[0][-1][0]),F(kv[0][-1][1]))):
        assert len(zs)==21
        label=f'{m}/{r} '+fee+' / '+lim
        rows.append([label,F(interval[0]),F(interval[1]),sum(len(z['policy_mixture'])>1 and F(z['worst_regret'])>0 for z in zs),
                     avg(F(z['worst_regret']) for z in zs),max(F(z['worst_regret']) for z in zs),
                     avg(F(z['expected_reserve']) for z in zs),avg(F(z['expected_fee']) for z in zs)])
    assert len(rows)==32 and sum(r[3] for r in rows)==66
    add('A2','Uncertain premium intervals across all registered policy families.','所有登记政策族的报价不确定性',
        ['Tasks/r fee / limits','Premium\nlower','Premium\nupper','Mixed\nsettings','Mean worst\nregret','Maximum\nworst regret','Mean\nreserve','Mean normal\nfee'],rows,['decimal','decimal','count']+['decimal']*4,
        'Each row covers all 21 combinations of seven SLA levels and three reservation prices within the stated interval. All 672 settings are included, including zero-regret and pure-policy solutions. Regret is relative to the best lawful candidate at each quotation in the finite generated policy menu; it is not regret against an unknown global policy frontier. Prices use normal activation-cost units.',
        '每行覆盖相应费率区间内七档SLA与三档预留价格的全部21项组合。全部672项设置包括零遗憾和纯政策解均保留。遗憾相对每个报价下已生成有限合法菜单中的最优候选，不是未知全局政策前沿；费用为常规激活费单位。',
        '补充不确定报价下的政策范围与零变化情景。','正文图不含报价决策；本表保留完整不确定性边界，不只挑需要混合的情景。',['results/PANEL_PRICING_SUMMARY.json'],placement='appendix')
    source=load(EXP/'inputs/OWNED_SOURCE_TABLES.json')
    rows=[]
    def old_rows(key):
        body=source[key].split('\\midrule',1)[1].split('\\bottomrule',1)[0]
        for line in body.split('\\\\'):
            parts=[x.strip() for x in line.strip().split('&')]
            if len(parts)<2:continue
            parts=[re.sub(r'\\phantom\{[^}]*\}','',x) for x in parts]
            yield parts
    for z in old_rows('tab:external'):
        rows.append(['Wave 1 / '+z[0],F(z[1]),F(z[2]),F(z[3]),F(z[4])])
    for z in old_rows('tab:wave2main'):
        train=0 if z[0] in {'Constant','Base LM, sum','Base LM, token mean'} else 2048
        rows.append(['Wave 2 / '+z[0]+(f' / b{z[1]}' if train else ''),train,F(z[5]),F(z[6]),F(z[7])])
    assert len(rows)==23
    add('A3','Directional predictions with complete strong references.','方向预测及完整强参照',
        ['Evaluation wave / method','Training\njudgments','Participation\nevents','Calibrated\nCE','Calibrated\nBrier'],rows,['count']+['decimal']*3,
        'Every method and the base-sum, base-token-mean and constant references in the two released directional evaluations are retained. Scores average the two selected fitted seeds after development calibration; collection events also average fitted seeds. Wave 1 contains 1,024 prompts and 3,416 votes; wave 2 contains 1,024 prompts and 3,367 votes. These two-role direction targets differ from the four-person midpoint-median target in Figure V05. No prediction-superiority or equivalence claim follows from matched sampling moments.',
        '保留两次方向评价的全部方法以及基础总和、基础词元均值、常数强参照。得分为开发校准后两个选定拟合种子的平均；接触事件也平均拟合种子。第一波1024提示、3416票；第二波1024提示、3367票。双角色方向目标不同于图V05四人中点中位数目标。矩匹配不推出预测优越或等价。',
        '完整保留神经学习中性及不利结果与强基础模型。','V05是序数目标，本表是不同方向目标的完整参照；不作为资源主线的质量改进证据。',['inputs/OWNED_SOURCE_TABLES.json'],placement='appendix')
    neural=load(PAPER/'inputs/reference/operational/NEURAL_AGREEMENT.json')
    logistic=load(PAPER/'inputs/reference/operational/LOGISTIC_VALIDATION.json')
    rows=[]
    for z in logistic['primary_contrasts']:
        lo,hi=z['descriptive_simultaneous_95_CE_interval']
        rows.append([f'Logistic CE / r={z["r"]}',60,z['CE_difference_coord_minus_independent'],lo,hi])
    baseline_names={'b32_independent_one_per_role':'Independent','b32_random_characters':'Random','base_lm_sum':'Base sum','base_lm_mean':'Base mean','constant':'Constant'}
    for z in neural['comparisons_report']:
        state='Cal.' if z['calibrated'] else 'Raw'
        lo,hi=z['descriptive_95_interval_pp']
        rows.append([state+' agreement pp / Graph−'+baseline_names[z['baseline']],1024,z['difference_percentage_points'],lo,hi])
    add('A4','Nonlinear learning contrasts and descriptive uncertainty.','非线性学习差异及描述性区间',
        ['Outcome / comparison','Resampling\nunits','Difference','Lower\nendpoint','Upper\nendpoint'],rows,['count','decimal','decimal','decimal'],
        'All displayed intervals have 95% descriptive coverage. Logistic differences are coordinated minus independent external CE; lower favors coordination. Its five-budget simultaneous intervals resample 60 matched briefs. Agreement differences are Graph minus each reference in percentage points, with prompt-resampling intervals over 1,024 prompts; higher favors Graph. The calibrated neural comparison is primary, raw is supplementary. Both fixed fits contribute their mean within a resampled unit. Intervals do not establish equivalence or independence of unknown cross-prompt annotator links.',
        '所列均为95%描述性区间。逻辑模型差异为协调减独立外部CE，较低有利；五预算同时区间对60个匹配简报重抽样。一致率差异为图方法减参照，单位为百分点，较高有利；区间对1024提示重抽样。神经校准比较为主要状态，原始比较为补充。每个重抽样单元先平均两个固定拟合。区间不能确立等价或未知跨提示人员连接的独立性。',
        '明确保留非线性终点不受二阶矩合同保护的证据。','C图展示逐拟合分布，V26展示固定参数更新；本表补充配对区间、强参照和精确抽样单位。',['inputs/reference/operational/NEURAL_AGREEMENT.json','inputs/reference/operational/LOGISTIC_VALIDATION.json'],placement='appendix')
    x=load(EXP/'inputs/ILLUSTRATIVE_PANEL_LAW.json');rows=[]
    fees=list(map(F,x['fees'])) if 'fees' in x else list(map(F,['1/2','1','1','2','4']))
    for i,(w,prob) in enumerate(zip(x['counts'],x['probabilities'])):
        assert sum(w)==10
        rows.append([str(i+1),F(prob),*w,sum(v>0 for v in w),sum(f for f,v in zip(fees,w) if v)])
    assert sum(r[1] for r in rows)==1 and sum(r[1]*r[-1] for r in rows)==F(19,3)
    assert sum(r[1]*r[-2] for r in rows)==F(15,4)
    for i in range(5):
        assert sum(r[1]*r[i+2] for r in rows)==2
        assert sum(r[1]*r[i+2]*(r[i+2]-1) for r in rows)==F(18,5)
        for j in range(i):assert sum(r[1]*r[i+2]*r[j+2] for r in rows)==F(18,5)
    add('A5','One exact attaining identity-preserving count law.','一个精确达到的身份保留计数分布',
        ['State','Probability','W1','W2','W3','W4','W5','Active\npeople','Activation\nfee'],rows,['fraction']+['count']*6+['fraction'],
        'This saved witness has ten one-ranking tasks, fees (0.5000,1,1,2,4), personal limits (3,3,10,10,10) and hard staffing budget four. Conditional on a count state, tasks are uniformly permuted. Probabilities and fees are exact fractions. Expected fee is 19/3 and expected participation 15/4; other optimal witnesses may differ. The table supplies the joint law, whereas Figure V09 shows reviewer-wise marginals.',
        '该保存见证有十项单排名任务，费用(0.5000,1,1,2,4)，个人上限(3,3,10,10,10)，硬人员预算4。给定计数状态后均匀置换任务。概率和费用保留精确分数。期望费用19/3、期望参与15/4，其他最优见证可不同。本表给出联合分布，图V09给出逐人的边际分布。',
        '为正文的身份保留方法提供可直接重建的完整达到律。','正文V09仅有边际；联合状态是数学实施明细，放附录。',['inputs/ILLUSTRATIVE_PANEL_LAW.json'],placement='appendix')

def encode(x):
    if isinstance(x,F):return str(x)
    raise TypeError(type(x).__name__)

def main():
    ranking_profiles();model_certificates();pricing();network_menu();large_networks();screening();appendices()
    assert len(TABLES)==11 and sum(z['placement']=='main' for z in TABLES)==6
    # Tiny numerical checks for the descriptive definitions and the display-only pass.
    assert sum(F(k,3) for k in [0,1,2,3])==2
    assert len({z['id'] for z in TABLES})==len(TABLES)
    (BASE/'TABLE_DATA.json').write_text(json.dumps(TABLES,ensure_ascii=False,indent=2,default=encode)+'\n',encoding='utf-8')
    (BASE/'INPUT_MANIFEST.json').write_text(json.dumps(INPUTS,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for t in TABLES:
        print(t['id'],t['placement'],len(t['rows']),'x',len(t['headers']),flush=True)

if __name__=='__main__':main()
