"""Render the frozen numeric table payload as editable, standalone LaTeX."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal, localcontext, ROUND_HALF_UP
import csv, json, re
from itertools import groupby

BASE=Path(__file__).resolve().parent
DATA=json.loads((BASE/'TABLE_DATA.json').read_text(encoding='utf-8'))



def esc(s):
    s=str(s)
    for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:s=s.replace(a,b)
    return s

def number(x,kind):
    if x is None:return '—'
    f=F(x)
    if kind=='count':
        assert f.denominator==1
        return f'{f.numerator:,}'
    if kind=='fraction':return str(f)
    with localcontext() as ctx:
        ctx.prec=55
        v=Decimal(f.numerator)/Decimal(f.denominator)
        if f and (abs(v)<Decimal('0.0001') or kind=='scientific'):
            # Always retain tiny nonzero values; scientific coefficients have four decimals.
            return f'{v:.4E}'.replace('E','e')
        return format(v.quantize(Decimal('.0001'),rounding=ROUND_HALF_UP),'f')

def block(t,index):
    rows=[[str(row[0]),*[number(v,k) for v,k in zip(row[1:],t['formats'])]] for row in t['rows']]
    key=t['id']
    # Drop a decimal place only if every displayed value in its column has a zero there.
    for j,kind in enumerate(t['formats'],1):
        if kind!='decimal' or not all(re.fullmatch(r'-?\d+\.\d+',r[j]) for r in rows):
            continue
        places=max(len(r[j].split('.')[1].rstrip('0')) for r in rows)
        for row in rows:
            integer,decimals=row[j].split('.')
            row[j]=integer+('.'+decimals[:places] if places else '')
    pairs={'T01':('Criterion','Split'),'T02':('Tasks','$r$'),
           'T04':('Input family','Fee'),'T05':('Tasks / fee','Method')}
    headers=list(t['headers'])
    stub='l'
    grouped=[]
    if key in pairs:
        headers[:1]=pairs[key]
        stub='rr' if key=='T02' else 'll'
    for row in rows:
        if key in pairs:
            label,detail=row[0].rsplit(' / ',1)
            if key=='T05':
                tasks,fee=label.split()
                label=tasks.replace('100k','100,000')+' / '+fee
            grouped.append([label,detail,*row[1:]])
        else:
            grouped.append(row)
    if key=='T03':headers[0]='Tasks/$r$, fee / limits'
    header=' & '.join((r'\shortstack[l]{' if j<len(stub) and stub[j]=='l' else r'\shortstack{')+esc(h).replace('\n',r'\\')+'}' for j,h in enumerate(headers))
    padding=2.8 if key=='T05' else 3.5
    lines=[r'\begingroup',f'\\setlength{{\\tabcolsep}}{{{padding:.1f}pt}}',r'\renewcommand{\arraystretch}{1.05}',r'\begin{table}[htbp]',r'\centering',
           r'\caption{'+esc(t['title'])+r'}\label{tab:'+key+'}',
           r'\fontsize{9.25}{11}\selectfont',
           r'\begin{tabular}{@{}'+stub+'r'*(len(headers)-len(stub))+'@{}}',r'\toprule',header+r' \\',r'\midrule']
    for k,(label,items) in enumerate(groupby(grouped,key=lambda x:x[0])):
        group=list(items)
        if k:lines.append(r'\addlinespace[2pt]')
        cell=esc(label)
        if len(group)>1:cell=r'\multirow{'+str(len(group))+r'}{*}{'+cell+'}'
        for row in group:
            lines.append(' & '.join([cell,*map(esc,row[1:])])+r' \\')
            cell=''
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}',r'\endgroup']
    text=('\n'.join(lines)+'\n').replace('µs',r'\textmu{}s')
    folder=BASE/'tables';folder.mkdir(exist_ok=True)
    (folder/(t['id']+'.tex')).write_text(text,encoding='utf-8')
    with (folder/(t['id']+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow([h.replace('\n',' ') for h in t['headers']]);w.writerows(t['rows'])
    t['display_rows']=rows
    return text


if __name__=='__main__':
    titles={'T01': 'Variation in professional rankings by criterion and evaluation group.', 'T04': 'Staffing and cost gains from adding the XOR assignment.', 'T05': 'Staffing, fees and computation on the two largest responder networks.', 'T02': 'Count-program compression and exact solution certificates.', 'T03': 'Reservation and premium decisions across complete price families.', 'T06': 'Stopping decisions and computation avoided at four cost tolerances.'}
    for i,t in enumerate(DATA):
        if t['id'] in titles:
            t['title']=titles[t['id']]
            block(t,i)
