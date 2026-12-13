"""Integer arithmetic replay of all vector medians and covariance entries."""
import hashlib,json
from itertools import zip_longest
from pathlib import Path

BASE=Path(__file__).resolve().parent
FIELDS=['helpful_pref','truthful_pref','harmless_pref','overall_pref']
LEVELS={'B-is-clearly-better':0,'B-is-slightly-better':1,'Tie':2,'A-is-slightly-better':3,'A-is-clearly-better':4}


def main():
    result=json.loads((BASE/'multicriteria/result.json').read_text());source=BASE.parents[1]/'data/derived/multipref.jsonl'
    outer=[[0]*4 for _ in range(4)];count=0;positive=0;total_bias=0;max_bias=0
    with source.open(encoding='utf-8') as a,(BASE/'multicriteria/panels.jsonl').open() as b:
        for line,saved in zip_longest(a,b):
            assert line and saved;r=json.loads(line);v=json.loads(saved);assert r['id']==v['id']
            people=r['groups']['expert']+r['groups']['normal'];values=[[LEVELS[p[f]] for f in FIELDS] for p in people]
            full=[sum(sorted(p[c] for p in values)[1:3]) for c in range(4)]
            partial=[[sorted(p[c] for j,p in enumerate(values) if j!=omit)[1] for c in range(4)] for omit in range(4)]
            residual=[[2*p[c]-full[c] for c in range(4)] for p in partial]
            assert all(sum(p[c] for p in residual)==0 for c in range(4))
            assert [x/8 for x in full]==v['full_consensus'] and [[x/4 for x in p] for p in partial]==v['partial_consensus']
            for c in range(4):
                for d in range(4):
                    value=sum(p[c]*p[d] for p in residual)
                    assert value/256==v['covariance'][c][d];outer[c][d]+=value
            numerator=sum(max(p[:3]) for p in partial)-2*max(full[:3]);assert numerator>=0
            assert numerator/16==v['postquery_max_bias'];count+=1;positive+=numerator>0;total_bias+=numerator;max_bias=max(max_bias,numerator)
    assert count==result['panels']==10461 and positive==result['postquery_max_bias_panels']
    assert total_bias/(16*count)==result['mean_postquery_max_bias'] and max_bias/16==result['max_postquery_max_bias']
    assert [[v/(256*count) for v in row] for row in outer]==result['mean_query_covariance']
    receipt={'passed':True,'panels':count,'covariance_entries_verified':16*count,'integer_unbiasedness_checks':4*count,
        'selection_bias_positive_panels':positive,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'result_sha256':hashlib.sha256((BASE/'multicriteria/result.json').read_bytes()).hexdigest(),
        'checker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (BASE/'MULTICRITERIA_INDEPENDENT_CHECK.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__=='__main__':main()
