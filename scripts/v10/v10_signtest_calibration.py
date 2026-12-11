"""v10 exploratory: simulation-calibrated sign test for 'above chance' counts in stage 2.
Null: the tumour's top-25 is a random draw from its common universe, with the tumour's observed number of
decided (untied) top genes; remaining slots are filled tie-aware (expectation over the tied pool).
P(tie-aware overlap > k^2/n) per tumour is estimated by simulation; the count of tumours above chance is
tested against the exact Poisson-binomial distribution. Input: results/revision/tie_audit/external_malignant_specific.csv"""
import csv,random,sys,json
src=sys.argv[1]; out=sys.argv[2]
rows=[]; seen=set()
for r in csv.DictReader(open(src)):
    k=(r['section'],r['method'])
    if r['section'].startswith('P') and k not in seen: seen.add(k); rows.append(r)
random.seed(20261211); NS=20000
def p_above(n,d,ch):
    D=set(range(25)); c=0
    for _ in range(NS):
        perm=random.sample(range(n),n); dec,pool=perm[:d],perm[d:]
        x=sum(g in D for g in dec)+(25-d)*sum(g in D for g in pool)/len(pool)
        c+= x>ch+1e-9
    return c/NS
res={}
for m in ['GNN','DE-unmasked','DE-niche','NbrCorr-niche','LR-niche']:
    ps=[];obs=0;per=[]
    for r in rows:
        if r['method']!=m: continue
        n,d,ch,o=int(r['n_common']),int(r['n_decided_section']),float(r['expected_chance']),float(r['overlap_tie_aware'])
        p=p_above(n,d,ch); ps.append(p); obs+=o>ch+1e-9; per.append(dict(tumour=r['section'],n=n,decided=d,chance=round(ch,3),overlap=o,p_null_above=round(p,3)))
    dist=[1.0]
    for p in ps:
        new=[0]*(len(dist)+1)
        for k,v in enumerate(dist): new[k]+=v*(1-p); new[k+1]+=v*p
        dist=new
    from math import comb
    res[m]=dict(above=obs,n=len(ps),p_calibrated=round(sum(dist[obs:]),4),p_binomial_half=round(sum(comb(len(ps),k) for k in range(obs,len(ps)+1))/2**len(ps),4),per_tumour=per)
    print(m,obs,'/',len(ps),'calibrated',res[m]['p_calibrated'],'binomial',res[m]['p_binomial_half'])
json.dump(res,open(out,'w'),indent=1)
