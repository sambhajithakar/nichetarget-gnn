"""Stage 3b in-vitro induction tests (pre-specified in results/transniche/PRESPECIFIED_INVITRO.md)."""
import json, gzip, sys, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from scipy.optimize import nnls
R='results/transniche'; out=f'{R}/invitro'
cytosig, fpkm = sys.argv[1], sys.argv[2]
d=json.load(open(f'{R}/train/train_summary.json'))['top50']
univ=sorted(set(pd.read_csv(f'{R}/train/train_pair_scores.csv.gz').gene))
sets={}
for m in ['M2','M3','M4']:
    for p in d[m]:
        g,a=p.split('|'); sets.setdefault(a,set()).add(g)
res={'n_universe':len(univ),'set_sizes':{a:len(s) for a,s in sets.items()}}
def holm(ps):
    o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for i,k in enumerate(o): run=max(run,(m-i)*ps[k]); adj[k]=min(1,run)
    return adj.tolist()
def test(vals, S):
    inn=[g for g in vals.index if g in S]; bg=[g for g in vals.index if g not in S]
    p=mannwhitneyu(vals[inn],vals[bg],alternative='greater').pvalue
    return dict(n_set=len(inn),n_bg=len(bg),med_set=float(vals[inn].median()),med_bg=float(vals[bg].median()),p=float(p))
# ---- Test A: CytoSig
cs=pd.read_csv(cytosig,sep='\t',index_col=0); cs=cs.loc[cs.index.intersection(univ)]
partner={'tnk':cs['IFNG'],'myeloid':cs[['TNFA','IL1B','IL6','OSM']].mean(1),'fibroblast':cs['TGFB1']}
A={a:test(partner[a],sets[a]) for a in ['tnk','myeloid','fibroblast']}
for a,h in zip(A,holm([A[a]['p'] for a in A])): A[a]['p_holm']=h; A[a]['supported']=bool(h<0.05 and A[a]['med_set']>A[a]['med_bg'])
A['neg_controls']={'tnk_vs_TGFB1':test(cs['TGFB1'],sets['tnk']),'myeloid_vs_TGFB1':test(cs['TGFB1'],sets['myeloid']),'fibroblast_vs_IFNG':test(cs['IFNG'],sets['fibroblast'])}
A['n_universe_in_cytosig']=int(len(cs)); res['A_cytosig']=A
# ---- Test B: GSE304137
f=pd.read_csv(fpkm,sep='\t',index_col=0); f=f.groupby(level=0).sum()
grp=lambda pre:f[[c for c in f.columns if c.startswith(pre)]].mean(1)
T=grp('231_3d'); M={'M1':grp('m1_'),'M2':grp('m2_')}; C={'M1':grp('231m1'),'M2':grp('231m2')}
B={}; resid_all={}
for k in ['M1','M2']:
    keep=(pd.concat([T,M[k],C[k]],axis=1).max(1)>=1)
    X=np.c_[T[keep],M[k][keep]]; coef,_=nnls(X,C[k][keep].values)
    r=np.log2((C[k]+1)/(coef[0]*T+coef[1]*M[k]+1)); raw=np.log2((C[k]+1)/(T+1))
    ru=r[r.index.isin(univ)&keep]; rawu=raw[raw.index.isin(univ)&keep]
    resid_all[k]=r
    B[k]=dict(alpha_tumour=float(coef[0]),beta_macrophage=float(coef[1]),
      macrophage_fraction=float(coef[1]/(coef.sum())),
      primary_myeloid_residual=test(ru,sets['myeloid']),
      raw_fc_myeloid=test(rawu,sets['myeloid']),
      tnk_residual=test(ru,sets['tnk']),
      fibroblast_residual=test(ru,sets['fibroblast']),
      # descriptive: how much of the raw signal does the mixture explain
      macro_over_tumour_myeloid_set=float(np.log2((M[k]+1)/(T+1))[[g for g in ru.index if g in sets['myeloid']]].median()))
for k,h in zip(['M1','M2'],holm([B[k]['primary_myeloid_residual']['p'] for k in ['M1','M2']])):
    B[k]['primary_p_holm']=h; m=B[k]['primary_myeloid_residual']; B[k]['supported']=bool(h<0.05 and m['med_set']>m['med_bg'])
res['B_gse304137']=B
json.dump(res,open(f'{out}/invitro_results.json','w'),indent=1)
# per-gene table
rows=[]
for a,S in sets.items():
    for g in sorted(S):
        rows.append(dict(gene=g,axis=a,cytosig_partner=float(partner[a].get(g,np.nan)) if a in partner else np.nan,
          resid_M1=float(resid_all['M1'].get(g,np.nan)),resid_M2=float(resid_all['M2'].get(g,np.nan)),
          fpkm_tumour3D=float(T.get(g,np.nan)),fpkm_M1=float(M['M1'].get(g,np.nan)),fpkm_M2=float(M['M2'].get(g,np.nan)),
          fpkm_coc_M1=float(C['M1'].get(g,np.nan)),fpkm_coc_M2=float(C['M2'].get(g,np.nan))))
pd.DataFrame(rows).to_csv(f'{out}/invitro_per_gene.csv',index=False)
print(json.dumps(res,indent=1))
