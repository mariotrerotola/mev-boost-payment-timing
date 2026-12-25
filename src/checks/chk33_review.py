import pandas as pd, numpy as np
import os; R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+"/results/noP/robust/"
E=pd.read_parquet(R+"ph25/errors.parquet"); E=E[E.day.map(E[E.tau==-4].day.value_counts())>1000]
E=E[E.day!="2026-03-15"]; print("giorni",E.day.nunique())
def g(G,a,b):
    s=G.groupby("day")[[a,b]].sum().values; r=np.random.default_rng(0); i=r.integers(0,len(s),(2000,len(s)))
    return [round(100*x,2) for x in (1-s[:,0].sum()/s[:,1].sum(),*np.percentile(1-s[i,0].sum(1)/s[i,1].sum(1),[2.5,97.5]))]
for t in(-4,-2):
    for k in [0,1,2,3,None]:
        G=E[(E.tau==t)]; G=G if k is None else G[G.fold==k]
        print(t,k,"C|H,T",g(G,"HT+C","HT"),"C|H,T,B",g(G,"HT+C+B","HT+B"))
V=pd.read_csv(R+"vol_gain_days_d0.csv"); V=V[V.n>1000]
V["sig"]=V.sig.abs()
print(V.groupby("fold").agg(n=("day","size"),med=("sig","median"),mean=("sig","mean"),q75=("sig",lambda x:x.quantile(.75)),g=("g","mean")))
print("rho",V[["sig","g"]].corr("spearman").iloc[0,1],V.groupby("fold")[["sig","g"]].apply(lambda d:d.corr("spearman").iloc[0,1]).to_dict())
H=pd.read_csv(R+"ph28_horizons.csv")
for d in(4,2):
    r2=(12-d)/12; r=r2**.5; c=2/np.pi*((1-r2)**.5+r*np.arcsin(r)-1)/(1-2/np.pi); print("teoria",d,round(c*c,3))
    for k in ["0","1","2","3","all"]:
        q=H[H.fold.astype(str)==k].set_index("delta").gain; print("  ",k,round((q[d]-q[12])/(q[0]-q[12]),3))
print("exp(.375)",np.exp(.375))
