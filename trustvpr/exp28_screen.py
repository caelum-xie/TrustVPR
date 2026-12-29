"""Quantify how many beneficial swaps the frozen veto makes unavailable."""
from .exp28_model import p,features,np,e,OUT,WINDOWS,threadpool_limits
from .exp28_extract import CACHE
from .exp24_model import project
import pandas as pd


def main():
    refs,_=p.models()
    result=[]
    for s in p.prev.SCENES:
        z=np.load(CACHE/f"control_{s}.npz")
        x=z["x"]
        g=(z["f"]==0).astype(int)-(z["a"]==0)
        saved=z["a"]-z["f"]
        ref=refs[e.FAMILY.get(s,"NL")]
        for b in e.B:
            for w in WINDOWS:
                i,j=z[f"pairs{b}_{w}"].T
                positive=g[i]>g[j]
                ok=project(features(x[i],x[j],b),ref["risk"])>=0
                valid=positive&(saved[i]>=saved[j])
                result.append(dict(scene=s,budget=b,window=w,pairs=len(i),
                    positive=positive.sum(),passed=ok.sum(),passed_positive=(positive&ok).sum(),
                    nonworsening_positive=valid.sum(),blocked_nonworsening=(valid&~ok).sum()))
    d=pd.DataFrame(result)
    d.to_csv(OUT/"screen.csv",index=False)
    print(d.groupby("window").sum(numeric_only=True).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
