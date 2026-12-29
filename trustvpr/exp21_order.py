"""Separate marginal order preservation from signed-utility order changes."""
import pandas as pd
import numpy as np
from .exp21_model import OUT,CAL
from scipy.stats import kendalltau


def changes(a,b):
    i,j = np.triu_indices(len(a),1)
    keep = a[i]!=a[j]
    u,v = np.sign(a[i]-a[j])[keep],np.sign(b[i]-b[j])[keep]
    return dict(pairs=len(u),reversed_pct=100*np.mean(u*v<0),tied_pct=100*np.mean(v==0),
                kendall=kendalltau(a,b).statistic if np.ptp(b) and np.ptp(a) else np.nan)


def main():
    q = pd.read_csv(OUT/"queries.csv.gz",float_precision="round_trip")
    rows = []
    for (s,k),z in q.groupby(["scene","depth"]):
        probs = {}
        for name in CAL:
            a,b = (z[name+"_"+col].values for col in ("correct","harm"))
            probs[name] = (a,b,a-b)
        for name in CAL[1:]:
            for event,ref,test in zip(["correct","harm","net"],probs["raw"],probs[name]):
                result = changes(ref,test)
                if event!="net":
                    assert result["reversed_pct"]==0
                rows.append(dict(scene=s,scope="Tokyo" if s=="Tokyo" else "nine",depth=k,method=name,event=event,**result))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"order_changes.csv",index=False)
    print(df[(df.event=="net")&(df.depth==10)].groupby(["scope","method"])[["reversed_pct","tied_pct","kendall"]].mean())


if __name__=="__main__":
    main()
