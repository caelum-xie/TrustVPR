"""Available matched-input controls on the three development scenes only."""
import pandas as pd
import numpy as np
from .exp41 import OUT,DEV,row


def main():
    data=pd.read_csv("results/exp37/queries.csv")
    data=data[(data.k==10)&(data["size"]==640)&(data.rule=="joint")&(data.cap>=512)]
    raw={}
    for s in DEV:
        ix=np.load(f"data/features/exp28/control_{s}.npz")["ix"].astype(int)
        z=data[data.scene==s]
        ref=z[(z.geometry=="F")&(z.cap==512)].sort_values("i").reset_index(drop=True)
        raw[s]={}
        for key,g in z.groupby(["cap","geometry"]):
            g=g.sort_values("i").reset_index(drop=True)
            np.testing.assert_array_equal(g.i,ix[0])
            x={}
            for k,v in dict(rescued=g.corrected&~ref.corrected,lost_fix=~g.corrected&ref.corrected,
                            new_harm=g.harmed&~ref.harmed,saved_harm=~g.harmed&ref.harmed).items():
                x[k]=v.to_numpy()[ix].sum(1)
            x["r1"]=100*g.hit.to_numpy()[ix].mean(1)
            x["delta_pp"]=100*(g.hit.astype(int)-ref.hit).to_numpy()[ix].mean(1)
            raw[s][key]=x
    rows=[]
    for scope,scenes in {**{s:[s] for s in DEV},"dev3":DEV}.items():
        for key in raw[scenes[0]]:
            vals=[raw[s][key] for s in scenes]
            rows.append(row(dict(scope=scope,cap=key[0],geometry=key[1]),
                      {k:(np.mean if k in ("r1","delta_pp") else np.sum)([t[k] for t in vals],axis=0) for k in vals[0]}))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"dev_controls.csv",index=False)
    print(d[d.scope=="dev3"]["cap geometry rescued lost_fix new_harm saved_harm r1 delta_pp delta_pp_lo delta_pp_hi".split()].round(3).to_string(index=False))


if __name__=="__main__":
    main()
