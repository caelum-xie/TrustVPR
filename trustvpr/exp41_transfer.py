"""Leave entire dataset families out of score-weight selection."""
import numpy as np
import pandas as pd
from .exp41 import OUT,intervals,SCENES

FAMILIES={"Nordland":["NL1","NL2"],"Gardens":["GP1","GP2","GP3"],
          "Oxford":["Oxford_Night","Oxford_Day"],"KITTI":["KITTI"],"Tokyo":["Tokyo"],"Corridor":["Corridor"]}


def main():
    q=pd.read_csv(OUT/"queries.csv")
    methods=["baseline"]+[f"weight_{k}" for k in (0,1,2,5,8,12,15)]
    a=q[q.method.isin(methods)].groupby(["scene","method"]).hit.mean().unstack()[methods]
    logs,folds=[],[]
    for name,held in FAMILIES.items():
        train=a.drop(index=held)
        selected=train.mean().idxmax()
        folds.append(dict(held_family=name,held_scenes=" ".join(held),method=selected,
                          source_r1=train[selected].mean()*100,test_gain_pp=100*(a.loc[held,selected]-a.loc[held,"baseline"]).mean()))
        logs.append(q[q.scene.isin(held)&(q.method==selected)].assign(method="family_holdout"))
    pd.DataFrame(folds).to_csv(OUT/"folds.csv",index=False)
    held=pd.concat(logs,ignore_index=True)
    assert len(held)==2556 and not held.duplicated(["scene","i"]).any()
    held.to_csv(OUT/"holdout_queries.csv",index=False)
    print(pd.DataFrame(folds).to_string(index=False))
    print(intervals(pd.concat([q,held],ignore_index=True),pd.read_csv(OUT/"failures.csv")).query(
        "scope=='macro10' and method=='family_holdout'")[["r1","delta_pp","delta_pp_lo","delta_pp_hi","rescued","new_harm","saved_harm","lost_fix"]].to_string(index=False))


if __name__=="__main__":
    main()
