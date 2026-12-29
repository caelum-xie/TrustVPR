"""Compact comparative tables for EXP-37."""
from .exp37_report import OUT,SCENES,KEY,PRIMARY
import pandas as pd


def main():
    df = pd.read_csv(OUT/"summary.csv")
    diag = pd.read_csv(OUT/"diagnosis.csv")
    x = df.set_index(["scope"]+KEY)
    rows = []
    for key in df[df.scope=="macro"][KEY].itertuples(index=False,name=None):
        t,b,g,m = [x.loc[(scope,)+key] for scope in (*SCENES,"macro")]
        k = key[0]
        original = [x.loc[(s,k,384,128,"H","local")] for s in SCENES]
        rows.append(dict(zip(KEY,key),Tokyo_net=t.net,KITTI_net=b.net,GP3_net=g.net,
                         GP3_harmed=g.harmed,macro_r1=m.r1,risk=m.risk,local_ms=m.local_ms,
                         all_improved=min(t.net,b.net,g.net)>0,
                         retain_KITTI=b.net>=original[1].net,
                         better_Tokyo=t.net>original[0].net,
                         protect_GP3=g.harmed<original[2].harmed and g.net>=0))
    table = pd.DataFrame(rows).sort_values(["k","macro_r1","local_ms"],ascending=[True,False,True])
    table.to_csv(OUT/"tradeoffs.csv",index=False)
    print(table.groupby("k")[["retain_KITTI","all_improved"]].sum())
    print(table[table.retain_KITTI & table.better_Tokyo & table.protect_GP3].round(3).to_string(index=False))
    print(table.groupby("k").head(3).round(3).to_string(index=False))
    q = pd.read_csv(OUT/"queries.csv")
    q[q.corrected|q.harmed].to_csv(OUT/"flips.csv",index=False)
    assert len(df)==440 and len(diag)==324
    assert not (q.corrected & q.harmed).any()
    assert ((df.r1-df.gain_pp+df.oracle_pp-df.oracle_r1).abs()<1e-7).all()
    assert (df.corrected-df.harmed==df.net).all()
    assert (df.corrected<=df.reachable).all()
    assert (df.r1<=df.oracle_r1+1e-8).all()
    assert (q.local_ms+q.global_ms-q.total_ms).abs().max()<1e-6
    assert (df[df.scope!="macro"].groupby(["scope","k"]).reachable.nunique()==1).all()
    assert (q.groupby(["scene","i","size","cap","geometry","rule"]).match_ms.diff().dropna()>=0).all()


if __name__=="__main__":
    main()
