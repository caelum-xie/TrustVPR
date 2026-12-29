"""Audit existing SALAD retrieval headroom without fitting a reranker."""
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    root=Path("results")
    q=pd.read_csv(root/"exp21/queries.csv.gz").query("depth==10")
    assert not q.duplicated(["scene","i"]).any()
    records=[]
    examples=[]
    for scene,z in q.groupby("scene"):
        correct=z.sort_values("i").full.to_numpy()==0
        row=dict(scene=scene,n=len(z),hits=int(correct.sum()),errors=int((~correct).sum()),r1_pct=100*correct.mean())
        if scene in ("GP1","GP2","GP3","NL1","NL2"):
            name=scene.lower()+"_salad"+("_test" if scene.startswith("NL") else "")
            v=pd.read_csv(root/name/"per_query.csv")
            ranks=v[[f"rank_{j}_frame" for j in range(1,11)]].to_numpy()
            hit=abs(ranks-v.ground_truth_frame.to_numpy()[:,None])<=2
            np.testing.assert_array_equal(hit[:,0],correct)
            for k in [1,5,10]:
                possible=hit[:,:k].any(1)
                np.testing.assert_array_equal(possible,v[f"hit_at_{k}"])
                row[f"r{k}_pct"]=100*possible.mean()
                row[f"recoverable_{k}"]=int((possible&~correct).sum())
            v["scene"]=scene
            v["first_valid_rank"]=np.where(hit.any(1),hit.argmax(1)+1,np.nan)
            examples.append(v)
        records.append(row)
    out=root/"route_a"
    out.mkdir(exist_ok=True)
    df=pd.DataFrame(records)
    df.to_csv(out/"headroom.csv",index=False)
    pd.concat(examples,ignore_index=True).to_csv(out/"candidates.csv",index=False)
    print(df.to_string(index=False))
    print(df.n.sum(),df.errors.sum(),df.r1_pct.mean())


if __name__=="__main__":
    main()
