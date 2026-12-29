"""Check historical endpoints and strict exclusion of the target external family."""
from .exp19 import *


def audit():
    block = data()
    z = np.load(OUT/"features.npz")
    rows = []
    for s in N:
        for exp in [17,18]:
            df = pd.read_csv(Path("results/deploy17/run17")/f"{s}.csv" if exp==17 else RAW/f"{s}.csv.gz")
            if exp==17:
                df["depth"] = 0
            for k in ([0] if exp==17 else [6,8,10]):
                ranks = priorities(old_gate() if exp==17 else new_gates()[str(k)],block[322,k],s)
                p = "322_"+s+"_"
                full = z[p+"full"]
                early = z[p+str(k)][:,0]
                for g,rank in ranks.items():
                    masks = route(rank)
                    subset = df[(df.depth==k)&(df.gate_name==g)].sort_values(["budget","i"])
                    actual = subset.call.values.reshape(masks.shape)
                    pred = subset.pred.values.reshape(masks.shape)
                    rows.append(dict(exp=exp,scene=s,depth=k,gate=g,n=masks.size,
                        changed_calls=np.sum(actual!=masks),changed_predictions=np.sum(pred!=np.where(masks,full,early)),
                        path_prediction_errors=np.sum(pred!=np.where(actual,full,early))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"reproduction.csv",index=False)
    print(df.groupby("exp").sum(numeric_only=True))
    print(str(z["gpu"]))
    print("correctable counts")
    for key,d in block.items():
        print(key,[int(((d[s][1]>0)&(d[s][2]==0)).sum()) for s in N])


if __name__=="__main__":
    audit()
