"""Point diagnostic: replace only the final pair scores with true outcomes."""
from .exp25 import (p,e,prev,OUT,np,pd,json,WINDOWS,predictions,policies,
                    old,threadpool_limits)


def run():
    cfg = json.loads((p.OUT/"frozen.json").read_text())
    frozen = np.load(p.OUT/"calls.npz")
    bank = e.data()[322,10]
    bank["KITTI"] = prev.prior.kitti()[0][10]
    bank["Tokyo"] = prev.tokyo.load()[0][10]
    rows = []
    for scene in prev.SCENES:
        x,a,f = bank[scene]
        model = cfg["models"]["10_"+e.FAMILY.get(scene,"KITTI")]
        ix = np.arange(len(x))[None,:]
        g = (f==0).astype(int)-(a==0)
        r = (a-f).astype(int)
        diff = g[:,None]-g[None,:]
        save = r[:,None]-r[None,:]
        truth = np.stack((diff,save),axis=-1)
        for b in e.B:
            key = f"10_{scene}_{b}_2_"
            base = frozen[key+"confidence"][None,:]
            u,d,raw,score,cost = predictions(x,model,b)
            for w in WINDOWS:
                for tag,val in (("learned",(u,d,raw,score,cost)),
                                ("true_score",(u,d,raw,truth,cost))):
                    masks = policies(ix,base,val,w)
                    for name,mask in zip(("joint","protected"),masks):
                        v = np.where(mask[0],f,a)
                        rows.append(dict(scene=scene,budget=b,window=w,method=name,score=tag,
                              r1=100*(v==0).mean(),risk=v.mean(),swaps=(mask&~base).sum()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT/"diagnostic.csv",index=False)
    z = t.pivot_table(index=["window","method"],columns="score",values="r1")
    z["recovered_pp"] = z.true_score-z.learned
    z.to_csv(OUT/"diagnostic_mean.csv")
    print(z)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
