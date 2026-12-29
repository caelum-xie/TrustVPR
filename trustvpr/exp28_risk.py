"""Exploratory two-by-two intervention after observing heavy source-gate filtering."""
from .exp28_model import p,e,m,OUT,features,pair_xy,pairs,threadpool_limits,json,np
from .exp24_model import ridge,project
from .exp28_extract import CACHE
import pandas as pd
from .exp28_screen import main as screen


def main():
    refs,specs=p.models()
    bank=e.data()[322,10]
    aug=np.load(OUT/"features.npz")
    cfg=json.loads((OUT/"frozen.json").read_text())
    trained={}
    for dom,info in cfg["models"].items():
        x,y,r,domain,w,harm,severe,i,j,b=pairs(specs["10_"+dom],bank)
        weight=m.mass(np.char.add(domain.astype(str),w.astype(str)))
        np.testing.assert_allclose(ridge(x,r,weight,.03),refs[dom]["risk"],atol=1e-9)
        extra=(np.vstack([aug[s] for s in info["sources"]])-info["center"])/info["scale"]
        z=pair_xy(x,extra,i,j,b,"DCXL")
        trained[dom]=ridge(z,r,weight,.03)
    (OUT/"risk_models.json").write_text(json.dumps(trained))
    rows=[]
    for s in p.prev.SCENES:
        dom=e.FAMILY.get(s,"NL")
        info=cfg["models"][dom]
        extra=(aug[s]-info["center"])/info["scale"]
        c=np.load(CACHE/f"control_{s}.npz")
        base=c["x"]
        g=(c["f"]==0).astype(int)-(c["a"]==0)
        r=c["a"]-c["f"]
        for b in e.B:
            for w in p.WINDOWS:
                i,j=c[f"pairs{b}_{w}"].T
                x=features(base[i],base[j],b)
                z=pair_xy(x,extra,i,j,b,"DCXL")
                ok=project(z,trained[dom])>=0
                good=(g[i]>g[j])&(r[i]>=r[j])
                rows.append(dict(scene=s,budget=b,window=w,passed_full=ok.sum(),
                    blocked_full=(~ok&good).sum(),riskier_full=(ok&(r[i]<r[j])).sum(),
                    riskier_base=((project(x,info["risk"])>=0)&(r[i]<r[j])).sum()))
    d=pd.read_csv(OUT/"screen.csv").merge(pd.DataFrame(rows),on=["scene","budget","window"],validate="one_to_one")
    d.to_csv(OUT/"screen_compare.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
