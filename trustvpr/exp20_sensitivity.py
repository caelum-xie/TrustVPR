"""Post hoc intercept-only calibration on the original eight targets. No KITTI evaluation."""
from scipy.optimize import brentq
import pandas as pd
from . import exp20_model as m
from .exp20_eval import measures,calibration
from .exp20_model import np,e,OUT,json,threadpool_limits


def offsets(k,target,model,block):
    sets = [e.oof(k)]+[block[s] for s in model["sources"][1:]]
    dom = np.concatenate([np.repeat(d,len(t[0])) for d,t in zip(["NL"]+
                       [e.FAMILY[s] for s in model["sources"][1:]],sets)])
    x,a,b = (np.concatenate(col) for col in zip(*sets))
    x = (x-model["center"])/model["scale"]
    y = np.column_stack([(a>0).astype(int),m.events(a,b)])
    z = np.empty((len(x),2))
    for d in np.unique(dom):
        keep = dom!=d
        base = m.fit_base(x[keep],y[keep],dom[keep])
        z[~keep] = m.logits(x[~keep],base["hard"])
    np.testing.assert_allclose(model["cal"],m.calibrator(z,y[:,1:],dom),atol=1e-7)
    w = m.mass(dom)
    return [[brentq(lambda b:w@(m.expit(z[:,i]+b)-y[:,i+1]),-50,50),1.] for i in range(2)]


def main():
    frozen = json.loads((OUT/"frozen.json").read_text())["models"]
    blocks = e.data()
    rows = []
    for k in m.DEPTHS:
        block = blocks[322,k]
        cache = {}
        for s in e.N:
            target = e.FAMILY[s]
            model = frozen[f"{k}_{target}"]
            if target not in cache:
                cache[target] = offsets(k,target,model,block)
            x,a,b = block[s]
            v = np.vstack([block[val][0] for val in e.VAL])
            x,v = [(u-model["center"])/model["scale"] for u in (x,v)]
            w = e.weights(len(a),2000+m.TARGETS.index(target))
            scores = m.ranks(x,v,model["models"],cache[target])
            primary = m.ranks(x,v,model["models"],model["cal"])
            def metric(r):
                return measures(w,e.route(r),a,b).mean(0)
            r,p = scores["calibrated"]
            val = metric(r)
            y = m.events(a,b)
            cache["scene_"+s] = np.vstack([val,val-metric(primary["calibrated"][0]),
                                  val-metric(primary["confidence"][0]),
                                  *[calibration(w,p[:,i],y[:,i])[0] for i in range(2)]])
        row = dict(depth=k)
        for name,z in zip([a+b for a in ("","vs_cal_","vs_conf_") for b in ("r1","risk","miss_pp","miss_rate","severe")]
                          +["correct_ece","harm_ece"],np.mean([cache["scene_"+s] for s in e.N],0)):
            e.ci(row,name,z)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"offset_only.csv",index=False)
    print(pd.DataFrame(rows)[["depth","r1","vs_cal_r1","vs_conf_r1","correct_ece","harm_ece"]])


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
