"""EXP-09. Replay frozen EXP-08 priorities without an end-of-stream signal."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .mixed import OUT as MIX, tr, r, og, fu, B, top_k_scores

OUT = Path("results/horizon")
KEY = ("shared","gain","boosting")
W = 20


def priorities():
    params = {(v["architecture"],v["target"],v["model"],v["config"]):v
              for v in json.loads((tr.PREV/"calibration.json").read_bytes())}
    prior = {int(k):v for k,v in params[KEY+("ABC",)]["prior"].items()}
    align = json.loads((MIX/"calibration.json").read_bytes())["align"]["_".join(KEY)]
    nl = r.nordland.NL_EXPERIMENTS
    gp = r.gardens_point.GP_EXPERIMENTS
    bank = r.banks(r.nordland,nl)
    models = tr.fit(bank,params,{KEY:"ABC"})
    for pairs,part in [(nl,r.nordland.ROUTE_SPLITS["test"]),(gp,slice(None))]:
        if pairs is gp:
            bank = r.banks(r.gardens_point,gp)
        routes = r.routes(bank,pairs,part)
        for e,pair in pairs.items():
            route = routes[e,"shared"]
            pack = dict(np.load(MIX/(e+"_shared.npz")))
            for k in ("ids","first","full"):
                np.testing.assert_array_equal(pack[k],getattr(route,k))
            idx = pack["idx"]
            ref,q = (bank["salad"][k].select(part) for k in pair)
            ix,_ = top_k_scores(r.cosine_scores(q.vectors[:,:r.DIM],ref.vectors[:,:r.DIM]),10)
            ids = np.array([f.number for f in ref.frames])[ix]
            hist = [tr.histories(route.x[p],ids[p]) for p in idx]
            def estimate(c):
                x = np.column_stack([route.x[idx.ravel()]]+[np.vstack([z[k] for z in hist]) for k in c])
                return fu.predict(models,KEY+(c,),x).reshape(idx.shape)
            score = np.where(pack["history"]==2,estimate("ABC"),align["slope"]*estimate("AB")+align["bias"])
            known = og.online(-score,prior)
            np.testing.assert_array_equal(np.packbits(known,axis=2),pack["gain_boosting_history"])
            yield e,pack,score,prior,known


def control(score,prior):
    # Rows are independent replays. No history is shared across rows or budgets.
    b = np.array(B)[None,:]/100
    seed = -np.array([prior[k] for k in B])
    hist = np.tile(seed,(len(score),1))
    price = np.broadcast_to(1-b,hist.shape).copy()
    tokens = np.zeros_like(price)
    calls = {k:[] for k in ("fixed","quantile","bucket","dual","strict")}
    recent = []
    for x in score.T:
        u = x[:,None]
        request = u >= np.quantile(hist,1-b.ravel(),axis=1).T
        calls["fixed"].append(u>=seed)
        calls["quantile"].append(request)
        tokens = np.minimum(4,tokens+b)
        take = request & (tokens>=1-1e-9)
        tokens -= take
        calls["bucket"].append(take)
        rank = np.interp(u,seed[::-1],b.ravel(),left=0,right=1)
        take = rank>=price
        price += .05*(take-b)
        calls["dual"].append(take)
        take = request & (sum(recent)<np.rint(W*b))
        calls["strict"].append(take)
        recent = (recent+[take])[-(W-1):]
        hist = np.column_stack((hist,u))[:,-64:]
    return {k:np.stack(v,axis=-1) for k,v in calls.items()}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    for e,pack,score,prior,known in priorities():
        masks = control(score,prior)
        for name,v in control(score[:,:113],prior).items():
            np.testing.assert_array_equal(masks[name][:,:,:113],v)
        np.savez_compressed(OUT/(e+".npz"),score=score,prior=[prior[k] for k in B],known=known,
                            **masks,**{k:pack[k] for k in ("idx","ids","first","full")})
        print(e,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
