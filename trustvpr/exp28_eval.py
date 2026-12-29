"""Paired EXP-28 classification and exchange replays on ten frozen scenes."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from scipy.special import softmax
from .exp28_model import (OUT,TAGS,Path,np,p,e,joblib,threadpool_limits,hashlib,
                          json,pair_xy,features)
from .exp28_extract import CACHE
from .exp28_control import REPS
from .exp28_classify import CLASS,measures,clusters
from .exp24_model import project
from .exp25 import stats,prev
import pandas as pd

W = (4,8,16)
ROUTE = ("r1","risk","swaps","corrections","harms","add_rate","harm_rate","gap_pp","vs_base")
ORACLE = "local_oracle"
POLICIES = (*TAGS,"F0_newrisk","DCXL_newrisk")


def read_models(dom,cfg):
    info = cfg["models"][dom]
    trees = {}
    for name in TAGS:
        if name.startswith("tree"):
            source = OUT/f"{dom}_{name}.joblib"
            assert info["models"][name]==hashlib.sha256(source.read_bytes()).hexdigest()
            trees[name] = joblib.load(source)
    return info,trees


def predictions(base,aug,b,info,trees,alt):
    n = len(base)
    i,j = np.indices((n,n)).reshape(2,-1)
    h = features(base[i],base[j],b)
    risk = project(h,info["risk"])>=0
    for tag in TAGS:
        x = pair_xy(h,aug,i,j,b,tag)
        if tag in trees:
            prob = trees[tag].predict_proba(x)
        else:
            a = np.array(info["models"][tag])
            prob = softmax(x@a[:,1:].T+a[:,0],axis=1)
        gain = prob[:,2]-prob[:,0]
        table = np.where((gain>0)&risk,gain,-np.inf).reshape(n,n)
        yield tag,table,prob.reshape(n,n,3)
        if tag in ("F0","DCXL"):
            enhanced = x if tag=="DCXL" else pair_xy(h,aug,i,j,b,"DCXL")
            allow = project(enhanced,alt)>=0
            yield tag+"_newrisk",np.where((gain>0)&allow,gain,-np.inf).reshape(n,n),None
            del enhanced
        del x,prob


def run(scene):
    with threadpool_limits(limits=1):
        cfg = json.loads((OUT/"frozen.json").read_text())
        assert hashlib.sha256((OUT/"features.npz").read_bytes()).hexdigest()==cfg["features_sha"]
        dom = e.FAMILY.get(scene,"NL")
        info,trees = read_models(dom,cfg)
        assert scene not in info["sources"] and all(e.FAMILY[s]!=dom for s in info["sources"][1:])
        alt = json.loads((OUT/"risk_models.json").read_text())[dom]
        extra = (np.load(OUT/"features.npz")[scene]-info["center"])/info["scale"]
        c = np.load(CACHE/f"control_{scene}.npz")
        x,a,f = c["x"],c["a"],c["f"]
        n = len(a)
        assert len(extra)==n
        g,r = (f==0).astype(int)-(a==0),a-f
        ix = c["ix"].astype(int)
        gs,rs = g[ix],r[ix]
        frozen = {w:np.load(p.OUT/f"calls_{w}.npz") for w in W}
        class_arr = np.empty((3,10,len(TAGS),len(CLASS),REPS+1))
        outcomes = np.empty((3,9,len(POLICIES)+1,5,REPS+1))
        masks = {}
        # Adjacent scene directions with common order share block draws.
        group,draws = clusters(n,16,2800+["NL","GP","Corridor","Oxford","KITTI","Tokyo"].index(
            e.FAMILY.get(scene,scene)),REPS)
        pools = {w:[] for w in W}
        for bi,b in enumerate(e.B):
            base = c[f"base{b}"]
            loss = np.where(base,f[ix],a[ix])
            init = (loss==0).mean(1)*100
            u,d = c[f"u{b}"],c[f"d{b}"]
            ij = {w:c[f"pairs{b}_{w}"].T for w in W}
            tables,probabilities = {},{w:[] for w in W}
            for tag,table,prob in predictions(x,extra,b,info,trees,alt):
                tables[tag] = table
                if prob is None:
                    continue
                for w in W:
                    i,j = ij[w]
                    probabilities[w].append(prob[i,j])
            for wi,w in enumerate(W):
                i,j = ij[w]
                y = np.sign(g[i]-g[j])
                pr = np.stack(probabilities[w])
                pools[w].append((y,pr,group[i]))
                for ti,probs in enumerate(pr):
                    class_arr[wi,bi,ti] = measures(y,probs,group[i],draws)
                choices = p.route(ix,base,u,d,tables,w)
                choices[ORACLE] = c[f"oracle{b}_{w}"]
                np.testing.assert_array_equal(choices["F0"][0],frozen[w][f"{scene}_{b}_cost"])
                for ti,tag in enumerate((*POLICIES,ORACLE)):
                    mask = choices[tag]
                    v = stats(mask,base,gs,rs,loss,w)
                    hit = ((mask&~base)&(gs==1)).sum(1)
                    outcomes[wi,bi,ti] = np.stack((v[0],v[1],v[2],hit,v[3]))
                    assert np.all(abs(v[0]-init)<=2+1e-9)
                    masks[f"{w}_{b}_{tag}"] = mask[0]
            if bi in (0,4,8):
                print(scene,b,flush=True)
        for wi,w in enumerate(W):
            y,z,h = zip(*pools[w])
            for ti,prob in enumerate(np.concatenate(z,1)):
                class_arr[wi,9,ti] = measures(np.concatenate(y),prob,np.concatenate(h),draws)
        np.savez_compressed(OUT/f"calls_{scene}.npz",**masks)
        np.savez_compressed(CACHE/f"eval_{scene}.npz",classes=class_arr,outcomes=outcomes)


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,prev.SCENES))


if __name__=="__main__":
    main()
