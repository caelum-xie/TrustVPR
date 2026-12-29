"""Frozen unprojected L6/8/10 GeM auxiliaries. Never read query positions or full outputs."""
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .exp28_extract import CACHE,OUT

GROUPS = dict(D=["l1","max","fourth","energy_entropy","low_fraction","centroid_cos"],
              C=["soft_entropy","relative_margin","tail_gap","ref_cohesion","ref_min","top1_density"],
              X=["agree_6_10","agree_8_10","overlap_6_10","overlap_8_10",
                 "top10_retention","corr_6_10","corr_8_10","margin_sd"],
              L=["patch_coherence","near_mean","near_sd","far_mean","far_sd","norm_cv","norm_peak"])
NAMES = [k+"_"+s for k,keys in GROUPS.items() for s in keys]
VARIANTS = ("F0","D","C","X","L","DCXL","CXL","DXL","DCL","DCX")


def select(tag):
    return np.array([name[0] in tag for name in NAMES])


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)


def aux(gallery,query):
    layers = []
    for j in range(3):
        sl = slice(768*j,768*(j+1))
        q,g = query[:,sl].astype(float),gallery[:,sl].astype(float)
        sim = q@g.T
        idx = np.argsort(-sim,axis=1,kind="stable")[:,:10]
        vals = np.take_along_axis(sim,idx,axis=1)
        layers.append((idx,unit(sim-sim.mean(1,keepdims=True)),vals[:,0]-vals[:,1]))
    # Descriptor shape and relation to the label-free gallery centroid.
    energy = q**2
    desc = [q.sum(1),q.max(1),(energy**2).sum(1),
            -(energy*np.log(energy+1e-15)).sum(1),(q<.01).mean(1),q@unit(g.mean(0))]
    # Top ten distribution and visual neighborhood density, independent of reference order.
    weights = np.exp((vals-vals[:,:1])/.02)
    weights /= weights.sum(1,keepdims=True)
    cand = g[idx]
    mat = cand@cand.transpose(0,2,1)
    upper = mat[:,np.triu_indices(10,1)[0],np.triu_indices(10,1)[1]]
    # Remove self explicitly (partition does not guarantee first element is maximum).
    gg = g@g.T
    np.fill_diagonal(gg,-np.inf)
    density = -np.partition(-gg,4,axis=1)[:,:5]
    structure = [-(weights*np.log(weights+1e-15)).sum(1),layers[2][2]/(vals[:,0]-vals[:,9]+1e-8),
                 vals[:,4]-vals[:,9],upper.mean(1),upper.min(1),density.mean(1)[idx[:,0]]]
    ids = [a[0] for a in layers]
    agree = [(i[:,0]==idx[:,0]) for i in ids[:2]]
    overlap = [(i[:,:5,None]==idx[:,None,:5]).any(2).mean(1) for i in ids[:2]]
    retain = np.mean([(i==idx[:,:1]).any(1) for i in ids[:2]],0)
    corr = [(a[1]*layers[2][1]).sum(1) for a in layers[:2]]
    cross = [*agree,*overlap,retain,*corr,np.std([a[2] for a in layers],0)]
    result = np.column_stack((*desc,*structure,*cross,query[:,2304:]))
    assert result.shape==(len(query),len(NAMES)) and np.isfinite(result).all()
    return result


def load(name):
    z = np.load(CACHE/(name+".npz"))
    x = z["data"]
    assert x.shape==(len(z["files"]),2311)
    return z["files"],x


def build(needed=None):
    seq = [load("train"+str(i)) for i in range(2)]
    with ZipFile("data/exit18/train.zip") as z:
        for (files,_),names in zip(seq,json.loads(z.read("train.json"))):
            np.testing.assert_array_equal(files,names)
    # Exact EXP-18 held-fold direction order. No fitted head, no fold label exposure.
    parts = []
    for fold in range(3):
        sub = [x[340*fold:340*(fold+1)] for _,x in seq]
        for i in (1,0):
            parts.append(aux(sub[1-i],sub[i]))
    store = dict(NL_train=np.vstack(parts))
    with ZipFile("data/deploy17/frames.zip") as z:
        scenes = json.loads(z.read("config.json"))["scenes"]
    lookup = {}
    for scene,pair in scenes.items():
        if scene.startswith("val") or (needed is not None and scene not in needed):
            continue
        vec = []
        for suffix,records in zip(("r","q"),pair):
            files = [r[0] for r in records]
            if files[0] not in lookup:
                lookup[files[0]] = load(scene+suffix)
            names,x = lookup[files[0]]
            np.testing.assert_array_equal(names,files)
            vec.append(x)
        store[scene] = aux(*vec)
    if needed is not None:
        assert set(store)==set(needed)
        return store
    for scene,n in (("KITTI",300),("Tokyo",35)):
        names,x = load(scene)
        if scene=="KITTI":
            manifest = pd.read_csv("results/exp20/manifest.csv")
            np.testing.assert_array_equal(names,[f"{i:06d}.png" for i in manifest.frame])
            assert np.array_equal(manifest["query"],np.arange(len(x))>=n)
        else:
            np.testing.assert_array_equal(names,pd.read_csv("results/exp21/manifest.csv").file)
        store[scene] = aux(x[:n],x[n:])
    assert len(store)==11 and sum(map(len,store.values()))==4596
    np.savez_compressed(OUT/"features.npz",**store)
    (OUT/"features.json").write_text(json.dumps(dict(names=NAMES,groups=GROUPS,
        variants=VARIANTS,rows={s:len(x) for s,x in store.items()}),indent=2))
    print({s:x.shape for s,x in store.items()})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        build()
