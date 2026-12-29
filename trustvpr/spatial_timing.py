"""Measure true early termination once per identical frame, policy and computation path."""
import json
from collections import defaultdict
from time import perf_counter_ns
from zipfile import ZipFile
import torch
import numpy as np
from .spatial import OUT,MODES,PROBES,d,settings,route,encode,pool,stop,update,groups,write_table
from .spatial_features import load,stages,read_image,normalize

SAMPLES = 20


@torch.inference_mode()
def main():
    enc = load()
    heads,gates = torch.load(OUT/"model.pt",weights_only=True,map_location="cpu")
    cuts = json.loads((OUT/"cuts.json").read_text())
    thresholds = {k:{i:np.array(a) for i,a in v.items()} for k,v in cuts.items()}
    rows = []
    rng = np.random.default_rng(1212)
    run_id = 0
    for split,ds,pairs,part in list(groups())[1:]:
        with ZipFile(ds.DEFAULT_ARCHIVE) as archive:
            for e,pair in pairs.items():
                frames = ds.read_sequences(archive,e)[1][part]
                z = dict(np.load(OUT/f"{split}_{e}.npz"))
                np.testing.assert_array_equal([f.number for f in frames],z["ids"])
                a = d.read(split,pair[0])
                bank = {(m,k):encode(split,pair[0],k,m,heads[m][k]) for m in MODES for k in d.LAYERS}
                states = {s:list(route(z,cuts,s)) for s in settings()}

                def run(i,s):
                    m,layout,policy,b = s
                    price = states[s][i][3]  # state immediately before frame i
                    start = perf_counter_ns()
                    x = enc.transform(read_image(archive,frames[i])).unsqueeze(0)
                    for k,v in stages(enc.model,x,PROBES.get(layout,())):
                        if k=="full":
                            y = a["ids"][(a["full"]@v[0]).argmax()].item()
                            break
                        head = heads[m][k]
                        descriptor = normalize(v[:,0]) if m=="cls" else pool(v[:,1:],m,head.get("att"))
                        p,f = d.lookup(d.project(descriptor,head),bank[m,k],a["ids"])
                        score = d.confidence(f,gates[m][k]).item()
                        if stop(score,thresholds[m+layout][k],b,price):
                            y = p.item()
                            break
                    next_price = update(price,k=="full",b)
                    elapsed = (perf_counter_ns()-start)/1e6
                    return elapsed,k,y,next_price

                for s in (("salad","none","base",100),*((m,"double","online",90) for m in MODES)):
                    run(0,s)
                sample = [rng.choice(x) for x in np.array_split(np.arange(len(frames)),SAMPLES)]
                for i in rng.permutation(sample):
                    by_path = defaultdict(list)
                    for s,seq in states.items():
                        by_path[s[:3]+(seq[i][1],)].append(s)
                    jobs = list(by_path.values())
                    for j in rng.permutation(len(jobs)):
                        choices = jobs[j]
                        rep = choices[rng.integers(len(choices))]
                        ms,k,y,new_price = run(i,rep)
                        run_id += 1
                        for s in choices:
                            m,layout,policy,b = s
                            frame,old,pred,price = states[s][i]
                            if s==rep and i+1<len(frames) and old==k:
                                assert new_price==states[s][i+1][3]
                            rows.append(dict(scene=e,pool=m,layout=layout,policy=policy,budget=b,frame=frame,
                                             run_id=run_id,measured_budget=rep[3],ms=ms,exit=k,prediction=y,
                                             same_exit=int(k==old),same_pred=int(y==pred)))
                write_table(OUT/"timing.csv",rows)
                print(e,len(rows),run_id,flush=True)


if __name__=="__main__":
    main()
