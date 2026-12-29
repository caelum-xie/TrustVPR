"""Real single-query CPU runs with paired path reuse across budgets."""
import json
from collections import defaultdict
from time import perf_counter_ns
from zipfile import ZipFile
import numpy as np
import torch
from .spatial_gain import OUT,BASE,GATES,settings,step,score,replay,sp,d,groups,write_table
from .spatial_features import load,read_image,stages


@torch.inference_mode()
def main():
    enc = load()
    head = torch.load(sp.OUT/"model.pt",weights_only=True,map_location="cpu")[0]["gem"]["10"]
    gates = torch.load(OUT/"gates.pt",weights_only=True,map_location="cpu")
    cuts = {g:np.array(v) for g,v in json.loads((OUT/"cuts.json").read_text()).items()}
    rows = []
    rng = np.random.default_rng(1313)
    run = 0
    for split,ds,pairs,part in list(groups())[1:]:
        with ZipFile(ds.DEFAULT_ARCHIVE) as archive:
            for e,pair in pairs.items():
                frames = ds.read_sequences(archive,e)[1][part]
                z = dict(np.load(OUT/f"{split}_{e}.npz"))
                np.testing.assert_array_equal([f.number for f in frames],z["ids"])
                a = d.read(split,pair[0])
                bank = sp.encode(split,pair[0],"10","gem",head)
                states = {s:list(replay(z,cuts,s)) for s in settings()}

                def execute(i,s):
                    policy,g,b = s
                    _,price,left = states[s][i]
                    start = perf_counter_ns()
                    x = enc.transform(read_image(archive,frames[i])).unsqueeze(0)
                    for k,v in stages(enc.model,x,() if s==BASE else ("10",)):
                        if k=="full":
                            y = a["ids"][(a["full"]@v[0]).argmax()].item()
                            break
                        desc = d.project(sp.pool(v[:,1:],"gem"),head)
                        pred,f = d.lookup(desc,bank,a["ids"])
                        priority = score(g,f,gates[g]).item()
                        call,price = step(priority,cuts[g],b,price,left,len(frames)-i)
                        if left is not None:
                            left -= int(call)
                        if not call:
                            y = pred.item()
                            break
                    elapsed = (perf_counter_ns()-start)/1e6
                    return elapsed,k,y

                for s in (BASE,*(("online",g,50) for g in GATES)):
                    execute(0,s)
                sample = [rng.choice(x) for x in np.array_split(np.arange(len(frames)),20)]
                for i in rng.permutation(sample):
                    paths = defaultdict(list)
                    for s,seq in states.items():
                        paths[s[:2]+(seq[i][0],)].append(s)
                    jobs = list(paths.values())
                    for j in rng.permutation(len(jobs)):
                        choices = jobs[j]
                        rep = choices[rng.integers(len(choices))]
                        ms,k,y = execute(i,rep)
                        run += 1
                        for policy,g,b in choices:
                            call = states[policy,g,b][i][0]
                            rows.append(dict(scene=e,policy=policy,gate=g,budget=b,frame=frames[i].number,
                                             run_id=run,measured_budget=rep[2],ms=ms,exit=k,prediction=y,
                                             same_exit=int(call==(k=="full")),
                                             same_pred=int(y==z["full" if call else "first"][i])))
                write_table(OUT/"timing.csv",rows)
                print(e,len(rows),run,flush=True)


if __name__=="__main__":
    main()
