"""Interleaved true early termination on CPU, including decode and gate."""
import csv
from time import perf_counter_ns
from zipfile import ZipFile
from .distill import (OUT, B, MODES, LAYERS, groups, read, descriptor, lookup,
                      confidence, write_table, np, torch, json)
from .exit_features import stages, load, read_image

SAMPLES = 20


@torch.inference_mode()
def main():
    enc = load()
    heads,gates = torch.load(OUT/"frozen.pt",map_location="cpu",weights_only=True)
    cuts = json.loads((OUT/"cuts.json").read_text())
    with (OUT/"queries.csv").open() as f:
        expected = {(v["scene"],v["method"],int(v["budget"]),int(v["frame"])):(v["exit"],int(v["prediction"]))
                    for v in csv.DictReader(f) if v["split"]!="validation"}
    methods = [(m,b) for m in MODES for b in B]+[(m+k,0) for m in MODES for k in LAYERS]+[("full",100)]
    rows = []
    rng = np.random.default_rng(1112)
    for split,ds,pairs,part in list(groups())[1:]:
        with ZipFile(ds.DEFAULT_ARCHIVE) as archive:
            for e,pair in pairs.items():
                frames = ds.read_sequences(archive,e)[1][part]
                a = read(split,pair[0])
                bank = {(m,k):descriptor(a[k],m,k,heads) for m in MODES for k in LAYERS}
                def run(i,m,b):
                    start = perf_counter_ns()
                    x = enc.transform(read_image(archive,frames[i])).unsqueeze(0)
                    probes = (int(m[3:] if m.startswith("cls") else m[2:]),) if b==0 else (() if m=="full" else (8,10))
                    for k,v in stages(enc.model,x,probes):
                        if b==0:
                            mode = m.removesuffix(k)
                            z = descriptor(v,mode,k,heads)
                            y = a["ids"][(bank[mode,k]@z[0]).argmax()].item()
                            break
                        if k=="full":
                            y = a["ids"][(a["full"]@v[0]).argmax()].item()
                            break
                        p,f = lookup(descriptor(v,m,k,heads),bank[m,k],a["ids"])
                        if confidence(f,gates[m][k]).item()>cuts[m][str(b)][LAYERS.index(k)]:
                            y = p.item()
                            break
                    return (perf_counter_ns()-start)/1e6,k,y
                for m,b in (("full",100),("cls",50),("kd",50)):
                    run(0,m,b)
                # One random frame per equally sized interval. Paired across all methods.
                sample = [rng.choice(z) for z in np.array_split(np.arange(len(frames)),SAMPLES)]
                for i in rng.permutation(sample):
                    frame = frames[i].number
                    for j in rng.permutation(len(methods)):
                        m,b = methods[j]
                        ms,k,y = run(i,m,b)
                        old = expected[e,m,b,frame]
                        rows.append(dict(scene=e,method=m,budget=b,frame=frame,ms=ms,exit=k,
                                         prediction=y,same_exit=int(old[0]==k),same_pred=int(old[1]==y)))
                write_table(OUT/"timing.csv",rows)
                print(e,len(rows),flush=True)


if __name__=="__main__":
    main()
