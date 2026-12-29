"""EXP-12. Frozen spatial tokens, learned descriptors and causal budget feedback."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from . import distill as d
from .spatial_features import path,groups,normalize
from .benchmark import write_table

OUT = Path("results/spatial")
MODES = ("cls","gem","attention")
PROBES = {"single":("10",),"double":("8","10")}
B = d.B
RANK = np.array(B)/100


def patches(split,label,k,part=slice(None)):
    return torch.from_numpy(np.load(path(split,label,k),mmap_mode="c")[part])


def pool(x,mode,att=None):
    if mode=="gem":
        return x.clamp_min(1e-6).pow(3).mean(1).pow(1/3)
    if mode=="attention":
        weights = (x@att).softmax(1)
        return torch.bmm(weights.unsqueeze(1),x).squeeze(1)
    raise ValueError(mode)


def encode(split,label,k,mode,head,part=slice(None)):
    if mode=="cls":
        x = d.read(split,label,part)[k]
    else:
        x = torch.cat([pool(z,mode,head.get("att")) for z in patches(split,label,k,part).split(64)])
    return d.project(x,head)


def attention_head(x,teacher):
    # Start with uniform attention. Keep the initial training-set center fixed.
    att = torch.nn.Parameter(torch.zeros(x.size(-1)))
    center = x.mean((0,1))
    layer = torch.nn.Linear(x.shape[2],256,bias=False)
    optimizer = torch.optim.AdamW([att,*layer.parameters()],lr=.002)
    t = normalize(teacher-teacher.mean(0))
    n = len(t)//2
    sim = t@t.T
    a,b = [(s/.055).softmax(1) for s in (sim[:n,n:],sim[n:,:n])]
    log = []
    for i in range(60):
        z = normalize(layer(normalize(pool(x,"attention",att)-center)))
        gram = z@z.T
        cross = gram[:n,n:]/.055
        kl = sum(F.kl_div(v.log_softmax(1),target,reduction="batchmean")
                 for v,target in ((cross,a),(cross.T,b)))/2
        mse = F.mse_loss(gram,sim)
        objective = kl+20*mse
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        log.append(dict(epoch=i+1,kl=kl.item(),mse=mse.item(),loss=objective.item()))
    return dict(center=center,weight=layer.weight.detach(),att=att.detach()),log


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    old,g = torch.load(d.OUT/"frozen.pt",weights_only=True,map_location="cpu")
    heads,gates = {"cls":old},{"cls":g["kd"]}
    labels = d.nl.NL_EXPERIMENTS["NL1"]
    teacher = torch.cat([d.read("train",s,d.HEAD)["full"] for s in labels])
    ids = [d.read("train",s,d.GATE)["ids"] for s in labels]
    logs = []
    for m in MODES[1:]:
        torch.manual_seed(1111)
        heads[m],gates[m] = {},{}
        for k in d.LAYERS:
            if m=="gem":
                x = torch.cat([pool(z,m) for s in labels for z in patches("train",s,k,d.HEAD).split(64)])
                head,log = d.fit_head(x,teacher)
            else:
                x = torch.cat([patches("train",s,k,d.HEAD) for s in labels])
                head,log = attention_head(x,teacher)
            del x
            heads[m][k] = head
            z = [encode("train",s,k,m,head,d.GATE) for s in labels]
            feat,y = [],[]
            for i in (0,1):
                p,f = d.lookup(z[i],z[1-i],ids[1-i])
                feat.append(f)
                y.append(abs(p-ids[i])<=2)
            positives = int(torch.cat(y).sum())
            gates[m][k] = d.fit_gate(torch.cat(feat),torch.cat(y))
            logs.extend(dict(pool=m,layer=k,positives=positives,**v) for v in log)
            print(m,k,positives,log[-1],flush=True)
    write_table(OUT/"training.csv",logs)
    torch.save((heads,gates),OUT/"model.pt")


def retrieve(split,pairs,heads,gates):
    bank = {}
    for s in dict.fromkeys(v for pair in pairs.values() for v in pair):
        base = d.read(split,s)
        bank[s] = {"ids":base["ids"],"full":base["full"]}
        for m in MODES:
            for k in d.LAYERS:
                bank[s][m,k] = encode(split,s,k,m,heads[m][k])
    for e,(a,q) in pairs.items():
        ref,query = bank[a],bank[q]
        full = ref["ids"][(query["full"]@ref["full"].T).argmax(1)]
        pack = dict(ids=query["ids"],full=full)
        for m in MODES:
            for k in d.LAYERS:
                p,f = d.lookup(query[m,k],ref[m,k],ref["ids"])
                pack[m+k] = p
                pack[m+k+"_score"] = d.confidence(f,gates[m][k])
        np.savez(OUT/f"{split}_{e}.npz",**{k:v.numpy() for k,v in pack.items()})


def calibrate():
    val = [dict(np.load(OUT/f"validation_{e}.npz")) for e in d.nl.NL_EXPERIMENTS]
    cuts = {}
    for m in MODES:
        for layout,probes in PROBES.items():
            x = np.column_stack([np.concatenate([v[m+k+"_score"] for v in val]) for k in probes])
            cut = d.thresholds(x)
            cuts[m+layout] = {k:[cut[str(b)][i] for b in B] for i,k in enumerate(probes)}
    (OUT/"cuts.json").write_text(json.dumps(cuts,indent=2))


def stop(score,deciles,b,price):
    if price is None:
        return score>deciles[b//10-1]
    # Low exit confidence means high priority for full SALAD.
    priority = np.interp(-score,-deciles[::-1],RANK,left=0,right=1)
    return priority<price


def update(price,full,b):
    return None if price is None else price+.05*(int(full)-b/100)


def settings():
    yield "salad","none","base",100
    for m in MODES:
        for layout in PROBES:
            for policy in ("fixed","online"):
                for b in B:
                    yield m,layout,policy,b


def route(z,cuts,setting):
    m,layout,policy,b = setting
    price = 1-b/100 if policy=="online" else None
    thresholds = {k:np.array(v) for k,v in cuts.get(m+layout,{}).items()}
    for i,frame in enumerate(z["ids"]):
        key,exit_at = "full","full"
        for k in PROBES.get(layout,()):
            if stop(z[m+k+"_score"][i],thresholds[k],b,price):
                key,exit_at = m+k,k
                break
        yield int(frame),exit_at,int(z[key][i]),price
        price = update(price,exit_at=="full",b)


def evaluate():
    cuts = json.loads((OUT/"cuts.json").read_text())
    rows = []
    for split,ds,pairs,part in groups():
        for e in pairs:
            z = dict(np.load(OUT/f"{split}_{e}.npz"))
            for setting in settings():
                m,layout,policy,b = setting
                for frame,k,y,price in route(z,cuts,setting):
                    rows.append(dict(split=split,scene=e,pool=m,layout=layout,policy=policy,budget=b,
                                     frame=frame,exit=k,prediction=y,error=abs(y-frame),price=price))
    write_table(OUT/"queries.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        train()
        heads,gates = torch.load(OUT/"model.pt",weights_only=True,map_location="cpu")
        for split,ds,pairs,part in groups():
            retrieve(split,pairs,heads,gates)
            if split=="validation":
                calibrate()
        evaluate()
