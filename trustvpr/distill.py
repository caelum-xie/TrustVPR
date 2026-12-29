"""EXP-11. Relational distillation and learned, causal CLS exit gates."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .exit_features import extract, groups, path, nl
from .benchmark import write_table

OUT = Path("results/distill")
B = tuple(range(10,100,10))
LAYERS = ("8","10")
MODES = ("cls","kd")
TRAIN = ("train",nl,nl.NL_EXPERIMENTS,nl.ROUTE_SPLITS["train"])
HEAD = slice(0,655)
GATE = slice(680,1020)


def read(split,label,part=slice(None)):
    with np.load(path(split,label)) as z:
        return {k:torch.from_numpy(z[k][part]) for k in ("ids",*LAYERS,"full")}


def fit_head(x,teacher):
    # Teacher and student Gram matrices have the same size regardless of width.
    center = x.mean(0)
    x = F.normalize(x-center)
    t = F.normalize(teacher-teacher.mean(0))
    sim = t@t.T
    n = len(x)//2
    target = (sim[:n,n:]/.055).softmax(1)
    reverse = (sim[n:,:n]/.055).softmax(1)
    layer = torch.nn.Linear(x.shape[1],256,bias=False)
    opt = torch.optim.AdamW(layer.parameters(),lr=.002)
    log = []
    for epoch in range(60):
        z = F.normalize(layer(x))
        gram = z@z.T
        cross = gram[:n,n:]/.055
        rank = (F.kl_div(cross.log_softmax(1),target,reduction="batchmean")+
                F.kl_div(cross.T.log_softmax(1),reverse,reduction="batchmean"))/2
        mse = F.mse_loss(gram,sim)
        objective = rank + 20*mse
        opt.zero_grad()
        objective.backward()
        opt.step()
        log.append(dict(epoch=epoch+1,kl=rank.item(),mse=mse.item(),loss=objective.item()))
    return dict(center=center,weight=layer.weight.detach()),log


def project(x,head):
    return F.normalize(F.linear(x-head["center"],head["weight"]))


def lookup(x,bank,ids):
    values,idx = (x@bank.T).topk(10)
    top = ids[idx]
    gap = values[:,:1]-values[:,1:]
    features = torch.stack((values[:,0],gap[:,0],gap[:,3],gap[:,8],
                            values.std(1),((top-top[:,:1]).abs()<=2).float().mean(1),
                            (top[:,0]-top[:,1]).abs().float().log1p()),1)
    return top[:,0],features


def fit_gate(x,y):
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-6)
    model = LogisticRegression(C=1,max_iter=1000).fit(((x-mean)/scale).numpy(),y.numpy())
    return dict(mean=mean,scale=scale,w=torch.tensor(model.coef_[0],dtype=torch.float32),
                bias=float(model.intercept_[0]))


def confidence(x,g):
    return (x-g["mean"])/g["scale"]@g["w"]+g["bias"]


def descriptor(x,mode,k,heads):
    return project(x,heads[k]) if mode=="kd" and k in LAYERS else x


def retrieve(a,q,mode,heads,gates):
    preds,scores = [],[]
    for k in LAYERS:
        v,u = [descriptor(z[k],mode,k,heads) for z in (q,a)]
        p,x = lookup(v,u,a["ids"])
        preds.append(p)
        scores.append(confidence(x,gates[mode][k]))
    preds.append(a["ids"][(q["full"]@a["full"].T).argmax(1)])
    return torch.stack(preds,1).numpy(),torch.stack(scores,1).numpy()


def thresholds(scores):
    order = np.sort(scores,axis=0)
    rank = np.stack([np.searchsorted(v,x,side="right") for v,x in zip(order.T,scores.T)],1)
    return {str(b):order[int(np.percentile(rank.max(1),b,method="higher"))-1].tolist() for b in B}


def choose(scores,cut):
    return np.where(scores[:,0]>cut[0],0,np.where(scores[:,1]>cut[1],1,2))


def train():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(1111)
    pair = nl.NL_EXPERIMENTS["NL1"]
    data = [read("train",k,HEAD) for k in pair]
    held = [read("train",k,GATE) for k in pair]
    heads,gates,history = {},{m:{} for m in MODES},[]
    teacher = torch.cat([a["full"] for a in data])
    for k in LAYERS:
        heads[k],log = fit_head(torch.cat([a[k] for a in data]),teacher)
        history.extend(dict(layer=k,**row) for row in log)
        for mode in MODES:
            x,y = [],[]
            for a,q in (held,held[::-1]):
                p,f = lookup(*[descriptor(z[k],mode,k,heads) for z in (q,a)],a["ids"])
                x.append(f)
                y.append(abs(p-q["ids"])<=2)
            gates[mode][k] = fit_gate(torch.cat(x),torch.cat(y))
            print(mode,k,"gate positives",torch.cat(y).sum().item(),flush=True)
    write_table(OUT/"training.csv",history)
    torch.save((heads,gates),OUT/"frozen.pt")
    return heads,gates


def evaluate(heads,gates):
    cuts,rows = {},[]
    for split,ds,pairs,part in groups():
        for mode in MODES:
            records = {}
            for e,pair in pairs.items():
                a,q = [read(split,k) for k in pair]
                records[e] = (q["ids"].numpy(),*retrieve(a,q,mode,heads,gates))
            if split=="validation":
                cuts[mode] = thresholds(np.vstack([z[2] for z in records.values()]))
            for e,(ids,pred,scores) in records.items():
                routes = [(mode,b,choose(scores,cuts[mode][str(b)])) for b in B]
                routes.extend((mode+k,0,np.full(len(ids),i)) for i,k in enumerate(LAYERS))
                if mode=="cls":
                    routes.append(("full",100,np.full(len(ids),2)))
                for name,b,route in routes:
                    for i,j in enumerate(route):
                        rows.append(dict(split=split,scene=e,method=name,budget=b,frame=ids[i],
                                         exit=("8","10","full")[j],prediction=pred[i,j],
                                         error=abs(pred[i,j]-ids[i])))
    write_table(OUT/"queries.csv",rows)
    (OUT/"cuts.json").write_text(json.dumps(cuts,indent=2))


if __name__=="__main__":
    extract([TRAIN,*groups()])
    with threadpool_limits(limits=4):
        evaluate(*train())
