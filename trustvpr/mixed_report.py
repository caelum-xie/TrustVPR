"""EXP-08 paired whole-stream bootstrap, preserving arrivals, repetitions and history."""
import numpy as np
from threadpoolctl import threadpool_limits
from .mixed import OUT, B, L, MODELS, POLICIES, STATES, REPS, est, og, r

STAGES = ("all",*STATES)
METRICS = (*r.METRICS,"call_pct","lock_delay","lock_by5_pct","lock_failed_pct")
RESPONSE = ("switch_delay","switch_by5_pct","switch_failed_pct","f0_pct","ab_pct","abc_pct")
PAIRS = [("history","ABC"),("three","ABC"),("three","history")]


def delay(ok):
    """Zero if a stable three-frame run begins immediately. L denotes no run."""
    run = ok[...,:-2] & ok[...,1:-1] & ok[...,2:]
    return np.where(run.any(-1),run.argmax(-1),ok.shape[-1])


def rates(d):
    return d,100*(d<=5),100*(d==L)


def metrics(pack,t,m,p):
    idx = pack["idx"]
    mask = np.unpackbits(pack[f"{t}_{m}_{p}"],axis=-1,count=idx.shape[1]).astype(bool)
    np.testing.assert_array_equal(mask.sum(-1),np.tile(idx.shape[1]*np.array(B)//100,(REPS,1)))
    x = r.loss(pack["first"]-pack["ids"])[idx]
    y = r.loss(pack["full"]-pack["ids"])[idx]
    loss = np.where(mask,y[:,None,:],x[:,None,:]).reshape(REPS,len(B),len(STATES),L)
    calls = mask.reshape(loss.shape)
    d = delay(loss==0)
    v = np.stack((100*(loss==0).mean(-1),loss.mean(-1),100*(loss==10).mean(-1),
                  100*calls.mean(-1),*rates(d)),axis=-1)
    v = np.concatenate([v.mean(2,keepdims=True),v],axis=2)
    v = np.concatenate([v,v.mean(1,keepdims=True)],axis=1)
    return v,loss


def switches(gate,state,mode="context"):
    # Evaluation target only. For an isolated jump the expected behavior is to retain ABC.
    ok = gate==2 if state!="shuffle" else (gate==0 if mode=="F0" else gate!=2)
    return np.stack((*rates(delay(ok)),*[100*(gate==k).mean(-1) for k in range(3)]),axis=-1)


def bootstrap(x,w):
    data = w @ x.reshape(REPS,-1)
    q = np.percentile(data,[2.5,97.5],axis=0).reshape((2,)+x.shape[1:])
    return np.stack((x.mean(0),*q),axis=-1)


def cols(names,v):
    return {k+t:value for k,line in zip(names,v,strict=True)
            for t,value in zip(("","_lo95","_hi95"),line,strict=True)}


def main():
    rng = np.random.default_rng(808)
    w = rng.multinomial(REPS,np.full(REPS,1/REPS),og.REPS)/REPS
    results,contrasts,gates,gate_delta,curves = [],[],[],[],[]
    for a in og.ARCH:
        packs = {e:dict(np.load(OUT/(e+"_"+a+".npz"))) for e in og.SIZES}
        for scope,scenes in og.GROUPS.items():
            for i,state in enumerate(STATES):
                for mode in (("context","F0") if state=="shuffle" else ("context",)):
                    meta = dict(experiment=scope,architecture=a,state=state,criterion=mode)
                    v = {}
                    for policy in POLICIES:
                        v[policy] = np.mean([switches(packs[e][policy][:,i*L:(i+1)*L],state,mode)
                                             for e in scenes],axis=0)
                        gates.append(dict(meta,policy=policy,**cols(RESPONSE,bootstrap(v[policy],w))))
                    if mode=="context":
                        gate_delta.append(dict(meta,**cols(RESPONSE,bootstrap(v["three"]-v["history"],w))))
        for t in est.TARGETS:
            for m in MODELS:
                data = {(e,p):metrics(pack,t,m,p) for e,pack in packs.items() for p in POLICIES}
                for scope,scenes in og.GROUPS.items():
                    meta = dict(experiment=scope,architecture=a,target=t,model=m)
                    v = {p:np.mean([data[e,p][0] for e in scenes],axis=0) for p in POLICIES}
                    for p in POLICIES:
                        point = bootstrap(v[p],w)
                        for j,b in enumerate((*B,"mean")):
                            for i,state in enumerate(STAGES):
                                results.append(dict(meta,policy=p,budget_pct=b,state=state,**cols(METRICS,point[j,i])))
                        if scope in og.SCOPES and a=="shared" and t=="gain" and m=="boosting":
                            raw = np.stack([data[e,p][1] for e in scenes])
                            hit = (raw==0).mean(axis=(0,2))*100
                            trace = np.stack([hit,raw.mean(axis=(0,2)),(raw==10).mean(axis=(0,2))*100],axis=-1)
                            trace = bootstrap(trace,w)
                            for i,state in enumerate(STATES):
                                for j in range(L):
                                    curves.append(dict(meta,policy=p,state=state,offset=j,
                                                       **cols(r.METRICS,trace[i,j])))
                    for p,base in PAIRS:
                        diff = bootstrap(v[p]-v[base],w)
                        for j,b in enumerate((*B,"mean")):
                            for i,state in enumerate(STAGES):
                                contrasts.append(dict(meta,policy=p,baseline=base,budget_pct=b,
                                                      state=state,**cols(METRICS,diff[j,i])))
        print(a,flush=True)
    for name,rows in [("summary",results),("paired",contrasts)]:
        for suffix,mean in [("",False),("_mean",True)]:
            est.write_table(OUT/(name+suffix+".csv"),[x for x in rows if (x["budget_pct"]=="mean")==mean])
    for name,rows in [("response",gates),("response_paired",gate_delta),("trace",curves)]:
        est.write_table(OUT/(name+".csv"),rows)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
