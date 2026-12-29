"""EXP-34 paired proposal, execution and calibration metrics."""
from .exp33_drift import OUT as PRIOR,LAST,rolling
from .exp34_model import OUT,POL,policies
from .exp31_report import (N,CAL,rows,choose,reliability,CACHE,PREV,INPUT,e,W,prev,
    pd,np,REPS,json,threadpool_limits,ratio)

MET=CAL+" r1 risk precision swaps wins quota_pct oracle_r1 gap vs_base fallback_pct original_weight_pct harms harm_pct lost_hits".split()


def evaluate(data,old,ix,g,r,w,cfg,meta,logs,features,ref,learner):
    n=len(g)
    rr,win,a,d=data[:,:4].astype(int).T
    i,j=ix[rr,a],ix[rr,d]
    score,raw=data[:,4],data[:,5:]
    delta,saved=g[i]-g[j],r[i]-r[j]
    y=np.sign(delta)
    limit=(np.minimum((win+1)*w,n)*(n//100)+n-1)//n
    dx=features[rr,np.minimum((win+1)*w,n)-1]
    dp=rolling(raw,rr,ref)
    assert np.isfinite(dx+dp).all()
    count=lambda x:np.bincount(rr,x,minlength=N)
    stats=[]
    end=np.minimum((win+1)*w,n)
    outputs=policies(raw,score,cfg,dx,dp,learner,end,n,meta["budget"],w)
    for key,(prob,u,alpha,loss,pred,lcb) in zip(POL,outputs,strict=True):
        np.testing.assert_allclose(prob.sum(1),1,atol=1e-10)
        t=choose(u,rr,limit,n//100)
        used,hit,risk,wins=[count(t*v) for v in (1,delta,saved,y>0)]
        if key=="original":
            np.testing.assert_array_equal([used,hit,risk,wins],old[:4])
        assert used.max()<=n//100
        fallback=(alpha==0) if key!="original" else np.zeros(len(rr),bool)
        dec=np.stack([(old[11]+hit)*100/n,(old[12]-risk)/n,used,wins,old[13],
                       (old[11]+old[9])*100/n,hit*100/n,count(fallback),count(1-alpha),
                       count(t&(delta<0)),count(t*np.maximum(-delta,0))])
        stats.append(np.vstack([reliability(rr,prob,y),dec]))
        first=rr==0
        if first.any():
            logs.append(pd.DataFrame(dict(**meta,policy=key,add=a[first],drop=d[first],gain=delta[first],
                saved=saved[first],raw_score=score[first],score=u[first],neg=prob[first,0],zero=prob[first,1],
                pos=prob[first,2],fallback=fallback[first],take=t[first],alpha=np.asarray(alpha[first],float),
                pred_brier_reduction=loss[first],pred_gain=pred[first],lower=lcb[first],end=end[first])))
    return np.stack(stats)


def metrics(z,n):
    ece=np.abs(z[:,:30]).reshape(len(POL),3,10,N).sum(2)
    top=np.concatenate([ece,ece.mean(1,keepdims=True),z[:,30:32]],axis=1)
    top=np.divide(top,z[:,32:33],out=np.full_like(top,np.nan),where=z[:,32:33]>0)
    acc,risk,used,wins,quota,oracle,delta,fb,wt,harms,lost=z[:,33:].transpose(1,0,2)
    v=np.stack([acc/n,risk/n,ratio(wins,used),used,wins,ratio(used,quota),oracle/n,
                (oracle-acc)/n,delta/n,ratio(fb,z[:,32]),ratio(wt,z[:,32]),harms,ratio(harms,used),lost],axis=1)
    return np.concatenate([top,v],axis=1)


def main():
    fitted=json.loads((OUT/"models.json").read_text())
    refs=json.loads((PRIOR/"references.json").read_text())
    cfg=json.loads((LAST/"frozen.json").read_text())
    logs,records,contrasts=[],[],[]
    sums,counts={},{}
    for scene in prev.SCENES:
        c=np.load(INPUT/f"control_{scene}.npz")
        ix=c["ix"].astype(int)
        ref=refs[e.FAMILY.get(scene,"NL")]
        features=rolling(c["x"][ix.ravel()],np.repeat(np.arange(N),ix.shape[1]),ref["feature"]).reshape(ix.shape)
        a,f=c["a"],c["f"]
        g=(f==0).astype(int)-(a==0)
        cache=np.load(CACHE/f"{scene}.npz")
        old=np.load(PREV/f"{scene}.npz")["data"]
        for wi,w in enumerate(W):
            for bi,b in enumerate(e.B):
                for h,rank in enumerate(["tree","rank"]):
                    key=dict(scope=scene,window=w,budget=b,ranker=rank)
                    model=cfg[e.FAMILY.get(scene,"NL")+"_"+rank]
                    v=evaluate(cache[f"{wi}_{bi}_{h}"],old[wi,bi,h*4],ix,g,a-f,w,model,key,logs,features,ref[rank][str(w)],
                               fitted[e.FAMILY.get(scene,"NL")+"_"+rank])
                    records.extend(rows([dict(**key,policy=k) for k in POL],MET,metrics(v,1)))
                    for scope in (scene,"all","independent" if scene in ("KITTI","Tokyo") else "legacy"):
                        for l,p in [(0,0),(w,0),(0,b),(w,b)] if scope=="all" else [(0,0)]:
                            tag=(scope,l,p,rank)
                            if tag not in sums:sums[tag]=np.zeros_like(v)
                            sums[tag]+=v
                            counts[tag]=counts.get(tag,0)+1
        print(scene,flush=True)
    for tag,v in sums.items():
        meta=dict(zip(("scope","window","budget","ranker"),tag))
        z=metrics(v,counts[tag])
        labels=[dict(**meta,policy=k) for k in POL]
        records.extend(rows(labels,MET,z))
        for ref in ("original","dynamic","fusion"):
            contrasts.extend(rows([dict(**l,reference=ref) for l in labels],MET,z-z[POL.index(ref)]))
    s,d,log=pd.DataFrame(records),pd.DataFrame(contrasts),pd.concat(logs,ignore_index=True)
    cells=s[(s.scope.isin(prev.SCENES))&(s.window>0)]
    x=s[(s.scope=="all")&(s.window==0)&(s.budget==0)]
    assert len(cells)==3240 and cells.vs_base.min()>=-2.00001
    for k in POL:assert cells[cells.policy==k].swaps.sum()==log[log.policy==k]["take"].sum()
    old=pd.read_csv(PRIOR/"main.csv")
    for metric in ["r1","risk","precision","gap","macro_ece","fallback_pct"]:
        for suffix in ["","_lo","_hi"]:
            col=metric+suffix
            np.testing.assert_allclose(x[x.policy.isin(["original","dynamic","fusion"])][col],old[old.policy.isin(["original","dynamic","fusion"])][col])
    for frame,name in zip([cells,x,s,d,log],["summary","main","metrics","contrasts","proposals"]):
        frame.to_csv(OUT/(name+".csv"),index=False)
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(cells),proposals=len(log)//len(POL),replays=REPS,
        original_stream_checks=2*270*N,worst=cells.vs_base.min(),negative_gap=int((cells.gap<-1e-9).sum())),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
