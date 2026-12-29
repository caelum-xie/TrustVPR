"""Paired evaluation on a fixed proposal set. All data arrays end in bootstrap index."""
from .exp31 import CACHE,OUT,PREV,INPUT,e,W,prev,pd,np,REPS,json,calibrate,threadpool_limits
from .exp29_report import plt,ratio

N=REPS+1
POL=["original","raw_net","cal_net","joint"]
KEYS="r1 risk precision swaps wins quota_pct oracle_r1 gap vs_base near_taken reopened".split()
CAL="ece_neg ece_zero ece_pos macro_ece brier nll".split()
BANDS=["below","near_left","near_right","above"]
BKEY="count neg_pct zero_pct pos_pct gain risk_increase raw_gain cal_gain joint_score original cal_net joint".split()


def rows(meta,keys,z):
    z=z.reshape(-1,len(keys),N)
    valid=np.isfinite(z[:,:,1:]).sum(-1)
    limits=np.full((2,*valid.shape),np.nan)
    ok=valid==REPS
    if ok.any():
        limits[:,ok]=np.percentile(z[:,:,1:][ok],[2.5,97.5],axis=-1)
    for i,j in zip(*np.where((valid>0)&~ok&np.isfinite(z[:,:,0]))):
        limits[:,i,j]=np.nanpercentile(z[i,j,1:],[2.5,97.5])
    for i,label in enumerate(meta):
        rec=label.copy()
        for k,key in enumerate(keys):
            rec[key],rec[key+"_lo"],rec[key+"_hi"]=z[i,k,0],*limits[:,i,k]
            if key in ("precision","gain"):rec[key+"_valid"]=valid[i,k]
        yield rec


def choose(score,rr,limit,cap):
    idx=np.arange(len(rr))
    last=np.full(N,-1)
    take=np.zeros(len(rr),bool)
    for j in range(cap):
        eligible=(score>0)&(limit>j)&(idx>last[rr])
        pos=np.full(N,len(rr))
        np.minimum.at(pos,rr[eligible],idx[eligible])
        last=pos
        take[pos[pos<len(rr)]]=True
    return take


def reliability(rr,prob,y):
    obs=np.eye(3)[y+1]
    diff=prob-obs
    z=np.zeros((33,N))
    for k in range(3):
        bins=np.minimum((10*prob[:,k]).astype(int),9)
        z[10*k:10*k+10]=np.bincount(bins*N+rr,diff[:,k],minlength=10*N).reshape(10,N)
    z[30]=np.bincount(rr,(diff**2).sum(1),minlength=N)
    z[31]=np.bincount(rr,-np.log(prob[np.arange(len(y)),y+1].clip(1e-15)),minlength=N)
    z[32]=np.bincount(rr,minlength=N)
    return z


def evaluate(data,h,old,ix,g,r,w,cfg,weight,meta,logs):
    n=len(g)
    rr,win,a,d=data[:,:4].astype(int).T
    i,j=ix[rr,a],ix[rr,d]
    score,raw=data[:,4],data[:,5:]
    prob=calibrate(raw,cfg["params"])
    delta,saved=g[i]-g[j],r[i]-r[j]
    y=np.sign(delta)
    cal=np.stack([reliability(rr,x,y) for x in (raw,prob)])
    raw_net,net=raw@cfg["gain"],prob@cfg["gain"]
    joint=net-weight*(prob@cfg["cost"])
    limit=(np.minimum((win+1)*w,n)*(n//100)+n-1)//n
    near=abs(score)<=.05
    stats=[]
    count=lambda x: np.bincount(rr,x,minlength=N)
    log=dict(**meta,add=a,drop=d,score=score,gain=delta,saved=saved,raw_net=raw_net,net=net,joint_score=joint)
    for k,name in enumerate(["neg","zero","pos"]):
        log["raw_"+name]=raw[:,k]
        log["cal_"+name]=prob[:,k]
    for k,u in enumerate([score,raw_net,net,joint]):
        t=choose(u,rr,limit,n//100)
        log[POL[k]]=t
        used,hit,risk,wins=[count(t*v) for v in (1,delta,saved,y>0)]
        if not k:
            np.testing.assert_array_equal([used,hit,risk,wins],old[:4])
        assert used.max()<=n//100
        stats.append(np.stack([(old[11]+hit)*100/n,(old[12]-risk)/n,used,wins,old[13],
                               (old[11]+old[9])*100/n,hit*100/n,count(t&near),count(t&near&(score<=0))]))
    logs.append(pd.DataFrame({k:(v[rr==0] if isinstance(v,np.ndarray) else v) for k,v in log.items()}))
    band=np.select([score<-.05,score<=0,score<=.05],[0,1,2],default=3)
    parts=[np.ones(len(rr)),y<0,y==0,y>0,delta,-saved,raw_net,net,joint,log["original"],log["cal_net"],log["joint"]]
    bins=np.stack([np.bincount(band*N+rr,v,minlength=4*N).reshape(4,N) for v in parts],axis=1)
    return np.stack(stats),cal,bins


def summarize(key,z,count,output):
    runs,cal,bands=z
    acc,rel,near,contrast,caldiff,logs=output
    r1,risk,used,wins,quota,oracle,delta,close,reopen=runs
    vals=np.stack([r1/count,risk/count,ratio(wins,used),used,wins,ratio(used,quota),oracle/count,
                   (oracle-r1)/count,delta/count,close,reopen],axis=1)
    meta=[dict(**key,policy=k) for k in POL]
    acc.extend(rows(meta,KEYS,vals))
    for ref in (0,2):
        contrast.extend(rows([dict(**a,reference=POL[ref]) for a in meta],KEYS,vals-vals[ref]))
    ece=abs(cal[:,:30]).reshape(2,3,10,N).sum(2)
    stats=np.concatenate([ece,ece.mean(1,keepdims=True),cal[:,30:32]],axis=1)
    stats=np.divide(stats,cal[:,32:33],out=np.full_like(stats,np.nan),where=cal[:,32:33]>0)
    rel.extend(rows([dict(**key,probability=k) for k in ("raw","calibrated")],CAL,stats))
    caldiff.extend(rows([key],CAL,stats[1]-stats[0]))
    v=bands.copy()
    v[:,1:4]=ratio(v[:,1:4],v[:,0:1])
    v[:,4:9]=ratio(v[:,4:9],v[:,0:1])/100
    near.extend(rows([dict(**key,band=b) for b in BANDS],BKEY,v))


def main():
    cfg=json.loads((OUT/"frozen.json").read_text())
    out=[[] for _ in range(6)]
    sums,counts={},{}
    for scene in prev.SCENES:
        c=np.load(INPUT/f"control_{scene}.npz")
        ix=c["ix"].astype(int)
        a,f=c["a"],c["f"]
        g=(f==0).astype(int)-(a==0)
        cache=np.load(CACHE/f"{scene}.npz")
        old=np.load(PREV/f"{scene}.npz")["data"]
        model=cfg["models"][e.FAMILY.get(scene,"NL")]
        for wi,w in enumerate(W):
            for bi,b in enumerate(e.B):
                for h,rank in enumerate(["tree","rank"]):
                    key=dict(scope=scene,window=w,budget=b,ranker=rank)
                    st,ca,bd=evaluate(cache[f"{wi}_{bi}_{h}"],h,old[wi,bi,h*4],ix,g,a-f,w,
                                      model,cfg["risk_weight"],key,out[-1])
                    arrays=[st.transpose(1,0,2),ca,bd]
                    summarize(key,arrays,1,out)
                    for scope in (scene,"all","independent" if scene in ("KITTI","Tokyo") else "legacy"):
                        for l,p in [(0,0),(w,0),(0,b),(w,b)] if scope=="all" else [(0,0)]:
                            tag=(scope,l,p,rank)
                            if tag not in sums:sums[tag]=[np.zeros_like(x) for x in arrays]
                            for v,src in zip(sums[tag],arrays):v+=src
                            counts[tag]=counts.get(tag,0)+1
        print(scene,flush=True)
    for tag,v in sums.items():
        summarize(dict(zip(("scope","window","budget","ranker"),tag)),v,counts[tag],out)
    s,cal,bd,d,cd=[pd.DataFrame(x) for x in out[:-1]]
    logs=pd.concat(out[-1],ignore_index=True)
    cells=s[(s.scope.isin(prev.SCENES))&(s.window>0)]
    x=s[(s.scope=="all")&(s.window==0)&(s.budget==0)]
    assert len(cells)==2160 and cells.vs_base.min()>=-2.00001
    for k in POL:assert cells[cells.policy==k].swaps.sum()==logs[k].sum()
    for frame,name in zip([cells,x,s,cal,bd,d,cd,logs],["summary","main","metrics","calibration","boundary","contrasts","calibration_delta","proposals"]):
        frame.to_csv(OUT/(name+".csv"),index=False)
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(cells),proposals=len(logs),replays=REPS,
        original_stream_checks=2*270*N,worst=cells.vs_base.min(),negative_gap=int((cells.gap<-1e-9).sum())),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
