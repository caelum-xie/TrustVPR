"""Cross-fitted gain targets with quota opportunity cost, and source block uncertainty."""
from .exp34_source import OUT,CACHE,DOMAINS,np,pd,threadpool_limits,COLS
from .exp33_drift import mix,calibrate,json
from .exp24_model import ridge
from .exp20_model import mass

POL=["original","dynamic","loss","gain","lcb","fusion"]
B=200


def advantage(score,utility,hit,limit):
    """Change one current decision, then resume raw greedy execution."""
    n=len(hit)
    cap=int(max(limit))
    value=np.zeros((n+1,cap+1))
    for k in range(n-1,-1,-1):
        value[k]=value[k+1]
        if score[k]>0:
            value[k,:limit[k]]=hit[k]+value[k+1,1:limit[k]+1]
    target=np.zeros(n)
    valid=np.zeros(n,bool)
    used=0
    for k in range(n):
        if used>=limit[k]:continue
        raw=int(score[k]>0)
        cal=int(utility[k]>0)
        valid[k]=raw!=cal
        target[k]=(cal-raw)*(hit[k]+value[k+1,used+1]-value[k+1,used])
        used+=raw
    return target,valid


def design(raw,cal,score,u,end,n,b,w):
    pos=end/n
    direction=(u>0).astype(int)-(score>0)
    base=np.column_stack([raw[:,0],raw[:,2],cal[:,0],cal[:,2],score,u,np.abs(score),
                          np.abs(u),np.linalg.norm(cal-raw,axis=1),pos,
                          np.broadcast_to(b/100,len(u)),np.broadcast_to(w/16,len(u))])
    return np.column_stack([base,direction,direction[:,None]*base])


def train(df):
    df=df.reset_index(drop=True)
    raw,cal=df[COLS].values,df[["cn","cz","cp"]].values
    y=np.eye(3)[np.sign(df.gain.values)+1]
    better=((raw-y)**2-(cal-y)**2).sum(1)
    x=design(raw,cal,df.score.values,df.utility.values,df.end.values,df.n.values,
             df.budget.values,df.window.values)
    delta=np.zeros(len(df))
    keep=np.zeros(len(df),bool)
    for _,s in df.groupby(["segment","budget","window"],sort=False):
        limit=((s.n//100)*s.end+s.n-1)//s.n
        delta[s.index],keep[s.index]=advantage(s.score.values,s.utility.values,s.gain.values,limit.values)
    domain=df.domain.values
    center=x.mean(0)
    scale=x.std(0).clip(.01)
    x=np.clip((x-center)/scale,-5,5)
    loss=ridge(x,better,mass(domain),.1)
    weights=mass(domain[keep])
    gain=ridge(x[keep],delta[keep],weights,.1)
    # One shared multiplier per contiguous source block, across windows and budgets.
    _,block=np.unique(np.column_stack([df.segment,(df.end-1)//32])[keep],axis=0,return_inverse=True)
    rng=np.random.default_rng(3401)
    boot=[ridge(x[keep],delta[keep],weights*rng.exponential(size=block.max()+1)[block],.1)
          for _ in range(B)]
    return dict(center=center.tolist(),scale=scale.tolist(),loss=loss,gain=gain,boot=boot,
                domains=sorted(set(domain)),proposals=len(df),disagreements=int(keep.sum()),
                blocks=int(block.max()+1),improved=int((delta>0).sum()),harmed=int((delta<0).sum()))


def predict(x,model):
    z=np.clip((x-model["center"])/model["scale"],-5,5)
    z=np.column_stack([np.ones(len(x)),z])
    point=z@np.array([model["loss"],model["gain"]]).T
    bounds=np.zeros(len(x))
    for lo in range(0,len(x),4096):
        vals=z[lo:lo+4096]@np.asarray(model["boot"]).T
        bounds[lo:lo+len(vals)]=np.quantile(vals,.05,axis=1)
    return point[:,0],point[:,1],bounds


def policies(raw,score,cfg,dx,dp,model,end,n,b,w):
    cal=calibrate(raw,cfg["pipeline"])
    u=cal@cfg["gain"]
    loss,gain,lcb=predict(design(raw,cal,score,u,end,n,b,w),model)
    disagree=(score>0)!=(u>0)
    previous=list(mix(raw,score,cfg,dx,dp))
    dynamic=previous[2][2]
    # Require a positive lower bound. Scale by its fraction of point benefit.
    conservative=np.where(disagree&(gain>0)&(lcb>0),np.clip(lcb/np.maximum(gain,1e-10),0,1),0.)
    for a in [np.zeros(len(raw)),dynamic,loss>0,disagree&(gain>0),conservative,previous[3][2]]:
        alpha=a.astype(float)
        t=alpha[:,None]
        yield (1-t)*raw+t*cal,(1-alpha)*score+alpha*u,alpha,loss,gain,lcb


if __name__=="__main__":
    with threadpool_limits(limits=1):
        cfg={}
        for t in DOMAINS:
            for rank in ("tree","rank"):
                name=t+"_"+rank
                cfg[name]=train(pd.read_csv(CACHE/(name+".csv")))
                print(name,cfg[name]["disagreements"],cfg[name]["blocks"],flush=True)
        (OUT/"models.json").write_text(json.dumps(cfg))
