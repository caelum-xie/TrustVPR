"""EXP-24 paired replays, matching EXP-23 quotas and oracle on every replicate."""
from .exp24_model import (OUT, WINDOW, predict, project, joint_features, design, np,
                          json, hashlib, Path, e, prev, threadpool_limits)
from . import exp24_model, exp23 as old
import pandas as pd

NAMES = ("confidence","guard","two_heads","joint_unfiltered","joint","offline_joint","safe_oracle")
KEYS = ("r1","risk","swaps","add_correct","drop_harm","gain_pp","gap_pp",
        "closed_pp","risk_vs_guard","risk_vs_base","add_rate","harm_rate",
        "add_vs_guard","harm_vs_guard")


def values(x,model,b):
    xx = design((x-model["center"])/model["scale"],b)
    a,d = [predict(xx,model[k]) for k in ("add","drop")]
    aa,dd = np.broadcast_arrays(a[:,None,:],d[None,:,:])
    raw = aa-dd
    joint = raw+project(joint_features(aa,dd),model["joint"])
    return a,d,raw,joint


def route(ix, base, val, window=WINDOW):
    """Commit at buffer close, never revisit an earlier buffer."""
    a,d,raw,joint = val
    rows,n = base.shape
    cap = n//100
    online = window<n
    outputs = {name:base.copy() for name in (NAMES[2:5] if online else ("offline_joint",))}
    used = {name:np.zeros(rows,int) for name in outputs}
    rr = np.arange(rows)
    for start in range(0,n,window):
        stop = min(n,start+window)
        # Release exchange allowance gradually. Never borrow another stream's quota.
        limit = (cap*stop+n-1)//n
        ref, ids = base[:,start:stop], ix[:,start:stop]
        width = min(stop-start, 6)
        plus = np.argsort(np.where(ref,np.inf,-a[ids,0]),axis=1,kind="stable")[:,:width]
        minus = np.argsort(np.where(ref,d[ids,0],np.inf),axis=1,kind="stable")[:,:width]
        add,drop = ids[rr[:,None],plus],ids[rr[:,None],minus]
        valid = (~ref[rr[:,None],plus])[:,:,None] & ref[rr[:,None],minus][:,None,:]
        for name,out in outputs.items():
            score = (raw if name=="two_heads" else joint)[add[:,:,None],drop[:,None,:]]
            ok = valid & (score[...,0]>0)
            if name!="joint_unfiltered":
                ok &= score[...,1]>=0
            utility = np.where(ok,score[...,0],-np.inf)
            for _ in range(limit):
                choice = utility.reshape(rows,-1).argmax(1)
                u,v = choice//width, choice%width
                hits = rr[(used[name]<limit)&np.isfinite(utility[rr,u,v])]
                if not len(hits):
                    break
                out[hits,start+plus[hits,u[hits]]] = True
                out[hits,start+minus[hits,v[hits]]] = False
                used[name][hits] += 1
                utility[rr,u,:] = -np.inf
                utility[rr,:,v] = -np.inf
    return outputs


def measure(mask,base,g,r,loss,cap):
    add, drop = mask&~base, base&~mask
    count = add.sum(1)
    assert np.array_equal(count,drop.sum(1)) and np.all(count<=cap)
    diff = mask.astype(int)-base
    h = (diff*g).sum(1)
    assert np.all(abs(h)*100<=2*base.shape[1])
    return np.stack([((loss==0).sum(1)+h)*100/base.shape[1],
        loss.mean(1)-(diff*r).mean(1),count,(add&(g==1)).sum(1),(drop&(g==1)).sum(1)])


def rates(z):
    return np.divide(100*z[3:5],z[2],out=np.full_like(z[3:5],np.nan),where=z[2]>0)


def summarize(info,X):
    ref,guard,oracle = X[0],X[1],X[-1]
    for name,v in zip(NAMES,X):
        row = dict(**info,method=name)
        metrics = np.vstack((v,v[0]-ref[0],oracle[0]-v[0],v[0]-guard[0],
                              v[1]-guard[1],v[1]-ref[1],rates(v),rates(v)-rates(guard)))
        for key,z in zip(KEYS,metrics):
            ok = z[1:][np.isfinite(z[1:])]
            ci = np.percentile(ok,[2.5,97.5]) if len(ok) and np.isfinite(z[0]) else (np.nan,np.nan)
            row.update({key:z[0],key+"_lo":ci[0],key+"_hi":ci[1]})
            if key in ("add_rate","add_vs_guard"):
                row[key+"_valid"] = len(ok)
        yield row


def run():
    cfg = json.loads((OUT/"frozen.json").read_text())
    assert cfg["source"]==hashlib.sha256(Path(exp24_model.__file__).read_bytes()).hexdigest()
    audit = json.loads((old.OUT/"audit.json").read_text())
    for f,h in audit["exp22"].items():
        assert hashlib.sha256((old.SOURCE/f).read_bytes()).hexdigest()==h
    t = pd.read_csv(old.SOURCE/"queries.csv.gz",float_precision="round_trip")
    saved = np.load(old.OUT/"calls.npz")
    bank = e.data()
    kit,tokyo = prev.prior.kitti()[0],prev.tokyo.load()[0]
    rows,macro,masks,edits = [],[],{},[]
    for k in (10,8,6):
        totals = {}
        for scene in prev.SCENES:
            print(k,scene,flush=True)
            model = cfg["models"][f"{k}_{e.FAMILY.get(scene,'KITTI')}"]
            assert scene not in model["sources"]
            x,early,full = (kit[k] if scene=="KITTI" else tokyo[k] if scene=="Tokyo"
                            else bank[322,k][scene])
            z = t[(t.depth==k)&(t.scene==scene)]
            np.testing.assert_array_equal(z.early,early)
            np.testing.assert_array_equal(z.full,full)
            n = len(z)
            ix = old.indices(scene,n)
            cp,rp,lo = [z[key].to_numpy()[ix] for key in ("prior_rank","pair_rank","lower")]
            g = ((full==0).astype(int)-(early==0))[ix]
            r = (early-full)[ix]
            for b in e.B:
                key = f"{k}_{scene}_{b}_2_"
                base = e.decisions(cp,b,True)
                assert np.all(base.sum(1)==n*b//100)
                guard = old.guarded(cp,rp,lo,base,b,n//100,False)
                val = values(x,model,b)
                choices = dict(confidence=base,guard=guard,**route(ix,base,val),**route(ix,base,val,n))
                safe = old.ceilings(g,r,base,n//100)[2][-1]
                loss = np.where(base,full[ix],early[ix])
                stats = []
                for method,mask in choices.items():
                    if method in ("guard","confidence"):
                        np.testing.assert_array_equal(mask[0],saved[key+method])
                    masks[key+method] = mask[0]
                    stats.append(measure(mask,base,g,r,loss,n//100))
                    if method in NAMES[2:6]:
                        for i in np.flatnonzero(mask[0]!=base[0]):
                            sign = 1 if mask[0,i] else -1
                            edits.append(dict(depth=k,scene=scene,budget=b,method=method,i=i,
                                action="add" if sign==1 else "drop",hit_change=sign*g[0,i],
                                risk_saved=sign*r[0,i],pred_add=val[0][i,0],pred_cost=val[1][i,0]))
                assert list(choices)==list(NAMES[:-1])
                # The EXP-23 tie-break picks a specific set of exchanges. Reconstruct
                # it for directional rates, including all risk-conflict fallbacks.
                oracle = oracle_mask(g,r,base,safe)
                np.testing.assert_array_equal(oracle[0],saved[key+"safe_oracle"])
                masks[key+"safe_oracle"] = oracle[0]
                sv = measure(oracle,base,g,r,loss,n//100)
                np.testing.assert_allclose(sv[0],stats[0][0]+safe[:,0]*100/n)
                np.testing.assert_allclose(sv[1],stats[0][1]-safe[:,1]/n,atol=1e-12)
                assert np.all(sv[1]<=stats[0][1]+1e-12)
                X = np.stack([*stats,sv])
                rows.extend(summarize(dict(depth=k,scene=scene,budget=b,n=n,calls=n*b//100,cap=n//100),X))
                for budget in (0,b):
                    totals[budget] = totals.get(budget,0)+X
        for b,X in totals.items():
            count = 90 if b==0 else 10
            X[:,:2] /= count
            macro.extend(summarize(dict(depth=k,budget=b,streams=count),X))
        pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
        pd.DataFrame(macro).to_csv(OUT/"macro.csv",index=False)
        pd.DataFrame(edits).to_csv(OUT/"edits.csv",index=False)
        np.savez_compressed(OUT/"calls.npz",**masks)
    assert len(rows)==1890 and len(macro)==210


def oracle_mask(g,r,base,safe):
    k = safe[:,2]
    key = g*32+r
    out = base.copy()
    for sign,eligible in [(1,~base),(-1,base)]:
        order = np.argsort(np.where(eligible,-sign*key,100),axis=1,kind="stable")[:,:k.max()]
        rows,j = np.where(np.arange(k.max())[None,:]<k[:,None])
        out[rows,order[rows,j]] = sign==1
    delta = out.astype(int)-base
    wrong = ((delta*g).sum(1)!=safe[:,0]) | ((delta*r).sum(1)!=safe[:,1])
    for i in np.flatnonzero(wrong):
        _,edits = old.fallback(g[i],r[i],base[i],base.shape[1]//100)
        out[i] = base[i]
        out[i,edits] ^= True
    return out


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
