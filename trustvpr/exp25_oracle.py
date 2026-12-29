"""Exact local exchange frontier with cumulative release and one stream risk bound."""
import numpy as np


def fallback(g,r,base,w,cap):
    # For fixed edit count and hit change, maximal savings dominates every other
    # solution. Keep signed savings until the final stream-level risk check.
    def options(lo,hi,eligible,sign):
        states = {(0,0):(0,())}
        for i in range(lo,hi):
            if base[i]!=eligible:
                continue
            for (k,h),(s,ids) in list(states.items()):
                key = k+1,h+sign*g[i]
                if k<cap and s+sign*r[i]>states.get(key,(-999,))[0]:
                    states[key] = (s+sign*r[i],ids+(i,))
        return states
    dp = {(0,0):(0,())}
    n = len(g)
    for lo in range(0,n,w):
        hi = min(lo+w,n)
        limit = (cap*hi+n-1)//n
        add = options(lo,hi,False,1)
        drop = options(lo,hi,True,-1)
        nd = {}
        for (k,h),(s,ids) in dp.items():
            for (u,a),(t,p) in add.items():
                if k+u>limit:
                    continue
                for (v,d),(z,q) in drop.items():
                    key = k+u,h+a+d
                    if u==v and s+t+z>nd.get(key,(-999,))[0]:
                        nd[key] = (s+t+z,ids+p+q)
        dp = nd
    _,_,_,edits = max((h,s,-k,ids) for (k,h),(s,ids) in dp.items() if s>=0)
    out = base.copy()
    if edits:
        out[list(edits)] ^= True
    return out


def local(g,r,base,w,cap):
    """Merge decreasing marginal gains, pruning to each prefix quota."""
    rows,n = base.shape
    if not cap:
        return base.copy()
    key = 100*g+r
    scores = np.zeros((rows,cap),int)
    adds = np.zeros_like(scores)
    drops = np.zeros_like(scores)
    rr = np.arange(rows)[:,None]
    for lo in range(0,n,w):
        hi = min(lo+w,n)
        limit = (cap*hi+n-1)//n
        c = base[:,lo:hi]
        val = key[:,lo:hi]
        a = np.argsort(np.where(c,999,-val),axis=1,kind="stable")[:,:limit]
        d = np.argsort(np.where(c,val,999),axis=1,kind="stable")[:,:limit]
        delta = np.where(~c[rr,a]&c[rr,d],val[rr,a]-val[rr,d],-999)
        both = np.column_stack((scores,delta))
        best = np.argsort(-both,axis=1,kind="stable")[:,:limit]
        scores[:,:limit] = both[rr,best]
        adds[:,:limit] = np.column_stack((adds,lo+a))[rr,best]
        drops[:,:limit] = np.column_stack((drops,lo+d))[rr,best]
    out = base.copy()
    i,j = np.where(scores>0)
    out[i,adds[i,j]] = True
    out[i,drops[i,j]] = False
    for i in np.flatnonzero(((out.astype(int)-base)*r).sum(1)<0):
        out[i] = fallback(g[i],r[i],base[i],w,cap)
    return out
