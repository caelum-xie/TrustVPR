"""Exchange separability on common, pre-veto candidate lists."""
import numpy as np
from .exp26 import shortlist

CLASS = ("auc","ap","brier","logloss_bits","three_class_accuracy")


def candidates(u,d,ref,w):
    rows=[]
    n = len(ref)
    for lo in range(0,n,w):
        hi = min(lo+w,n)
        a,b,valid = shortlist(u,d,np.arange(lo,hi)[None],ref[None,lo:hi])
        l,r = np.where(valid[0])
        if len(l):
            rows.append(np.column_stack((lo+a[0,l],lo+b[0,r])))
    return np.vstack(rows) if rows else np.empty((0,2),int)


def clusters(n,w,seed,reps):
    # Resample contiguous groups of complete windows; never treat candidate pairs as iid.
    block = 32
    num = int(np.ceil(n/block))
    rng = np.random.default_rng(seed)
    draws = rng.exponential(size=(reps,num))
    draws *= num/draws.sum(1,keepdims=True)
    return np.arange(n)//block,np.vstack((np.ones(num),draws))


def div(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def measures(y,prob,group,draws):
    """Exact weighted AUROC and AP, with ties and block multiplicities.
    y in -1,0,1. Positive means the added call improves on the revoked call.
    """
    n = len(draws)
    if not len(y):
        return np.full((len(CLASS),n),np.nan)
    pos = y==1
    score = prob[:,2]
    def total(x):
        return draws@np.bincount(group,weights=x,minlength=draws.shape[1])
    count = total(np.ones(len(y)))
    pp = total(pos.astype(float))
    nn = count-pp
    unique,idx = np.unique(-score,return_inverse=True)
    shape = len(unique),draws.shape[1]
    # For each positive-score threshold, count positive and negative scores per
    # block at the threshold and negatives ranked strictly below it.
    def counts(use):
        hist = np.zeros(shape)
        np.add.at(hist,(idx[use],group[use]),1.)
        return hist
    ht,hn = counts(pos),counts(~pos)
    keep = ht.sum(1)>0
    at = ht[keep]@draws.T
    good = ht.cumsum(0)[keep]@draws.T
    bad = hn.cumsum(0)[keep]@draws.T
    below = nn-bad+.5*(hn[keep]@draws.T)
    auc = div((at*below).sum(0),pp*nn)
    ap = div((at*good/np.maximum(good+bad,1)).sum(0),pp)
    ap[nn==0]=np.nan
    return np.stack([auc,ap,div(total((score-pos)**2),count),
                      div(total(-np.log2(prob[np.arange(len(y)),y+1].clip(1e-12,1))),count),
                      div(total((prob.argmax(1)==y+1).astype(float)),count)])
