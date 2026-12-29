"""Safe exchange ceilings on frozen EXP-22 streams. No target labels in policies."""
from pathlib import Path
from itertools import combinations_with_replacement
import hashlib
import json

import numpy as np
import pandas as pd
from .exp22_replay import indices, e, P, threadpool_limits, OUT as SOURCE

OUT = Path("results/exp23")
MARGINS = (.5, 1, 2)
MET = ("r1", "risk", "swaps", "gain_pp", "risk_change", "safe_gap_pp",
       "quota_gap_pp", "risk_cost_pp", "unused_pp", "selection_pp", "vs_guard_pp")


def guarded(cp, rp, lower, base, b, limit, joint):
    """Shadow EXP-22 correctness controller, with independent vetoes per side."""
    if not limit:
        return base
    rows, n = cp.shape
    left = np.full(rows, n*b//100)
    price = np.full(rows, 1-b/100)
    plus = np.zeros(rows, int)
    minus = plus.copy()
    out = np.empty_like(base)
    diff = np.clip(rp-cp, -P["cap"], P["cap"])
    if joint:
        diff[lower <= 0] = 0
    for i in range(n):
        c, ref = cp[:, i], base[:, i]
        score = np.where(abs(c-price) <= P["window"], c+diff[:, i], c)
        take = (left > 0) & ((score >= price) | (left == n-i))
        take = np.where((take & (plus == limit)) | (~take & (minus == limit)), ref, take)
        plus += take & ~ref
        minus += ~take & ref
        out[:, i] = take
        left -= take
        price += .05*(take-b/100)
    assert not left.any() and np.all(plus == minus) and np.all(plus <= limit)
    return out


def fallback(g, r, base, cap):
    """Exact risk-feasible optimum for small caps when the greedy optimum fails."""
    best = (0, 0, 0)
    chosen = []
    def side(mask, sign, count):
        ids = {v: np.flatnonzero(mask & (sign*g == v)) for v in (-1, 0, 1)}
        ids = {v: j[np.argsort(-sign*r[j], kind="stable")] for v, j in ids.items()}
        for pat in combinations_with_replacement(ids, count):
            ix = np.concatenate([ids[v][:pat.count(v)] for v in ids])
            if len(ix) == count:
                yield sum(pat), int(sign*r[ix].sum()), list(ix)
    for k in range(1, cap+1):
        drops = list(side(base, -1, k))
        for x, y, a in side(~base, 1, k):
            for u, v, d in drops:
                key = (x+u, y+v, -k)
                if y+v >= 0 and key > best:
                    best, chosen = key, a+d
    return (*best[:2], -best[2]), chosen


def ceilings(g, r, base, cap):
    """For each exact exchange count, maximize gain then savings on each side.
    Return changes (hits, risk saved, swaps) and first-stream edit indices.
    """
    rows, n = base.shape
    width = min(base[0].sum(), (~base[0]).sum())
    assert cap <= width and np.all(base.sum(1) == base[0].sum())
    key = 32*g+r   # absolute per-query savings <= 10
    def order(eligible, sign):
        return np.argsort(np.where(eligible, -sign*key, 100), axis=1,
                          kind="stable")[:, :width]
    add, drop = order(~base, 1), order(base, -1)
    def prefix(x):
        delta = np.take_along_axis(x, add, 1)-np.take_along_axis(x, drop, 1)
        return np.column_stack((np.zeros(rows, int), delta.cumsum(1)))
    hit, saved = prefix(g), prefix(r)
    objective = hit*(20*n+1)+saved
    ii = np.arange(rows)
    def best(m):
        k = objective[:, :m+1].argmax(1)
        return np.stack((hit[ii, k], saved[ii, k], k), 1)
    def edits(z):
        k = z[0, 2]
        return [*add[0, :k], *drop[0, :k]]
    free = best(width)
    bounded, safe, changes = [], [], []
    for m in range(cap+1):
        raw = best(m)
        z = raw.copy()
        ix = edits(z)
        for j in np.flatnonzero(raw[:, 1] < 0):
            z[j], alt = fallback(g[j], r[j], base[j], m)
            if j == 0:
                ix = alt
        bounded.append(raw)
        safe.append(z)
        changes.append(ix)
    return free, np.stack(bounded), np.stack(safe), changes, edits(free)


def offline_pair(score, base, cap):
    """Diagnostic with future scores but no labels. Swap only positive logit gaps."""
    mask = base.copy()
    if cap:
        add = np.argsort(np.where(base, np.inf, -score), axis=1, kind="stable")[:,:cap]
        drop = np.argsort(np.where(base, score, np.inf), axis=1, kind="stable")[:,:cap]
        rows = np.arange(len(base))[:,None]
        ok = score[rows,add] > score[rows,drop]
        mask[rows,add] = ok
        mask[rows,drop] = ~ok
    return mask


def evaluate(z, ix, b, old, strict, saved_masks):
    n = len(z)
    cp, rp, lo = (z[col].to_numpy()[ix] for col in ("prior_rank", "pair_rank", "lower"))
    early, full = (z[col].to_numpy(dtype=int)[ix] for col in ("early", "full"))
    g = (full == 0).astype(int)-(early == 0)
    r = early-full
    base = e.decisions(cp, b, True)
    scene, depth = z.scene.iloc[0], z.depth.iloc[0]
    key = f"{depth}_{scene}"
    j = e.B.index(b)
    np.testing.assert_array_equal(base[0], old[key+"_confidence"][j])
    assert np.all(base.sum(1) == n*b//100)
    loss = np.where(base, full, early)
    ref = (loss == 0).sum(1)
    total = loss.sum(1)
    free, raw, safe, changes, unlim = ceilings(g, r, base, n//100)
    def measure(mask):
        delta = mask.astype(int)-base
        return np.stack(((delta*g).sum(1), (delta*r).sum(1), (delta > 0).sum(1)), 1)
    def edited(ids):
        m = base[0].copy()
        if len(ids):
            m[ids] ^= True
        return m
    for eps in MARGINS:
        cap = int(n*eps/200)
        guard = guarded(cp, rp, lo, base, b, cap, False)
        joint = guarded(cp, rp, lo, base, b, cap, True)
        if eps == 2:
            np.testing.assert_array_equal(guard[0], old[key+"_guard"][j])
        if eps == 1 and depth == 10:
            np.testing.assert_array_equal(guard[0], strict[scene][j])
        offline = offline_pair(z["pair"].to_numpy()[ix], base, cap)
        guard_val = measure(guard)
        for method, v, mask in (
            ("confidence", np.zeros_like(free), base[0]),
            ("guard", guard_val, guard[0]),
            ("offline_pair", measure(offline), offline[0]),
            ("joint_guard", measure(joint), joint[0]),
            ("safe_oracle", safe[cap], edited(changes[cap])),
            ("cap_oracle", raw[cap], edited(changes[cap] if raw[cap,0,1]>=0 else
                greedy_edits(g[0], r[0], base[0], raw[cap,0,2]))),
            ("free_oracle", free, edited(unlim))):
            h, q, swaps = v.T
            assert mask.sum() == n*b//100
            d = mask.astype(int)-base[0]
            assert (d@g[0], d@r[0], (d>0).sum()) == tuple(v[0])
            saved_masks[f"{key}_{b}_{eps}_{method}"] = mask
            gap = safe[cap,:,0]-h
            quota = free[:,0]-raw[cap,:,0]
            cost = raw[cap,:,0]-safe[cap,:,0]
            assert np.all(quota>=0) and np.all(cost>=0) and np.all(safe[cap,:,1]>=0)
            if method != "free_oracle":
                assert np.all(swaps<=cap) and np.all(abs(h)<=2*swaps)
                matched = raw[swaps, np.arange(len(swaps)), 0]
                unused = raw[cap,:,0]-matched
                selection = matched-h
                assert np.all(unused>=0) and np.all(selection>=0)
            else:
                unused = selection = np.full(len(h), np.nan)
            scale = 100/n
            yield (eps, method), np.stack(((ref+h)*scale, (total-q)/n, swaps,
                h*scale, -q/n, gap*scale, quota*scale, cost*scale,
                unused*scale, selection*scale, (h-guard_val[:,0])*scale))


def greedy_edits(g, r, mask, k):
    key = g*32+r
    return [*np.argsort(np.where(mask, 100, -key), kind="stable")[:k],
            *np.argsort(np.where(mask, key, 100), kind="stable")[:k]]


def summarize(rows, info, arr):
    lo, hi = np.percentile(arr[:,1:], [2.5,97.5], axis=1)
    for name, v, a, b in zip(MET, arr[:,0], lo, hi):
        info.update({name:v, name+"_lo":a, name+"_hi":b})
    rows.append(info)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ["queries.csv.gz","calls.npz","strict_calls.npz"]
    hashes = {f:hashlib.sha256((SOURCE/f).read_bytes()).hexdigest() for f in source}
    data = pd.read_csv(SOURCE/source[0], float_precision="round_trip")
    old, strict = (np.load(SOURCE/f) for f in source[1:])
    assert len(data.groupby(["depth","scene"])) == 30
    rows, macro, masks = [], [], {}
    for depth, df in data.groupby("depth", sort=False):
        acc = {}
        for scene, z in df.groupby("scene"):
            print(depth, scene, flush=True)
            n = len(z)
            assert np.array_equal(z.i, np.arange(n)) and n<400
            ix = indices(scene,n)
            for b in e.B:
                for (eps, method), arr in evaluate(z, ix, b, old, strict, masks):
                    info = dict(depth=depth, scene=scene, budget=b, margin=eps,
                                method=method, n=n, calls=n*b//100, cap=int(n*eps/200))
                    summarize(rows, info, arr)
                    for scope in ("scenes", "families"):
                        size = next(len(ss) for ss in P["families"].values() if scene in ss)
                        weight = .1 if scope=="scenes" else 1/(6*size)
                        for budget in (b, 0):
                            key = (scope, budget, eps, method)
                            acc[key] = acc.get(key,0)+arr*(weight if budget else weight/9)
        for (scope, b, eps, method), arr in acc.items():
            summarize(macro, dict(depth=depth, scope=scope, budget=b,
                                  margin=eps, method=method), arr)
        pd.DataFrame(rows).to_csv(OUT/"summary.csv", index=False)
        pd.DataFrame(macro).to_csv(OUT/"macro.csv", index=False)
        np.savez_compressed(OUT/"calls.npz", **masks)
    (OUT/"audit.json").write_text(json.dumps(dict(exp22=hashes, replicates=e.REPS,
        cells=len(rows), masks=len(masks), margins=MARGINS, checks="quota, caps, risk, monotonicity, EXP22 route parity"),indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
