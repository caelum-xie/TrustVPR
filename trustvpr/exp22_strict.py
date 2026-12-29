"""Supplementary deterministic bound, separate from the frozen statistical tests."""
from .exp22_eval import (np,pd,OUT,P,e,m,prev,threadpool_limits,streams,scores,FAMILIES)

def guard(cp,rp,b,max_swaps):
    n=len(cp)
    left=shadow_left=n*b//100
    price=shadow_price=1-b/100
    added=dropped=0
    calls=np.zeros(n,bool)
    ranks=np.empty(n)
    for j,(c,r) in enumerate(zip(cp,rp)):
        shadow=int(shadow_left>0 and (c>=shadow_price or shadow_left==n-j))
        shadow_price+=.05*(shadow-b/100)
        shadow_left-=shadow
        delta=min(P["cap"],max(-P["cap"],r-c)) if abs(c-price)<=P["window"] else 0.
        ranks[j]=c+delta
        candidate=int(left>0 and (ranks[j]>=price or left==n-j))
        if candidate>shadow and added==max_swaps:
            candidate=shadow
        if candidate<shadow and dropped==max_swaps:
            candidate=shadow
        added+=int(candidate>shadow)
        dropped+=int(candidate<shadow)
        calls[j]=candidate
        left-=candidate
        price+=.05*(candidate-b/100)
    assert left==shadow_left==0 and added==dropped<=max_swaps
    return calls,ranks,added


def main():
    masks=np.load(OUT/"calls.npz")
    rows,macros,save=[],[],{}
    for k,s,a,b,w,inputs in streams():
        if k!=10:
            continue
        c,_,cp,rp,_=inputs
        n=len(cp)
        gain=(b==0).astype(int)-(a==0)
        base=masks[f"10_{s}_confidence"]
        strict=[]
        for j,budget in enumerate(e.B):
            prior,_,_=guard(cp,rp,budget,n//100)
            np.testing.assert_array_equal(prior,masks[f"10_{s}_guard"][j])
            call,rank,swaps=guard(cp,rp,budget,n//200)
            strict.append(call)
            delta=100*((call.astype(int)-base[j])*gain).mean()
            assert abs(delta)<=200*swaps/n+1e-10 and 200*(n//200)/n<=1
            rows.append(dict(scene=s,budget=budget,n=n,swap_cap=n//200,swaps=swaps,
                             max_loss_pp=200*(n//200)/n,delta_r1=delta))
        strict=np.stack(strict)
        save[s]=strict
        val=prev.prior.measures(w,strict,a,b)
        ref=prev.prior.measures(w,base,a,b)
        macros.append((val,ref))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/"strict.csv",index=False)
    np.savez_compressed(OUT/"strict_calls.npz",**save)
    row={}
    for name,z in zip(prev.prior.MET,np.mean([a-b for a,b in macros],0).mean(0)):
        e.ci(row,"delta_"+name,z)
    pd.DataFrame([row]).to_csv(OUT/"strict_macro.csv",index=False)
    print(table.groupby("scene").agg({"delta_r1":["min","mean"],"swaps":"sum","max_loss_pp":"max"}))
    print(row)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
