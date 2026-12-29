"""EXP-41. Counterfactual barriers, label-assisted ceilings and executable controls."""
import numpy as np
import pandas as pd
from .exp41_evidence import OUT,SRC
from .exp40_local import SCENES,DEV,NEW
from .exp36_report import row
from .exp35_report import frac

TYPES = ("few_points","few_matches","few_inliers","veto_only","score_and_margin","global_reversal","competition")
KEY = ["scene","i"]
GROUPS = {**{s:[s] for s in SCENES},"dev3":DEV,"new7":NEW,"macro10":SCENES}


def pick(scores,f,gate=True):
    j = int(np.argmax(scores))
    return j if not gate or (f[j]>=8 and f[j]>=f[0]+3) else 0


def classify(ok,capacity,m,f,s):
    if capacity[ok].max()<8:return "few_points"
    if m[ok].max()<8:return "few_matches"
    if f[ok].max()<8:return "few_inliers"
    if ok[s.argmax()]:return "veto_only"
    if f[ok].max()<f[0]+3:return "score_and_margin"
    if ok[f.argmax()]:return "global_reversal"
    return "competition"


def evaluate():
    p=pd.read_csv(SRC/"pairs.csv").sort_values(KEY+["rank"])
    evidence=pd.read_csv(OUT/"evidence.csv")
    assert len(evidence)==870
    p=p.merge(evidence,on=KEY+["rank"],how="left",validate="1:1")
    p["joint"]=np.log1p(p.F)+10*p.cosine
    p["eligible"]=(p.F>=8)&(p.F>=p.groupby(KEY).F.transform("first")+3)
    old=pd.read_csv(SRC/"queries.csv")
    old=old[(old.budget==100)&(old.policy=="K10")].set_index(KEY)
    out,detail=[],[]
    for (scene,i),g in p.groupby(KEY,sort=False):
        assert g["rank"].tolist()==list(range(1,11))
        c,m,f,s,risk,ok=[g[k].to_numpy() for k in ("cosine","matches","F","joint","risk","positive")]
        local=np.log1p(f)
        base=pick(s,f)
        assert base+1==old.at[(scene,i),"chosen_rank"] and risk[base]==old.at[(scene,i),"risk"]
        failed=not ok[0] and ok.any() and not ok[base]
        assert failed==g.nq.notna().all()
        methods=dict(SALAD=0,baseline=base,no_gate=pick(s,f,False),
                     best_eligible=int(np.argmax(np.where(g.eligible.to_numpy()|(g["rank"].to_numpy()==1),s,-np.inf))),
                     raw_joint=pick(np.log1p(m)+10*c,f),raw_only=pick(m,f))
        for w in (0,1,2,5,8,12,15):methods[f"weight_{w}"]=pick(local+w*c,f)
        # Each rescue oracle modifies failed queries only. No regression or credit for harm prevention.
        rescue={name:base for name in ("gate","score","geometry","matching","extraction","menu","geometry_mask",
                "score_relax_margin","geometry_score","matching_score","top10")}
        if failed:
            cap=g[["nq","nr"]].min(axis=1).to_numpy(int)
            assert (cap>=m).all() and (m>=f).all()
            typ=classify(ok,cap,m,f,s)
            positive=np.flatnonzero(ok)
            high=lambda values:int(positive[values[positive].argmax()])
            best=high(s)
            fp,mp=high(f),high(m)
            rescue["top10"]=best
            for name,j in methods.items():
                if name.startswith("weight_") or name in ("raw_joint","raw_only","best_eligible","no_gate"):
                    if ok[j]:
                        rescue["menu"]=j
                        break
            masked=np.where(ok,f,0)
            choice=pick(np.log1p(masked)+10*c,masked)
            if ok[choice]:rescue["geometry_mask"]=choice
            if ok[s.argmax()]:rescue["gate"]=s.argmax()
            if f[fp]>=8:rescue["score_relax_margin"]=fp
            for name,upper in (("geometry",m),("matching",cap),("extraction",np.full(10,512))):
                # Give one positive its ideal support at a time. All negatives stay frozen.
                for j in positive:
                    ideal=f.copy()
                    ideal[j]=upper[j]
                    winner=pick(np.log1p(ideal)+10*c,ideal)
                    if ok[winner]:
                        rescue[name]=winner
                        break
            threshold=max(8,f[0]+3)
            for name,upper in (("score",f),("geometry_score",m),("matching_score",cap)):
                j=high(upper)
                if upper[j]>=threshold:rescue[name]=j
            detail.append(dict(scene=scene,i=i,query_file=g.query_file.iat[0],failure=typ,
                output=base+1,output_file=g.ref_file.iat[base],winner=s.argmax()+1,
                positive_rank=best+1,positive_file=g.ref_file.iat[best],positive_count=len(positive),
                best_F_rank=fp+1,best_matches_rank=mp+1,capacity=cap[ok].max(),
                max_matches=m[mp],max_F=f[fp],F_top1=f[0],required=threshold,
                F_positive=f[best],matches_positive=m[best],cosine_positive=c[best],
                F_negative=f[s.argmax()],cosine_negative=c[s.argmax()],
                joint_deficit=s.max()-s[best],log_support_gap=local[s.argmax()]-local[best],
                global_term_gap=10*(c[s.argmax()]-c[best]),positive_wins_raw=ok[m.argmax()],
                positive_wins_F=ok[f.argmax()],positive_wins_joint=ok[s.argmax()],
                **{"rescue_"+k:bool(ok[j]) for k,j in rescue.items()}))
        methods.update({"oracle_"+k:v for k,v in rescue.items()})
        methods["oracle_safe_top10"]=int(np.argmax(ok)) if ok.any() else base
        for name,j in methods.items():
            out.append(dict(scene=scene,i=i,method=name,rank=j+1,risk=risk[j],hit=ok[j],
                corrected=not ok[0] and ok[j],harmed=ok[0] and not ok[j],
                rescued=failed and ok[j],lost_fix=not ok[0] and ok[base] and not ok[j],
                new_harm=ok[0] and ok[base] and not ok[j],saved_harm=ok[0] and not ok[base] and ok[j],
                delta=int(ok[j])-int(ok[base]),risk_delta=risk[j]-risk[base]))
    detail=pd.DataFrame(detail)
    assert len(detail)==87
    p[p.nq.notna()].to_csv(OUT/"failed_pairs.csv",index=False)
    detail.to_csv(OUT/"failures.csv",index=False)
    q=pd.DataFrame(out)
    assert (q.delta==q.rescued.astype(int)-q.lost_fix+q.saved_harm-q.new_harm).all()
    q.to_csv(OUT/"queries.csv",index=False)
    return q,detail


def intervals(q,detail):
    raw,counts={},{}
    for s in SCENES:
        ix=np.load(f"data/features/exp28/control_{s}.npz")["ix"].astype(int)
        raw[s]={}
        for name,g in q[q.scene==s].groupby("method"):
            np.testing.assert_array_equal(g.i,ix[0])
            x={k:g[k].to_numpy()[ix].sum(1) for k in ("corrected","harmed","rescued","lost_fix","saved_harm","new_harm")}
            for k,target,scale in [("hit","r1",100),("delta","delta_pp",100),("risk","risk",1),("risk_delta","risk_delta",1)]:
                x[target]=g[k].to_numpy()[ix].mean(1)*scale
            raw[s][name]=x
        label=detail[detail.scene==s].set_index("i").failure.reindex(ix[0],fill_value="other")
        counts[s]={k:(label.to_numpy()==k)[ix].sum(1) for k in TYPES}
    results,types=[],[]
    for scope,scenes in GROUPS.items():
        dist={k:sum(counts[s][k] for s in scenes) for k in TYPES}
        total=sum(dist.values())
        for k,x in dist.items():
            types.append(row(dict(scope=scope,failure=k,n=total[0]),dict(count=x,share_pct=frac(x,total))))
        for method in raw[scenes[0]]:
            samples=[raw[s][method] for s in scenes]
            pooled={k:(np.mean if k in ("r1","risk","delta_pp","risk_delta") else np.sum)([v[k] for v in samples],axis=0) for k in samples[0]}
            pooled["rescue_pct"]=frac(pooled["rescued"],total)
            results.append(row(dict(scope=scope,method=method,valid_denominator=int((total[1:]>0).sum())),pooled))
    df=pd.DataFrame(results)
    df.to_csv(OUT/"summary.csv",index=False)
    df[df.method.str.startswith("oracle")].to_csv(OUT/"oracle.csv",index=False)
    pd.DataFrame(types).to_csv(OUT/"types.csv",index=False)
    return df


if __name__=="__main__":
    df=intervals(*evaluate())
    print(df[df.scope=="macro10"][["method","r1","delta_pp","rescued","lost_fix","new_harm","saved_harm"]].round(3).to_string(index=False))
