"""Audit route decisions, counterfactual outcomes and reference matches for the final figures."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
from itertools import combinations
from math import factorial

import numpy as np
from scipy.special import softmax

from . import gardens_point, nordland, confidence
from .budget_pareto import read
from .gain_routing import PriorityBudget
from .image_archive import read_image, verify_archive
from .retrieval import cosine_scores
from .shared_backbone import DIM

ROOT=Path("results/week4")
FIG=ROOT/"figures"
TABLE=ROOT/"tables"
EXPS=("NL1","NL2","GP1","GP2","GP3")
NAMES={"missed":"可纠正但未回退","both":"两条路径都错","harm":"回退引入错误",
       "rescued":"回退纠正","safe":"未回退且正确","kept":"回退前后都正确"}
BUDGETS=(20,50,80)
MODEL=json.loads(Path("results/shared_backbone/models.json").read_text())["gain"]


def save(name,rows):
    with (TABLE/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def classify(a,b,call):
    if not a and not b:
        return "both"
    if not a:
        return "rescued" if call else "missed"
    if call:
        return "kept" if b else "harm"
    return "safe"


def shap_values(x):
    # Exact Shapley decomposition relative to a single reference (training mean).
    # Masked standardized features are zero. No independence or causal claim.
    d=x.shape[1]
    ids=np.arange(1<<d)
    masks=(ids[:,None]>>np.arange(d))&1
    z=(x-MODEL["center"])/MODEL["scale"]
    scores=softmax((z[:,None,:]*masks)@np.array(MODEL["coef"]).T+MODEL["intercept"],axis=-1)@np.array(MODEL["classes"])
    contrib=[]
    for j in range(d):
        m=ids[masks[:,j]==0]
        weights=[factorial(k)*factorial(d-1-k)/factorial(d) for k in masks[m].sum(axis=1)]
        contrib.append((scores[:,m+(1<<j)]-scores[:,m])@weights)
    phi=np.stack(contrib,axis=1)
    np.testing.assert_allclose(scores[:,0]+phi.sum(axis=1),scores[:,-1],atol=1e-10)
    return scores[:,0],scores[:,-1],phi


def inputs():
    records=defaultdict(list)
    for r in read(Path("results/ablation/per_query.csv")):
        if r["architecture"]=="salad" or (r["architecture"],r["gate"],r["control"])==("shared","gain","online"):
            records[r["experiment"],int(r["budget_pct"])].append(r)
    return records


def analyze():
    TABLE.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(exist_ok=True)
    records=inputs()
    results,detail,counts=[],[],[]
    for exp in EXPS:
        ds,pairs=(nordland,nordland.NL_EXPERIMENTS) if exp.startswith("NL") else (gardens_point,gardens_point.GP_EXPERIMENTS)
        ref,q=pairs[exp]
        frames=np.array([int(r["query_frame"]) for r in records[exp,100]])
        assert len(frames)==(340 if exp.startswith("NL") else 200)
        assert (np.diff(frames)==1).all()
        def features(seq):
            path=Path('data/features/salad')/ds.ORIGINAL_ARCHIVE_MD5/(seq.lower().replace(" ","_")+".npz")
            with np.load(path) as cache:
                mask=np.isin(cache["frame_ids"],frames)
                np.testing.assert_array_equal(cache["frame_ids"][mask],frames)
                return cache["descriptors"][mask,:DIM]
        sim=cosine_scores(features(q),features(ref))
        x,candidates=confidence.describe_scores(sim,frames,2)
        base,pred,phi=shap_values(x)
        full=np.array([int(r["predicted_frame"]) for r in records[exp,100]])
        for b in BUDGETS:
            stream=records[exp,b]
            assert len(stream)==len(frames)
            ctl=PriorityBudget(MODEL,len(frames),b)
            out=[]
            for i,(frame,r) in enumerate(zip(frames,stream,strict=True)):
                score=float(r["score"])
                assert int(r["query_frame"])==frame
                call=ctl.step(score)
                assert int(r["full_called"])==call
                first=int(r["first_frame"])
                end=full[i] if call else first
                assert end==int(r["predicted_frame"])
                h1,h2=abs(first-frame)<=2,abs(full[i]-frame)<=2
                hit=abs(end-frame)<=2
                assert int(r["correct"])==hit
                tag=classify(h1,h2,call)
                rec=dict(experiment=exp,budget_pct=b,query_frame=frame,reference_sequence=ref,query_sequence=q,
                         first_frame=first,salad_frame=full[i],final_frame=end,first_hit=int(h1),salad_hit=int(h2),
                         called=int(call),correct=int(hit),error_frames=abs(end-frame),category=tag,
                         gain=score,cut=-ctl.budget.cut if ctl.budget.cut is not None else "",
                         mode=ctl.budget.mode,remaining_quota=ctl.budget.quota,latency_ms=r["latency_ms"])
                out.append(rec)
                if b==50:
                    detail.append(dict(**rec,cached_top1=candidates[i,0],cached_top2=candidates[i,1],
                        baseline_gain=base[i],cached_gain=pred[i],residual=score-pred[i],
                        **dict(zip(confidence.FEATURES,x[i])),**dict(zip(("phi_"+k for k in confidence.FEATURES),phi[i]))))
            results.extend(out)
            hist=Counter(r["category"] for r in out)
            errs=[r for r in out if not r["correct"]]
            assert sum(r['called'] for r in out)*100==b*len(out)
            assert len(errs)==sum(hist[t] for t in ("both","harm","missed"))
            counts.append(dict(experiment=exp,budget_pct=b,n=len(out),errors=len(errs),recall_at_1=1-len(errs)/len(out),
                               **{k:hist[k] for k in NAMES},near_3_5=sum(r["error_frames"]<=5 for r in errs),
                               far_gt20=sum(r["error_frames"]>20 for r in errs),
                               boundary_errors=sum(r["mode"]!="quantile" for r in errs)))
    for e in EXPS:
        g=[r for r in detail if r["experiment"]==e]
        high=np.percentile([r["top1_top2_margin"] for r in g],90)
        for r in g:
            r["high_margin"]=int(r["top1_top2_margin"]>=high)
            r["explain_ok"]=int(r["first_frame"]==r["cached_top1"] and abs(r["residual"])<=.005
                                and (r["cut"]=="" or (r["cached_gain"]>r["cut"])==r["called"]))
    save("routes",results)
    save("explanations_50",detail)
    save("failures_50",[r for r in detail if not r["correct"]])
    save("failure_counts",counts)
    return detail,counts


if __name__=="__main__":
    detail,counts=analyze()
    print("mismatches",sum(r["first_frame"]!=r["cached_top1"] for r in detail))
    print("absolute residual",np.percentile([abs(r["residual"]) for r in detail],[50,95,100]))
    print("base",detail[0]["baseline_gain"])
