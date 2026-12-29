"""EXP-14 size curves, within-size comparisons and paired contrasts."""
import csv
import numpy as np
from .crossfit_replay import OUT,CACHE,B,METRICS,SUBSETS,METHODS,prev,N
from .distill_report import DOMAINS,ALL
from .benchmark import write_table
from .risk import loss

GROUPS = {**DOMAINS,"all":ALL,**{e:(e,) for e in ALL}}
SIZES = ("avg680","avg1360","F012")


def average(scenes,validation):
    result = None
    for e in scenes:
        prefix = "validation" if validation else ("test" if e.startswith("NL") else "external")
        v = np.load(CACHE/f"{prefix}_{e}.npy",mmap_mode="r")
        if result is None:
            result = v.copy()
        else:
            result += v
    result /= len(scenes)
    return np.concatenate([result,result.mean(3,keepdims=True)],axis=3)


def emit(rows,meta,x,comparison):
    # x axes: controller, budget, metric, bootstrap replicate.
    ci = np.percentile(x[...,1:],[2.5,97.5],axis=-1)
    for i,policy in enumerate(prev.POLICIES):
        for j,b in enumerate((*B,"mean")):
            row = dict(**meta,policy=policy,budget=b,reference=comparison)
            for k,name in enumerate(METRICS):
                row[name],row[name+"_lo"],row[name+"_hi"] = [round(float(n),7) for n in
                    (x[i,j,k,0],ci[0,i,j,k],ci[1,i,j,k])]
            rows.append(row)


def main():
    rows,paired,selected = [],[],[]
    choices = {}
    for split,scopes in (("validation",{"Nordland":DOMAINS["Nordland"],"NL1":("NL1",),"NL2":("NL2",)}),("eval",GROUPS)):
        for scene,items in scopes.items():
            data = average(items,split=="validation")
            cohorts = {"F"+s:data[i] for i,s in enumerate(SUBSETS)}
            cohorts["avg680"] = data[:3].mean(0)
            cohorts["avg1360"] = data[3:6].mean(0)
            all_data = cohorts["F012"]
            if split=="validation" and scene=="Nordland":
                for h,p in enumerate(prev.POLICIES):
                    for j,b in enumerate(B):
                        # Strictly compare a gain-based candidate against confidence.
                        choices[p,b] = min(range(1,len(METHODS)),
                                            key=lambda m:(-all_data[m,h,j,0,0],all_data[m,h,j,1,0]))
            for name,z in cohorts.items():
                n = int(name[3:]) if name.startswith("avg") else 680*(len(name)-1)
                for m,g in enumerate(METHODS):
                    meta = dict(split=split,scene=scene,training=name,n=n,gate=g)
                    emit(rows,meta,z[m],"absolute")
                    if name in SIZES and m!=0:
                        emit(paired,meta,z[m]-z[0],"same_size_confidence")
                    if name=="F012":
                        emit(paired,meta,z[m]-cohorts["F2"][m],"original_size_same_gate")
                        emit(paired,meta,z[m]-cohorts["avg680"][m],"avg680_same_gate")
                        if m:
                            emit(paired,meta,z[m]-cohorts["F2"][0],"exp13_confidence")
            if scene in ("Nordland","Gardens Point","all"):
                # Keep paired bootstrap draws together even when the chosen model varies by budget.
                chosen = np.empty_like(all_data[0])
                for h,p in enumerate(prev.POLICIES):
                    for j,b in enumerate(B):
                        chosen[h,j] = all_data[choices[p,b],h,j]
                chosen[:,-1] = chosen[:,:-1].mean(1)
                meta = dict(split=split,scene=scene,training="F012",n=2040,gate="validation_pick")
                for ref,x in (("absolute",chosen),("same_size_confidence",chosen-all_data[0]),
                              ("exp13_confidence",chosen-cohorts["F2"][0])):
                    emit(selected,meta,x,ref)
    for r in selected:
        if r["budget"]!="mean":
            r["gate"] = METHODS[choices[r["policy"],r["budget"]]]
    for name,v in (("summary",rows),("paired",paired),("selected",selected)):
        write_table(OUT/(name+".csv"),v)
    print(len(rows),len(paired),flush=True)


if __name__=="__main__":
    main()
