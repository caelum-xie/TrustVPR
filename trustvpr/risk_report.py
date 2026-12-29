"""Plot EXP-03 and audit risk transitions using only saved decisions."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .oracle_gap import ARCH, GROUPS, SIZES, SCOPES, BUDGETS, read

OUT = Path("results/risk")
COLORS = {"margin":"#797381", "gain":"#1761b1", "risk":"#b53e05"}


def audit(write=True):
    result = {}
    for r in read(OUT/"per_query.csv"):
        key = r["experiment"], r["architecture"], int(r["budget_pct"]), r["gate"]
        f = int(r["query_frame"])
        choice = int(r["called"])
        err = abs(int(r["full_frame" if choice else "first_frame"])-f)
        assert err == int(r["error_frames"]) and int(r["risk"]) == (0 if err<=2 else 1 if err<=5 else 3 if err<=20 else 10)
        result.setdefault(key, []).append((f, err, choice, int(r["risk"])))
    rows = read(OUT/"summary.csv")
    assert len(rows) == 378 and len(result) == 270
    transitions = []
    for r in rows:
        name,a,b,g = r["experiment"],r["architecture"],int(r["budget_pct"]),r["gate"]
        def combine(gate):
            return np.array([x for e in GROUPS[name] for x in result[e,a,b,gate]]).T
        ids,err,calls,cost = combine(g)
        assert len(ids) == int(r["queries"]) and calls.sum() == int(r["calls"])
        np.testing.assert_allclose([float(r[k]) for k in ("r1_pct","mean_risk","severe_pct")],
                                   [100*np.mean(err<=2),cost.mean(),100*np.mean(err>20)])
        if g != "risk":
            ix,new,mask,_ = combine("risk")
            np.testing.assert_array_equal(ids,ix)
            transitions.append(dict(experiment=name, architecture=a, budget_pct=b, baseline=g,
                                    changed_calls=sum(mask!=calls), severe_removed=sum((err>20)&(new<=20)),
                                    severe_added=sum((err<=20)&(new>20)), gained_hits=sum((err>2)&(new<=2)),
                                    lost_hits=sum((err<=2)&(new>2))))
    if not write:
        return rows
    with (OUT/"transitions.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=transitions[0])
        w.writeheader()
        w.writerows(transitions)
    return rows


def plots(rows, scopes, metrics, filename):
    fig,axes = plt.subplots(len(scopes),len(metrics),figsize=(4.6*len(metrics),2.6*len(scopes)+1.45))
    for i,(name,arch) in enumerate(scopes):
        for j,(scene,key,label) in enumerate(metrics):
            ax = axes[i,j]
            for gate,marker in zip(COLORS,"so^"):
                part = [r for r in rows if r["experiment"]==(scene or name) and r["architecture"]==arch and r["gate"]==gate]
                x = [int(r["budget_pct"]) for r in part]
                assert tuple(x) == BUDGETS
                y,l,h = [[float(r[key+t]) for r in part] for t in ("","_lo95","_hi95")]
                ax.fill_between(x,l,h,color=COLORS[gate],alpha=.095)
                ax.plot(x,y,color=COLORS[gate],marker=marker,label=gate.capitalize(),lw=1.8,ms=4)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
            ax.set_xticks(BUDGETS)
            ax.set_ylim(bottom=max(0,ax.get_ylim()[0]))
            if not i:
                ax.set_title(label,weight="bold")
            if not j:
                ax.set_ylabel((name.split()[0]+" / " if name else "")+("Dual" if arch=="separate" else "Shared"),weight="bold")
    h = fig.get_figheight()
    fig.suptitle("EXP-03    /    Online risk-aware routing" if scopes[0][0] else "Mean frame-error loss by route",
                 fontsize=17,weight="bold",y=1-.05/h)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,1-.4/h))
    fig.text(.5,.11/h,"Full aggregation budget (%)    •    Shading shows pointwise 95% block intervals    •    Panel scales vary",ha="center")
    fig.tight_layout(rect=(0,.35/h,1,1-.8/h))
    fig.savefig(OUT/filename,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rows = audit()
    plots(rows,[(e,a) for e in SCOPES for a in ARCH],
          [(None,"mean_risk","Mean frame-error loss"),(None,"severe_pct","Errors >20 frames (%)"),
           (None,"r1_pct","Recall@1 (%)")],"budget.png")
    plots(rows,[("",a) for a in ARCH],[(e,"mean_risk",e) for e in SIZES],"routes.png")
