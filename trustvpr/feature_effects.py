"""Balanced feature effects and online coverage of prior offline misses."""
from .feature_figures import OUT, SETS, ARCH, TARGET, CONFIGS, MODELS, read, save, key
import matplotlib.pyplot as plt
import numpy as np


def main():
    rows = read("online_counts")
    lookup = {(r["experiment"],*key(r),r["config"],int(r["budget_pct"])):r for r in rows}
    effects = []
    for name in SETS:
        for arch in ARCH:
            for target in TARGET:
                for feature in "ABC":
                    with_feature = [c for c in CONFIGS if feature in c]
                    pairs = [(c,c.replace(feature,"") or "F0") for c in with_feature]
                    def contrast(field,m,b):
                        def metric(c):
                            row = lookup[name,arch,target,m,c,b]
                            return int(row[field])/int(row["queries"])
                        return np.mean([metric(on)-metric(off) for on,off in pairs])
                    for m in (*MODELS,"model_mean"):
                        methods = MODELS if m=="model_mean" else (m,)
                        values = {k: w*np.mean([contrast(f,model,b) for model in methods for b in range(10,100,10)])
                                  for f,k,w in [("hits","r1_pp",100),("risk","loss",1),("severe","severe_pp",100)]}
                        effects.append(dict(experiment=name,architecture=arch,target=target,model=m,
                                            feature=feature,**values))
    save("main_effects",effects)
    fig,axes = plt.subplots(2,3,figsize=(14,7))
    for i,e in enumerate(SETS):
        for j,m in enumerate(MODELS):
            ax = axes[i,j]
            part = [r for r in rows if r["experiment"]==e and key(r)==("shared","gain",m)]
            for k,conf,label,col in [("common","F0","Missed by all six","#c5cdd1"),
                                    ("selected_common","F0","Picked online: F0","#ad5328"),
                                    ("selected_common","ABC","Picked online: ABC","#006b71")]:
                v = [int(r[k]) for r in part if r["config"]==conf]
                if k=="common":
                    ax.bar(range(10,100,10),v,width=6,label=label,color=col)
                else:
                    ax.plot(range(10,100,10),v,"o-",lw=2,label=label,color=col,ms=4)
            ax.set_xticks(range(10,100,10))
            ax.spines[["right","top"]].set_visible(False)
            if not i:
                ax.set_title(["Logistic","Gradient boosting","Small MLP"][j],weight="bold")
            if not j:
                ax.set_ylabel(e+"  /  queries")
    fig.suptitle("How many previous misses does the online gate pick up?",fontsize=17,weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.92),
               ncol=3,frameon=False)
    fig.text(.5,.018,"Shared backbone, gain target. The missed set is defined by six offline EXP-04 rankings at each budget (%).",ha="center")
    fig.tight_layout(rect=(0,.05,1,.855))
    fig.savefig(OUT/"recovery.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
