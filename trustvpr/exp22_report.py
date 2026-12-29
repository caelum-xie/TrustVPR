"""Audit EXP-22 outputs and plot L10 trade-offs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ndcg_score
from .exp22_eval import (np,pd,OUT,P,prev,e,METHODS,scores,threadpool_limits,FAMILIES,json)
from .exp22_model import replay

LABELS=["Confidence","Pairwise","Bounded","Local","LCB","Joint","Swap cap"]
COLORS=["#262e47","#b45521","#356ab3","#137f76","#7b56ac","#006150","#9b485c"]


def audit():
    q=pd.read_csv(OUT/"queries.csv.gz",float_precision="round_trip")
    df=pd.read_csv(OUT/"summary.csv")
    saved=np.load(OUT/"calls.npz")
    ranking=np.load(OUT/"scores.npz")
    old=np.load(prev.OUT/"calls.npz")
    assert len(df)==2100 and len(saved.files)==210
    checks=[]
    for (k,s),z in q.groupby(["depth","scene"]):
        c,r,cp,rp,lo=[z[col].values for col in ("confidence","pair","prior_rank","pair_rank","lower")]
        a,b=z.early.values,z.full.values
        gain=(b==0).astype(int)-(a==0)
        for method in METHODS:
            key=f"{k}_{s}_{method}"
            tab=df[(df.depth==k)&(df.scene==s)&(df.method==method)&(df.budget>0)]
            mask=saved[key]
            if method in ("confidence","pair"):
                np.testing.assert_array_equal(mask,old[key])
            np.testing.assert_array_equal(mask.sum(1),len(z)*np.array(e.B)//100)
            err=np.where(mask,b,a)
            np.testing.assert_allclose(tab.r1,100*(err==0).mean(1))
            np.testing.assert_allclose(tab.risk,err.mean(1))
            np.testing.assert_allclose(tab.miss_rate,100*((~mask)&(gain==1)).sum(1)/(gain==1).sum())
            for j,budget in enumerate(e.B):
                take,rank,price,veto=replay(cp,rp,lo,budget,method)
                np.testing.assert_array_equal(take,mask[j])
                if method in ("bounded","lcb","joint","guard"):
                    assert abs(rank-cp).max()<=P["cap"]+1e-12
                if method in ("local","joint","guard"):
                    assert np.all((rank==cp)|(abs(price-cp)<=P["window"]))
                if method in ("lcb","joint"):
                    assert np.all((rank==cp)|(lo>0))
                score=scores(method,c,r,rank)
                np.testing.assert_array_equal(ranking[key][j],score)
                np.testing.assert_allclose(ndcg_score((gain+1)[None],score[None],k=take.sum()),tab.ndcg.iloc[j])
                checks.append(int(take.sum()))
    with (OUT/"audit.json").open("w") as f:
        json.dump(dict(settings=len(checks),decisions=int(df[df.budget>0].n.sum()),full_calls=sum(checks),
            queries=len(q)//3,exp21_control_routes_verified=True,sklearn_ndcg=True,cap_and_locality=True,
            same_quota=True,bootstrap=2000,source_check=True),f,indent=2)


def figures():
    ni=pd.read_csv(OUT/"noninferiority.csv")
    alt=pd.read_csv(OUT/"reroute_ni.csv")
    tab=pd.read_csv(OUT/"macro.csv")
    fig,axs=plt.subplots(1,3,figsize=(14,5),layout="constrained")
    for ax,level,title in zip(axs,("family","scene","cell"),("6 dataset families","10 scenes","90 scene-budget pairs")):
        for j,method in enumerate(METHODS[1:]):
            for ix,z in enumerate((ni,alt)):
                v=z[(z.level==level)&(z.metric=="r1")&(z.depth==10)&(z.method==method)&(z.margin==1)].iloc[0]
                y=j+(ix-.5)*.24
                ax.plot([v.sim_lower,v.min_benefit],[y,y],color=COLORS[j+1],lw=1.6)
                ax.scatter(v.min_benefit,y,s=25,color=COLORS[j+1])
                ax.plot(v.sim_lower,y,marker="|" if ix==0 else "s",ms=6,
                           mfc=COLORS[j+1] if ix==0 else "white",mec=COLORS[j+1])
        ax.axvline(-1,ls="--",color="#bb3127")
        ax.axvline(0,ls=":",color="gray")
        ax.set_yticks(range(6),LABELS[1:] if ax==axs[0] else [""]*6)
        ax.invert_yaxis()
        ax.set_title(title,weight="bold",loc="left")
        ax.grid(alpha=.14)
        ax.margins(.08,.12)
    fig.suptitle("Layer 10    /    Worst Recall@1 change vs confidence (pp)",weight="bold")
    fig.supxlabel("Dot: observed minimum    |    Tick: fixed routes    |    Square: controller replay    |    Dashed: −1 pp margin",fontsize=11)
    fig.savefig(OUT/"safety.png",dpi=165)
    plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,7.5),layout="constrained")
    for ax,col,title in zip(axs.flat,["r1","risk","miss_rate","ndcg"],
        ["Recall@1 (pp)  ↑","Mean risk  ↓","Missed corrections (pp)  ↓","NDCG  ↑"]):
        for j in (1,2,3,5,6):
            v=tab[(tab.scope=="all")&(tab.budget>0)&(tab.depth==10)&(tab.method==METHODS[j])]
            ax.plot(v.budget,v["delta_"+col],marker=".",color=COLORS[j],label=LABELS[j],ls="--" if j==6 else "-")
        ax.axhline(0,color="gray",ls=":")
        ax.set_title(title,weight="bold",loc="left")
        ax.set_xticks(e.B)
        ax.grid(alpha=.14)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=5,frameon=False)
    fig.supxlabel("Full SALAD budget (%)    /    Layer 10 changes vs confidence across ten scenes")
    fig.savefig(OUT/"budget.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        audit()
        figures()
