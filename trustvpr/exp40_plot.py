"""Observed frontiers and fixed-budget comparisons."""
from .exp40 import OUT,NEW,SCENES,plt,pd,np

COLORS = {"K10":"#969eab","stop5":"#7253b7","stop3":"#ce742b","balanced5":"#008578","SALAD":"#232839"}


def frontiers(d,scopes,name):
    fig,axes = plt.subplots(2,len(scopes),figsize=(4.2*len(scopes),7.5),layout="constrained")
    for col,s in enumerate(scopes):
        g = d[d.scope==s]
        for i,m in enumerate(["r1","risk"]):
            ax = axes[i,col]
            f = g[g["front_"+m]].sort_values("total_ms")
            ax.step(f.total_ms,f[m],where="post",color="#374151",lw=1.2)
            for p,color in COLORS.items():
                t = g[g.policy==p]
                ax.scatter(t.total_ms,t[m],color=color,label=p,alpha=.86,s=29)
            if not col:ax.set_ylabel("Mean risk" if i else "Recall@1 (%)")
            if i:ax.set_xlabel("Mean CPU latency (ms)")
            else:ax.set_title(s,weight="bold")
            ax.grid(alpha=.16)
            ax.ticklabel_format(style="plain",useOffset=False)
    h,l = axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncol=5)
    fig.suptitle("EXP-40    |    Observed Pareto frontiers    •    Stage replay, identical routing",fontsize=15)
    fig.savefig(OUT/name,dpi=155)
    plt.close(fig)


def main():
    df = pd.read_csv(OUT/"summary.csv")
    frontiers(df,("dev3","new7","strict5","macro10"),"pareto.png")
    for i in range(2):
        frontiers(df,SCENES[i*5:i*5+5],f"scenes_{i+1}.png")
    fig,axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,m,title in zip(axes,("saved_pct","delta_pp"),("Latency saved (%)","Recall@1 change (pp)")):
        for s,color in zip(("dev3","new7","strict5","macro10"),("#9a60be","#007f73","#ca6529","#4168a2")):
            a = df[(df.policy=="balanced5")&(df.scope==s)&(df.budget<100)]
            ax.plot(a.budget,a[m],label=s,color=color,marker="o",ms=4)
            if s=="new7":ax.fill_between(a.budget,a[m+"_lo"],a[m+"_hi"],color=color,alpha=.16)
        ax.set_title(title)
        ax.set_xlabel("Target call budget (%)")
        ax.grid(alpha=.2)
        ax.axhline(0,color="#36393d",lw=1)
    axes[0].legend()
    fig.suptitle("balanced5 vs stop5   |   Shading shows paired 95% intervals for new7")
    fig.savefig(OUT/"paired.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
