"""Visual audits of original image pairs and actual LightGlue/RANSAC evidence."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

import pandas as pd
import numpy as np
from .exp41_evidence import CACHE,OUT,inliers,Images,decode_image

TITLES=dict(few_points="Too few detected keypoints",few_matches="Too few matches",
            few_inliers="Insufficient geometric support",score_and_margin="Score and replacement margin",
            global_reversal="Global score reverses the inlier ranking",competition="Eligible positive loses the joint ranking",
            veto_only="Replacement veto")
BLUE="#124d79"
GREEN="#008575"
RED="#b44c31"


def pair(ax,images,record,xy,color,label):
    idx=inliers(xy)
    ax.axis("off")
    ax.set_xlim(0,2.04)
    ax.set_ylim(0,1)
    for j,key in enumerate([record.query_file,record.ref_file]):
        im=decode_image(images.read(key))
        w,h=im.size
        sw,sh=[max(8,8*round(v*640/max(w,h)/8)) for v in (w,h)]
        ax.imshow(im,extent=(1.04*j,1.04*j+1,0,1),aspect="auto")
        xy[:,2*j]=1.04*j+(xy[:,2*j]+.5)/sw
        xy[:,2*j+1]=1-(xy[:,2*j+1]+.5)/sh
    ax.set_box_aspect(sh/(2.04*sw))
    for flag,col in [(False,"#ff9c60"),(True,"#38ffce")]:
        ids=np.where(idx==flag)[0]
        if not len(ids):continue
        for n in ids[np.linspace(0,len(ids)-1,min(16,len(ids)),dtype=int)]:
            x,y,u,v=xy[n]
            ax.plot([x,u],[y,v],color=col,lw=.75,alpha=.76,marker="o",ms=2)
    ax.set_title(f"{label}    •    SALAD #{record['rank']}    /    {record.matches} matches    /    {record.F} inliers    /    cosine {record.cosine:.3f}",loc="left",color=color,weight="bold",size=11)


def case(images,d,z,path):
    fig=plt.figure(figsize=(13.5,8.5),layout="constrained")
    grid=fig.add_gridspec(2,2,width_ratios=[2.1,1])
    with np.load(CACHE/f"{d.scene}_{d.i}.npz") as raw:
        for pos,(rank,col,label) in enumerate([(d.winner,RED,"Wrong score winner"),(d.positive_rank,GREEN,"Best positive by score")]):
            record=z[z["rank"]==rank].iloc[0]
            pair(fig.add_subplot(grid[pos,0]),images,record,raw[str(rank)].copy(),col,label)
    for n,(metric,title) in enumerate([("F","F inliers"),("joint","Joint score")]):
        ax=fig.add_subplot(grid[n,1])
        colors=[GREEN if r.positive else RED if r.rank==d.winner else "#a9bbcd" for r in z.itertuples()]
        ax.barh(z["rank"],z[metric],color=colors)
        ax.set_yticks(range(1,11))
        ax.invert_yaxis()
        ax.set_xlabel(title)
        ax.set_ylabel("SALAD rank")
        if n==0:
            ax.axvline(d.required,ls="--",color="#142a41",lw=1.4,label=f"Replacement threshold: {d.required}")
            ax.legend(fontsize=8,loc="lower right")
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"{d.scene}  /  query {d.i}     {TITLES[d.failure]}     •     final rank {d.output}",size=16,weight="bold")
    fig.supxlabel("Left: query and reference, up to 16 links per group (mint = F inlier, orange = rejected).     Right: green = positive, rust = wrong score winner.",size=10)
    fig.savefig(path,dpi=146)
    plt.close(fig)


def overview():
    t=pd.read_csv(OUT/"types.csv")
    t=t[t.scope=="macro10"]
    a=pd.read_csv(OUT/"summary.csv")
    a=a[a.scope=="macro10"].set_index("method")
    names={"oracle_gate":"Replacement only","oracle_menu":"Existing rule menu","oracle_score":"Score only",
           "oracle_geometry":"Promote raw matches","oracle_score_relax_margin":"Score + relax margin",
           "oracle_geometry_score":"Promote + score","oracle_matching":"Ideal correspondences","oracle_top10":"Top-10 ceiling"}
    fig,axes=plt.subplots(1,2,figsize=(14,5.6),layout="constrained")
    for ax,labels,v,lo,hi,col,title in [
            (axes[0],t.failure.map(TITLES),t["count"],t.count_lo,t.count_hi,BLUE,"First observed barrier"),
            (axes[1],list(names.values()),*[a.loc[list(names),k] for k in ["rescued","rescued_lo","rescued_hi"]],GREEN,"Recoverable with label access")]:
        y=np.arange(len(labels))
        ax.barh(y,v,color=col,height=.56)
        ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt="none",ecolor="#202b38",capsize=3)
        for i,(num,h) in enumerate(zip(v,hi)):
            ax.text(h+2,i,str(int(num)),va="center",weight="bold")
        ax.set_xlim(0,max(hi)*1.17)
        ax.set_yticks(y,labels)
        ax.invert_yaxis()
        ax.set_title(title,loc="left",weight="bold")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_xlabel("Queries")
    fig.suptitle("EXP-41    |    87 reachable errors after full local reranking",fontsize=16)
    fig.supxlabel("Paired 95% block intervals. Resampled failure counts vary. Oracle interventions overlap and must not be added.",size=10)
    fig.savefig(OUT/"diagnosis.png",dpi=155)
    plt.close(fig)


def main():
    overview()
    d=pd.read_csv(OUT/"failures.csv")
    p=pd.read_csv(OUT/"failed_pairs.csv")
    images=Images()
    examples=[]
    for kind,g in d.groupby("failure"):
        median=g.joint_deficit.median()
        examples.append(g.iloc[(g.joint_deficit-median).abs().argmin()])
    for s in ["GP3","KITTI","Corridor"]:
        if s not in [r.scene for r in examples]:
            g=d[d.scene==s]
            examples.append(g.iloc[(g.joint_deficit-g.joint_deficit.median()).abs().argmin()])
    folder=OUT/"cases"
    folder.mkdir(exist_ok=True)
    for r in examples:
        name=f"{r.scene}_{r.i}.png"
        case(images,r,p[(p.scene==r.scene)&(p.i==r.i)],folder/name)
    pd.DataFrame(examples).to_csv(OUT/"examples.csv",index=False)


if __name__=="__main__":
    main()
