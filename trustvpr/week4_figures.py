"""Chinese report figures from audited experimental data. Run from repository root."""
import json
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .week4_analysis import (ROOT,FIG,TABLE,EXPS,NAMES,MODEL,BUDGETS,read,save,analyze,
                            nordland,gardens_point,read_image,verify_archive)

NAVY="#162e46"; TEAL="#00796e"; BLUE="#336da5"; ORANGE="#bf541f"; GOLD="#d69c35"; VIOLET="#825397"; GRAY="#516579"
CS=[TEAL,BLUE,ORANGE,VIOLET,GOLD]
POOLS=["Nordland test","Gardens Point external"]
LABEL=["Nordland 独立测试","Gardens Point 外测"]
FEATS=["最大相似度","前两名分差","非邻帧分差","前十均值","前十标准差","前十熵","前十邻帧比例"]
CASES=[
 ("NL2",350,"大分差仍误判","两处轨道上方都有跨线桥。全局检索错开 201 帧，完整聚合可以纠正。"),
 ("NL2",309,"两条路径都错","夏季树木与冬季积雪形成强烈反差。两个候选都落在 560 帧附近。"),
 ("NL1",501,"成功纠正","雪地和草坡都包围着直线轨道。局部聚合把 451 帧改回 501 帧。"),
 ("GP2",55,"未触发回退","夜间走廊右侧有行人，白天参考图中是立柱。首选帧越过容差 1 帧。"),
 ("GP3",173,"两条路径都错","坡道、栏杆和行人同时出现。完整路径从远处误配缩短至偏差 4 帧，仍未命中。"),
 ("GP3",163,"回退引入错误","夜间广场的砖墙和花坛在相邻画面中重复。回退把偏差从 1 帧增至 5 帧。"),
 ("GP3",166,"成功纠正","同一广场的相邻查询。回退把偏差从 5 帧缩小至 2 帧，刚好命中。"),
 ("GP1",72,"重复立面","连续木格栅和玻璃门构成相似走廊。全局检索提前了 6 帧。"),
 ("GP2",187,"明暗与纹理","夜景亮部细节较少。坡道被误配到室内通道，完整聚合只偏离 1 帧。")]
PAGES=[]


def fonts():
    path=Path(os.environ.get("TRUSTVPR_FONT","C:/Windows/Fonts/msyh.ttc"))
    if path.exists():
        fm.fontManager.addfont(str(path))
        name=fm.FontProperties(fname=path).get_name()
    else:
        name="Noto Sans CJK SC"
    plt.rcParams.update({"font.family":name,"font.size":11,"text.color":NAVY,"axes.labelcolor":GRAY,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.unicode_minus":False,
                         "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
                         "axes.spines.bottom":False,"axes.titleweight":"bold","axes.titlecolor":NAVY,
                         "axes.titlelocation":"left","xtick.major.size":0,"ytick.major.size":0,
                         "pdf.fonttype":42,"pdf.compression":8,"svg.fonttype":"path"})


def page(title,sub,footer):
    fig=plt.figure(figsize=(13.6,7.65),facecolor="white")
    fig.text(.045,.938,"TRUSTVPR    /    实验图集                                         "+f"{len(PAGES)+1:02d}   /   10",
             color=TEAL,fontsize=11,weight="bold")
    fig.text(.045,.86,title,weight="bold",fontsize=21)
    fig.text(.045,.803,sub,color=GRAY,fontsize=11.3)
    fig.text(.045,.038,footer,color=GRAY,fontsize=9.5)
    PAGES.append((title,sub))
    return fig


def done(fig,slug,pdf):
    stem=f"{len(PAGES):02d}_{slug}"
    PAGES[-1]=(*PAGES[-1],stem)
    fig.savefig(FIG/(stem+".png"),dpi=180)
    fig.savefig(FIG/(stem+".svg"))
    pdf.savefig(fig,dpi=180)
    plt.close(fig)


def pair(fig,bottom=.19,top=.69):
    axs=[fig.add_axes([.08+.49*i,bottom,.385,top-bottom]) for i in range(2)]
    for ax,l in zip(axs,LABEL):
        ax.set_title(l,pad=12)
        ax.grid(axis="y",color="#e2e9ee")
        ax.set_axisbelow(True)
    return axs


def heat(ax,z,cols,labels,fmt,vmin,vmax):
    cm=LinearSegmentedColormap.from_list("scale",["#f2f6f9","#c3e6e1","#52b2a8","#0d746e","#12354d"])
    ax.imshow(z,aspect="auto",vmin=vmin,vmax=vmax,cmap=cm)
    ax.set_xticks(range(len(cols)),cols)
    ax.set_yticks(range(len(labels)),labels)
    ax.xaxis.tick_top()
    ax.tick_params(pad=9)
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,format(v,fmt),ha="center",va="center",fontsize=13,weight="bold" if v==max(z[i]) else "normal",
                color="white" if (v-vmin)/(vmax-vmin)>.6 else NAVY)
    for i in np.arange(.5,len(z),1): ax.axhline(i,color="white",lw=2)
    for i in np.arange(.5,len(cols),1): ax.axvline(i,color="white",lw=2)


def baselines(pdf):
    base=[]
    for e in EXPS:
        for m in ("pixel","hog","resnet18","dinov2","salad"):
            path=Path("results")/(e.lower()+"_"+m+("_test" if e.startswith("NL") else ""))
            vals=json.loads((path/"metrics.json").read_text(encoding="utf-8"))["recall"]
            raw=read(path/"per_query.csv")
            assert len(raw)==(340 if e.startswith("NL") else 200)
            for k in (1,5,10):
                assert np.isclose(sum(int(r[f"hit_at_{k}"]) for r in raw)/len(raw),vals[f"Recall@{k}"])
            base.append(dict(experiment=e,model=m,queries=len(raw),**vals))
    save("baselines",base)
    fig=page("五种单模型在相同帧容差下的检索表现","Recall@1（%）  /  每行一个场景，颜色越深表示命中率越高。最高值以粗体标出。",
             "数据来自独立测试与外测的逐查询记录。正确匹配允许 ±2 帧；Nordland 各 340 帧，Gardens Point 各 200 帧。")
    z=np.array([r["Recall@1"]*100 for r in base]).reshape(5,5)
    heat(fig.add_axes([.21,.145,.74,.55]),z,["Pixel","HOG","ResNet18","DINOv2-S","SALAD"],
         ["NL1   夏库 / 冬查","NL2   冬库 / 夏查","GP1   视角","GP2   光照","GP3   视角 + 光照"],".1f",0,100)
    done(fig,"baselines",pdf)
    au=read(Path("results/confidence/dinov2/auroc.csv"))
    curves=read(Path("results/confidence/dinov2/risk_coverage.csv"))
    save("confidence",au)
    fig=page("正确性置信度在跨场景迁移时出现反转","冻结 DINOv2-S  /  旧版正确性分类器在三个 GP 场景的 AUROC 均低于 0.5。右图越低越好。",
             "AUROC 衡量正确帧排在错误帧之前的能力。风险为保留查询中的错误比例。本页展示早期置信度实验，区别于共享骨干的纠错净收益。")
    z=np.array([float(r["auroc"]) for r in au]).reshape(5,3)
    heat(fig.add_axes([.10,.19,.38,.49]),z,["最大相似度","分差","逻辑回归"],EXPS,".3f",.35,.8)
    ax=fig.add_axes([.58,.19,.37,.49])
    ax.set_title("GP3  /  风险与覆盖率",pad=15)
    for k,l,c in zip(("max_similarity","top1_top2_margin","logistic_regression"),("最大相似度","分差","逻辑回归"),CS):
        r=[v for v in curves if v["experiment"]=="GP3" and v["method"]==k]
        ax.step([100*float(a["coverage"]) for a in r],[100*float(a["risk"]) for a in r],where="pre",label=l,color=c,lw=2)
    ax.set(xlabel="覆盖率（%）",ylabel="错误风险（%）",xlim=(0,100),ylim=(0,102))
    ax.grid(alpha=.2);ax.legend(frameon=False,loc="upper right")
    done(fig,"confidence",pdf)


def experiments(pdf):
    rows=read(Path("results/ablation/summary.csv"))
    contrasts=read(Path("results/ablation/contrasts.csv"))
    save("experiment_summary",rows)
    save("ablation_contrasts",contrasts)
    def subset(e,arch="shared",gate="gain",ctl="online"):
        return [r for r in rows if r["experiment"]==e and r["architecture"]==arch
                and r["gate"]==gate and r["control"]==ctl]
    fig=page("固定阈值的调用偏差随场景变化","共享骨干 + 净收益门控  /  同样设为 50%，固定阈值在两组数据上分别调用 42.21% 和 60.33%。",
             "在线策略按已知长度的整段序列结算。20%、50%、80% 为 T4 实测，其余为按帧序回放。虚线表示实际调用率等于目标。")
    for ax,e in zip(pair(fig),POOLS):
        for ctl,l,c,style in [("fixed","固定阈值",ORANGE,"o-"),("online","在线配额",TEAL,"s--")]:
            s=subset(e,ctl=ctl)
            ax.plot([int(r["budget_pct"]) for r in s],[float(r["actual_rate"])*100 for r in s],style,label=l,c=c,lw=2)
        ax.set(xlabel="目标聚合比例（%）",ylabel="实际聚合比例（%）",xlim=(5,95),ylim=(0,100),xticks=range(10,100,10))
        ax.legend(frameon=False)
    done(fig,"budget",pdf)
    fig=page("共享骨干降低了回退时的重复计算","同一台 T4  /  方形与圆形旁的数字表示目标聚合比例。越靠左上，延迟越低、召回率越高。",
             "每帧随机交错测试，单请求延迟包含解码、检索和路由，排除建库、排队和预热。灰色虚线连接图中非支配点。")
    for ax,e in zip(pair(fig),POOLS):
        pts=[]
        for p,l,c,m in [("shared","共享骨干",TEAL,"s"),("separate","双骨干",BLUE,"o"),("salad","完整 SALAD",ORANGE,"D")]:
            group=([r for r in subset(e,p) if r["source"]=="T4"] if p!="salad" else subset(e,p,"none","none"))
            for i,r in enumerate(group):
                x,y=float(r["mean_ms"]),float(r["recall_at_1"])*100
                pts.append((x,y))
                ax.scatter(x,y,facecolor="none" if p=="salad" else c,edgecolor=c,marker=m,s=125 if p=="salad" else 55,label=l if i==0 else None,zorder=4)
                if p!="salad":
                    ax.annotate(r["budget_pct"]+"%",(x,y),xytext=(7,-7 if i==2 else 4),textcoords="offset points",c=c,fontsize=10)
        front=[(a,b) for a,b in sorted(pts) if not any(x<=a and y>=b and (x,y)!=(a,b) for x,y in pts)]
        ax.plot(*zip(*front),ls="--",color=GRAY,alpha=.8)
        ax.set(xlabel="平均延迟（ms / 查询）",ylabel="Recall@1（%）",ylim=(48,104) if e==POOLS[0] else (71,96))
        ax.margins(x=.16)
        ax.legend(loc="lower right",frameon=False)
    done(fig,"pareto",pdf)
    fig=page("复用节省时间，门控收益取决于架构","左图保持预测不变，只比较是否重算 ViT-B。右图在相同在线配额下比较净收益与分差门控。",
             "左图竖线为单会话配对 95% 分块区间。右图为九档预算的等权平均，其中六档来自逐帧回放。一个百分点记为 1 pp。")
    a,b=pair(fig)
    a.set_title("复用局部特征节省的时间",pad=12)
    b.set_title("净收益门控的平均 Recall@1 增量",pad=12)
    for j,e in enumerate(POOLS):
        g=[r for r in contrasts if r["experiment"]==e and r["removed"]=="reuse"]
        x=np.arange(3)+(j-.5)*.34
        a.bar(x,[-float(r["mean_ms"]) for r in g],.31,color=CS[j],label=LABEL[j])
        a.vlines(x,[-float(r["mean_ms_hi95"]) for r in g],[-float(r["mean_ms_lo95"]) for r in g],color=NAVY,lw=2)
        y=[np.mean([(float(u["recall_at_1"])-float(v["recall_at_1"]))*100
                   for u,v in zip(subset(e,p),subset(e,p,"margin"),strict=True)]) for p in ("separate","shared")]
        bars=b.bar(np.arange(2)+(j-.5)*.34,y,.31,color=CS[j],label=LABEL[j])
        b.bar_label(bars,fmt="%.2f",padding=4)
    a.set(xticks=range(3),xticklabels=["20%","50%","80%"],ylabel="平均节省（ms）",xlabel="完整聚合比例",ylim=(0,9.5))
    b.set(xticks=range(2),xticklabels=["双骨干","共享骨干"],ylim=(0,3.3),ylabel="净收益减分差（pp）")
    a.legend(frameon=False,loc="upper left");b.legend(frameon=False,loc="upper right")
    done(fig,"ablation",pdf)


def failures(pdf,detail,counts):
    fig=page("50% 配额下，131 个错误中有 88 个可由回退纠正","用同帧完整 SALAD 作对照。GP3 占 50 个错误，其中 19 个即使触发回退也无法纠正。",
             "“两条路径都错”包括实际未回退且完整 SALAD 也错的查询。右图只改变判定容差，不重新检索，正式指标仍为 ±2 帧。")
    a,b=pair(fig)
    a.set_title("错误来源  /  查询数",pad=14)
    b.set_title("帧容差对命中率的影响",pad=14)
    g=[r for r in counts if r["budget_pct"]==50]
    left=np.zeros(5)
    for key,c in zip(("missed","both","harm"),(BLUE,ORANGE,VIOLET)):
        y=np.array([r[key] for r in g])
        a.barh(EXPS,y,left=left,color=c,label=NAMES[key],height=.6)
        for i,t in enumerate(y):
            if t>=4: a.text(left[i]+t/2,i,str(t),ha="center",va="center",color="white",fontsize=10)
        left+=y
    for i,t in enumerate(left): a.text(t+1,i,str(int(t)),va="center",weight="bold")
    a.set_xlim(0,55);a.invert_yaxis();a.grid(False)
    a.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.07),fontsize=9,columnspacing=.9,handlelength=1)
    tolerances=[]
    for j,prefix in enumerate(("NL","GP")):
        data=[r for r in detail if r["experiment"].startswith(prefix)]
        vals=[]
        for k in range(6):
            hits=sum(r["error_frames"]<=k for r in data)
            vals.append(hits/len(data)*100)
            tolerances.append(dict(dataset=POOLS[j],tolerance=k,queries=len(data),hits=hits,recall=hits/len(data)))
        b.plot(range(6),vals,marker="o",lw=2.4,c=CS[j],label=LABEL[j])
        b.text(2.1,vals[2]-5,f"{vals[2]:.2f}%",color=CS[j])
    b.axvline(2,ls="--",color=GRAY,lw=1)
    b.set(xlabel="允许绝对帧差",ylabel="Recall@1（%）",ylim=(20,102))
    b.legend(frameon=False,loc="lower right")
    save("tolerance",tolerances)
    done(fig,"failures",pdf)
    fig=page("GP3 连续帧中，门控如何决定是否回退","50% 配额  /  实际净收益得分高于动态阈值时调用完整聚合。图中展示相邻两次回退带来的相反结果。",
             "上图采用在线实测分数；下图为各路径的绝对帧差。完整 SALAD 对照含未执行回退时的独立预测。")
    g=[r for r in detail if r["experiment"]=="GP3" and 150<=r["query_frame"]<=175]
    x=[r["query_frame"] for r in g]
    a=fig.add_axes([.09,.47,.85,.245]);b=fig.add_axes([.09,.15,.85,.217])
    a.plot(x,[r["gain"] for r in g],marker="o",color=TEAL,label="预计净收益")
    a.plot(x,[r["cut"] for r in g],ls="--",color=GRAY,label="动态阈值")
    for ax in (a,b):
        ax.axvspan(162.55,163.45,color=ORANGE,alpha=.14);ax.axvspan(165.55,166.45,color=TEAL,alpha=.15)
        ax.grid(axis="y",alpha=.22);ax.set_xlim(149.4,175.6)
    a.set_ylim(-.04,1.01)
    for i,t,c in [(163,"163  改错",ORANGE),(166,"166  纠正",TEAL)]: a.text(i,.91,t,ha="center",color=c,weight="bold")
    a.set_xticks([]);a.set_ylabel("净收益分数")
    for k,offset,c,l in [("first_frame",-.19,BLUE,"全局检索"),("salad_frame",.19,ORANGE,"完整 SALAD")]:
        b.bar(np.array(x)+offset,[abs(r[k]-r["query_frame"]) for r in g],width=.36,color=c,label=l)
    b.axhline(2,ls=":",c=NAVY);b.set_yscale("symlog",linthresh=3)
    b.set_yticks([0,2,5,20,100],["0","2","5","20","100"]);b.set_xticks(x);b.tick_params(axis="x",labelsize=9)
    b.set_ylabel("绝对帧差");b.set_xlabel("查询帧号  /  纵轴在 3 帧以上采用对数刻度")
    a.legend(ncol=2,loc="upper left",frameon=False,fontsize=9)
    b.legend(ncol=2,loc="upper center",frameon=False,fontsize=9)
    done(fig,"routing",pdf)
    fig=page("同样的回退决策，为什么结果不同？","GP3 相邻案例  /  两帧得分均超过阈值。相似的邻帧分布抬高了净收益预测，但实际纠错结果不同。",
             "贡献值基于缓存特征，枚举七个特征的全部 128 个子集，以训练均值为参考。正值推动回退，负值抑制回退。")
    for ax,i in zip(pair(fig,bottom=.205,top=.655),[163,166]):
        r=next(r for r in g if r["query_frame"]==i)
        assert r["explain_ok"]
        ax.set_title(f'{i} 帧   /   {NAMES[r["category"]]}     得分 {r["gain"]:.3f}  ·  阈值 {r["cut"]:.3f}',fontsize=11,pad=16)
        vals=[r["phi_"+k] for k in MODEL["features"]]
        bars=ax.barh(FEATS,vals,color=[TEAL if v>=0 else ORANGE for v in vals],height=.62)
        ax.bar_label(bars,fmt="%+.3f",padding=4,fontsize=9)
        ax.set_position([.115 if i==163 else .605,.205,.345,.45])
        ax.set_xlim(-.04,.415);ax.axvline(0,c=GRAY,lw=1);ax.invert_yaxis()
        ax.set_xlabel(f'参考分 {r["baseline_gain"]:.3f} + 各项贡献 = 缓存重算分 {r["cached_gain"]:.3f}')
        ax.grid(False)
    done(fig,"explanation",pdf)


def case_pages(pdf,detail):
    manifest=[]
    for start,title in [(0,"跨季节铁路  /  重复轨道与跨线桥"),(3,"校园夜景  /  走廊、坡道与广场")]:
        fig=page(title,"左侧是查询图。后三列来自同一参考序列，分别对应标注、全局检索和完整聚合。",
                 "图片来自原始数据集。未回退时，末列仅表示同帧完整 SALAD 的对照结果。图像线索属于人工观察，不能证明模型的因果机制。")
        ds=nordland if start==0 else gardens_point
        with ZipFile(ds.DEFAULT_ARCHIVE) as z:
            for idx,(e,i,title,note) in enumerate(CASES[start:start+3]):
                r=next(r for r in detail if r["experiment"]==e and r["query_frame"]==i)
                a,b=ds.read_sequences(z,e)
                y=.559-.226*idx
                fig.text(.045,y+.157,f'{e}  ·  {i}    {title}',weight="bold",fontsize=11)
                fig.text(.265,y+.157,note,fontsize=10,color=GRAY)
                for j,(seq,k,label) in enumerate([(b,"query_frame","查询"),(a,"query_frame","参考"),(a,"first_frame","全局"),(a,"salad_frame","完整")]):
                    frame=next(f for f in seq if f.number==r[k])
                    x=.045+j*.23
                    ax=fig.add_axes([x,y-.018,.152,.158])
                    ax.imshow(read_image(z,frame));ax.set_axis_off()
                    c=NAVY if j<2 else (TEAL if abs(i-r[k])<=2 else ORANGE)
                    fig.text(x+.155,y+.075,label,color=GRAY,fontsize=9)
                    fig.text(x+.155,y+.035,str(r[k]),color=c,fontsize=13,weight="bold")
                    if j>=2: fig.text(x+.155,y+.002,"命中" if abs(i-r[k])<=2 else "未中",color=c,fontsize=9)
                fig.text(.798,y+.157,("已回退" if r["called"] else "未回退")+f'   /   最终偏差 {r["error_frames"]} 帧',fontsize=8,color=GRAY)
        done(fig,"cases_nl" if start==0 else "cases_gp",pdf)
    for e,i,title,note in CASES:
        r=next(r for r in detail if r["experiment"]==e and r["query_frame"]==i)
        manifest.append(dict(title=title,observation=note,**r))
    save("cases",manifest)


def main():
    fonts()
    PAGES.clear()
    detail,counts=analyze()
    with PdfPages(ROOT/"TrustVPR_figures.pdf") as pdf:
        baselines(pdf)
        experiments(pdf)
        failures(pdf,detail,counts)
        case_pages(pdf,detail)
    save("figure_index",[dict(number=i,title=t,caption=s,filename=k) for i,(t,s,k) in enumerate(PAGES,1)])
    print("Figures",len(PAGES),"excluded explanations",sum(1-r["explain_ok"] for r in detail))


if __name__=="__main__":
    main()
