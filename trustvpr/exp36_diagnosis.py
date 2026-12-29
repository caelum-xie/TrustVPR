"""Attribute reachable misses to support thresholds, score margin and competition."""
from .exp36_report import OUT,METHODS,pd,np,SCENES


def diagnose(df,log):
    report=[]
    for s in SCENES:
        rows=df[df.scene==s].sort_values(["i","rank"])
        ok=rows.positive.to_numpy().reshape(-1,10)
        for k in [5,10]:
            valid=ok[:,:k]
            missed=(~ok[:,0])&valid.any(1)
            for method,col in METHODS.items():
                if col is None:continue
                score=rows[col].to_numpy().reshape(-1,10)[:,:k]
                positive=np.where(valid,score,-1).max(1)
                top=score[:,0]
                low=positive<8
                margin=positive-top<3
                winner=valid[np.arange(len(valid)),score.argmax(1)]
                partition=np.select([low,margin,~winner],["low","margin","competition"],default="correct")
                q=log[(log.scene==s)&(log.k==k)&(log.method==method)].sort_values("i")
                np.testing.assert_array_equal(q.corrected,missed&(partition=="correct"))
                assert len(q)==len(valid)
                report.append(dict(scene=s,k=k,method=method,reachable=missed.sum(),
                    below_8=(missed&low).sum(),insufficient_margin=(missed&~low&margin).sum(),
                    lost_competition=(missed&(partition=="competition")).sum(),
                    corrected=q.corrected.sum(),harmed=q.harmed.sum(),changed=(q.chosen_rank>1).sum(),
                    wrong_to_wrong=((q.chosen_rank>1)&(q.base_risk>0)&(q.risk>0)).sum(),
                    severe_fixed=((q.base_risk==10)&(q.risk<10)).sum(),
                    new_severe=((q.base_risk<10)&(q.risk==10)).sum()))
    return pd.DataFrame(report)


if __name__=="__main__":
    diagnose(pd.read_csv(OUT/"pairs.csv"),pd.read_csv(OUT/"queries.csv")).to_csv(OUT/"diagnosis.csv",index=False)
