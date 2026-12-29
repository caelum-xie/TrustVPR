"""Reconstruct Top-1 errors independently from file names and manifest positions."""
from .exp36_report import pd,np,OUT,CACHE,SOURCE,json
from zipfile import ZipFile


def check(pairs,log):
    with ZipFile("data/deploy17/frames.zip") as f:
        scenes=json.loads(f.read("config.json"))["scenes"]
    result=[]
    for s,z in pairs.groupby("scene"):
        if s=="KITTI":
            a=pd.read_csv("results/exp20/manifest.csv")
            pos={f"{v.frame:06d}.png":[v.x,v.z] for v in a.itertuples()}
            assert set(z.query_file).isdisjoint(z.ref_file)
            assert set(z.query_file)=={f"{v:06d}.png" for v in a[a["query"]].frame}
        elif s=="Tokyo":
            a=pd.read_csv("results/exp21/manifest.csv")
            pos={v.file:[v.x,v.y] for v in a.itertuples()}
        else:
            pos={v[0]:v[2] for side in scenes[s] for v in side}
        def risk(q,r):
            dist=np.linalg.norm(np.stack(q.map(pos))-np.stack(r.map(pos)),axis=1)
            levels=[25,50,200] if len(pos[q.iat[0]])==2 else [2,5,20]
            return dist,np.array([0,1,3,10])[np.searchsorted(levels,dist)]
        dist,truth=risk(z.query_file,z.ref_file)
        np.testing.assert_allclose(dist,z.distance,atol=1e-7)
        np.testing.assert_array_equal(truth,z.risk)
        v=log[log.scene==s]
        _,selected=risk(v.query_file,v.chosen_file)
        np.testing.assert_array_equal(selected,v.risk)
        g=v[(v.k==5)&(v.method=="SALAD")]
        live=z.merge(g[["i","live_top1"]],on="i")
        live=live[live.ref_index==live.live_top1].sort_values("i")
        assert len(live)==len(g)
        np.testing.assert_array_equal(live.positive,g.hit)
        result.append(dict(scene=s,pairs=len(z),evaluations=len(v),changed_top1=int((~g.live_same_top1).sum()),changed_hit=0))
    return pd.DataFrame(result)


if __name__=="__main__":
    check(pd.read_csv(OUT/"pairs.csv"),pd.read_csv(OUT/"queries.csv")).to_csv(OUT/"validation.csv",index=False)
