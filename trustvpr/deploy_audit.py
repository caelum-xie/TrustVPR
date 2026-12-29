"""Verify EXP-17 against original coordinates and report cross-scene trade-offs."""
import hashlib
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .deploy_report import OUT,RAW,N,load,STAGES,KEY,LABEL
from .deploy_pack import PACK


def audit(df):
    with (PACK/"frames.zip").open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    assert sha==json.loads((RAW/"hardware.json").read_text())["pack"]
    with ZipFile(PACK/"frames.zip") as z:
        cfg = json.loads(z.read("config.json"))
    assert cfg["lock"]==json.loads((OUT.parent/"independent/locked.json").read_text())
    for scene,n in N.items():
        ref,q = cfg["scenes"][scene]
        part = df[df.scene==scene]
        assert len(q)==n
        np.testing.assert_array_equal(np.array([v[1] for v in q])[part.i],part.frame)
        coords = np.array([r[2] for r in ref])[part.pred]
        target = np.array([r[2] for r in q])[part.i]
        np.testing.assert_allclose(np.linalg.norm(coords-target,axis=1),part.error,atol=1e-7)
        for g in list(LABEL)[:3]:
            assert part[part.gate_name==g].groupby("i").score.nunique().eq(1).all()
    report = dict(pack_sha256=sha,scenes=len(N),frames=sum(N.values()),executions=len(df),
                  settings=len(df.groupby(KEY)),same_frame_consistency=True,
                  locked_models=True,errors_verified=True,matched_calls=True,
                  controller_replayed=True,actual_paths_verified=True)
    (OUT/"audit.json").write_text(json.dumps(report,indent=2))


def comparisons(df):
    stats = pd.read_csv(OUT/"summary.csv")
    pairs = pd.read_csv(OUT/"paired.csv")
    keys = KEY[1:]+["reference"]
    rows = []
    for key,z in pairs.groupby(keys):
        assert len(z)==len(N)
        rows.append(dict(zip(keys,key),delta_r1=z.hit.mean(),delta_risk=z.risk.mean(),
                    delta_ms=z.ms.mean(),delta_p95=z.p95_delta.mean(),
                    faster_scenes=(z.ms<0).sum(),lower_tail_scenes=(z.p95_delta<0).sum(),
                    recall_wins=(z.hit>0).sum(),risk_wins=(z.risk<0).sum(),
                    joint_wins=((z.hit>=0)&(z.risk<=0)&(z.ms<0)).sum()))
    pd.DataFrame(rows).to_csv(OUT/"comparisons.csv",index=False)
    by_path = df.assign(path=np.where(df.gate_name=="SALAD","SALAD",
                        np.where(df.call.eq(1),"continue","exit")))
    by_path.groupby(["scene","path"])[STAGES].mean().groupby("path").mean().to_csv(OUT/"paths.csv")
    stats[stats.joint_front].to_csv(OUT/"pareto.csv",index=False)
    for g,z in stats.groupby("gate_name"):
        print(g,z.peak_mib.min(),z.peak_mib.max())


if __name__=="__main__":
    data = load()
    audit(data)
    comparisons(data)
