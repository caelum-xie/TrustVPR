"""Validate each official member and export the independent protocol alignment."""
import ast
import json
import zlib
from zipfile import ZipFile
import numpy as np
import pandas as pd
from . import exp20_fetch as src
from .exp20_official import CACHE,index,URL


def main():
    out = src.OUT
    # The download was corrected after the protocol was frozen. Check the actual selection code.
    def selection(path):
        return ast.dump(next(n for n in ast.parse(path.read_text(encoding="utf-8-sig")).body
                             if isinstance(n,ast.FunctionDef) and n.name=="select"))
    assert selection(src.Path(src.__file__))==selection(out/"initial_fetch.py.txt")
    df = pd.read_csv(out/"manifest.csv")
    pd.testing.assert_frame_equal(df[["frame","x","z","query"]],src.select())
    info = index()
    for r in df.itertuples():
        p = CACHE/f"{r.frame:06d}.png"
        assert zlib.crc32(p.read_bytes())==info[r.frame].CRC==r.crc32
        assert src.digest(p)==r.sha256
    with ZipFile(src.ROOT/"poses.zip") as z:
        poses = np.loadtxt(z.open("dataset/poses/00.txt")).reshape(-1,3,4)
    r,q = (df.frame.values[df["query"]==flag] for flag in (False,True))
    pos = poses[:,[0,2],3]
    dist = np.linalg.norm(pos[q,None]-pos[r],axis=2)
    nearest = r[dist.argmin(1)]
    heading = np.rad2deg(np.arccos(np.clip((poses[q,:,2]*poses[nearest,:,2]).sum(1),-1,1)))
    pd.DataFrame(dict(query=q,reference=nearest,distance_m=dist.min(1),angle_deg=heading)).to_csv(
        out/"alignment.csv",index=False)
    old = pd.read_csv(src.ROOT/"initial_manifest.csv") if (src.ROOT/"initial_manifest.csv").exists() else None
    meta = dict(source=URL,archive_members_checked=len(df),ref=len(r),queries=len(q),
                max_nearest_m=dist.min(1).max(),median_heading_deg=np.median(heading),
                identical_selection=True,changed_from_initial=int((df.sha256!=old.sha256).sum()) if old is not None else None)
    (out/"alignment.json").write_text(json.dumps(meta,indent=2))
    print(meta)


if __name__=="__main__":
    main()
