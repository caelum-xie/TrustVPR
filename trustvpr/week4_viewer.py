"""Build an offline single-file viewer with sequence thumbnails and actual T4 routes."""
import csv
import io
import json
from base64 import b64encode
from pathlib import Path
from zipfile import ZipFile

from .week4_analysis import (ROOT,TABLE,NAMES,EXPS,MODEL,nordland,gardens_point,verify_archive,read_image)


def rows(name):
    with (TABLE/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build():
    images={}
    for ds,experiments in ((nordland,("NL1",)),(gardens_point,("GP1","GP2"))):
        verify_archive(ds.DEFAULT_ARCHIVE,ds.ORIGINAL_ARCHIVE_MD5)
        with ZipFile(ds.DEFAULT_ARCHIVE) as z:
            for e in experiments:
                labels=(ds.NL_EXPERIMENTS if ds is nordland else ds.GP_EXPERIMENTS)[e]
                for label,seq in zip(labels,ds.read_sequences(z,e)):
                    if label in images:
                        continue
                    images[label]={}
                    if ds is nordland:
                        seq=seq[ds.ROUTE_SPLITS["test"]]
                    for f in seq:
                        im=read_image(z,f)
                        im.thumbnail((480,320))
                        buf=io.BytesIO()
                        im.save(buf,format="JPEG",quality=82,optimize=True)
                        images[label][f.number]=b64encode(buf.getvalue()).decode()
    cases=rows("cases")
    cards={}
    for r in rows("explanations_50"):
        e,q=r["experiment"],int(r["query_frame"])
        key=e+"-"+str(q)
        ref=r["reference_sequence"]
        assert q in images[r["query_sequence"]]
        assert all(int(r[k]) in images[ref] for k in ("first_frame","salad_frame","query_frame"))
        cards[key]=dict(e=e,q=q,ref=ref,src=r["query_sequence"],f=int(r["first_frame"]),s=int(r["salad_frame"]),
                        margin=float(r["top1_top2_margin"]),high=int(r["high_margin"]),ok=int(r["explain_ok"]),
                        base=float(r["baseline_gain"]),cached=float(r["cached_gain"]),
                        phi=[float(r["phi_"+k]) for k in MODEL["features"]],routes={})
    for r in rows("routes"):
        item=cards[r["experiment"]+"-"+r["query_frame"]]
        assert item["f"]==int(r["first_frame"]) and item["s"]==int(r["salad_frame"])
        item["routes"][r["budget_pct"]]=dict(tag=r["category"],err=int(r["error_frames"]),called=int(r["called"]),
            score=float(r["gain"]),cut=float(r["cut"]) if r["cut"] else None,mode=r["mode"],
            quota=int(r["remaining_quota"]),lat=float(r["latency_ms"]))
    for r in cases:
        cards[r["experiment"]+"-"+r["query_frame"]].update(title=r["title"],note=r["observation"])
    bundle=dict(images=images,cards=cards,names=NAMES,examples=[r["experiment"]+"-"+r["query_frame"] for r in cases])
    template=Path(__file__).with_name("week4_viewer.html").read_text(encoding="utf-8")
    (ROOT/"cases.html").write_text(template.replace("/*DATA*/",json.dumps(bundle,ensure_ascii=False,separators=(",",":"))),encoding="utf-8")
    print("Queries",len(cards),"images",sum(map(len,images.values())))


if __name__=="__main__":
    build()
