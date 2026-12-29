"""Download a deterministic GPS-overlap subset of the OPR Oxford RobotCar release."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = Path("data/oxford16")
BASE = "https://huggingface.co/datasets/OPR-Project/OxfordRobotCar_OpenPlaceRecognition"
DAYS = ("2015-07-03-15-23-28","2014-12-16-18-44-24","2014-07-14-14-49-50")


def selection():
    # Reproduce the exact frozen sample even without cached API listing pages.
    manifest = Path("results/independent/manifest.csv")
    if not (ROOT/"tree0.json").exists() and manifest.exists():
        with manifest.open() as stream:
            for row in csv.DictReader(stream):
                for k in ("run","row","timestamp","dt_us"):
                    row[k] = int(row[k])
                for k in ("north","east"):
                    row[k] = float(row[k])
                assert row["path"]==f"{DAYS[row['run']]}/images_small/stereo_centre/{row['timestamp']}.png"
                yield row
        return
    for i,day in enumerate(DAYS):
        coords = np.loadtxt(ROOT/f"{i}.csv",skiprows=1,delimiter=",")
        files = json.loads((ROOT/f"tree{i}.json").read_bytes())
        stamps = np.array([int(Path(f["path"]).stem) for f in files])
        dt = abs(coords[:,0,None]-stamps)
        if i==0:
            chosen = np.arange(400)
            ref = coords[chosen,1:]
        else:
            distance = np.linalg.norm(coords[:,None,1:]-ref,axis=2).min(1)
            chosen = np.flatnonzero((dt.min(1)<=70000)&(distance<=10))
        assert len(set(dt[chosen].argmin(1)))==len(chosen)
        for j in chosen:
            k = dt[j].argmin()
            item = files[k]
            assert item["path"]==f"{day}/images_small/stereo_centre/{stamps[k]}.png"
            assert dt[j,k]<=70000
            yield dict(run=i,row=int(j),timestamp=int(stamps[k]),dt_us=int(dt[j,k]),
                       north=coords[j,1],east=coords[j,2],path=item["path"],sha=item["lfs"]["oid"])


def local(row):
    return ROOT/str(row["run"])/(str(row["timestamp"])+".png")


def valid(row):
    p = local(row)
    return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==row["sha"]


def fetch(row):
    if valid(row):
        return True
    p = local(row)
    p.parent.mkdir(exist_ok=True)
    r = subprocess.run(["curl.exe","-fsSL","--retry","2","--retry-delay","2","--max-time","40",
                        "-o",str(p),BASE+"/resolve/14ac6ad1df250dd70efab18c097a731d4cb5a554/"+row["path"]],capture_output=True)
    if not valid(row):
        print(row["timestamp"],r.stderr[:120],flush=True)
        return False
    return True


if __name__=="__main__":
    rows = list(selection())
    print(len(rows),"images",flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        status = []
        for i,good in enumerate(pool.map(fetch,rows),1):
            status.append(good)
            if i%100==0:
                print(i,sum(status),flush=True)
    assert all(status)
