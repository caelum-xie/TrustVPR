"""KITTI 00 loop closure subset. Select only by official x,z positions."""
from zipfile import ZipFile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import subprocess
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("data/kitti20")
OUT = Path("results/exp20")
REV = "76606fd08aa57d5d847ed1c05dc1e85302da1dfd"
URL = "https://huggingface.co/datasets/yujie2696/kitti_odometry_00/resolve/"+REV+"/image_0/"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select():
    ROOT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True,parents=True)
    path = ROOT/"poses.zip"
    if not path.exists():
        subprocess.run(["curl.exe","-fsSL","https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip","-o",str(path)],check=True)
    assert digest(path)=="a969190799bb3fc4a15f5f0675b1ee6b7067292599b3269bdafc1e5ba883b9e1"
    with ZipFile(path) as z:
        pos = np.loadtxt(z.open("dataset/poses/00.txt"))[:,[3,11]]
    assert len(pos)==4541
    ref = np.arange(0,1500,5)
    q = np.arange(1800,len(pos),2)
    d = np.linalg.norm(pos[q,None]-pos[ref],axis=-1)
    q = q[d.min(1)<=10]
    assert len(q)==335 and q.min()-ref.max()>300
    frames = np.r_[ref,q]
    return pd.DataFrame(dict(frame=frames,x=pos[frames,0],z=pos[frames,1],query=frames>=1800))


if __name__=="__main__":
    from .exp20_official import main
    main()
