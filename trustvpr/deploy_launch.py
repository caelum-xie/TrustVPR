"""Run via Colab exec after uploading the numbered chunks and deploy_gpu.py."""
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZipFile
import time

parts = sorted(Path.cwd().glob("chunk???"))
with open("frames.zip","wb") as f:
    for p in parts:
        f.write(p.read_bytes())
print(len(parts),hashlib.file_digest(open("frames.zip","rb"),"sha256").hexdigest(),flush=True)
with ZipFile("frames.zip") as archive:
    for name in ("config.json","head.pt","trustvpr/salad.py","trustvpr/feature_cache.py","trustvpr/image_archive.py"):
        archive.extract(name)
with open("run17.log","w") as log:
    job17 = subprocess.Popen(["python","-u","deploy_gpu.py"],stdout=log,stderr=subprocess.STDOUT)
print(job17.pid)
