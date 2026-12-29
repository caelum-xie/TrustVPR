"""Colab launch after uploading EXP-18 inputs, deploy_gpu.py and exit18_gpu.py."""
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

for label,(count,sha) in json.loads(Path("inputs.json").read_text()).items():
    prefix = "chunk" if label=="frames" else "train"
    target = Path(label+".zip")
    with target.open("wb") as stream:
        for i in range(count):
            stream.write(Path(f"{prefix}{i:03}").read_bytes())
    assert hashlib.file_digest(target.open("rb"),"sha256").hexdigest()==sha
    with ZipFile(target) as z:
        for f in z.namelist():
            if f in ("training18.py","trustvpr/salad.py","trustvpr/feature_cache.py","trustvpr/image_archive.py"):
                z.extract(f)
    print(label,sha)
with open("run18.log","w") as log:
    job18 = subprocess.Popen(["python","-u","exit18_gpu.py"],stdout=log,stderr=subprocess.STDOUT)
print(job18.pid)
