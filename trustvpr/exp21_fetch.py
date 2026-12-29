"""Download and verify the NetVLAD distribution of Tokyo 24/7 query subset v2."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import zipfile

ROOT=Path("data/tokyo21")
OUT=Path("results/exp21")
URL="https://data.ciirc.cvut.cz/public/projects/2015netVLAD/Tokyo247/queries/247query_subset_v2.zip"
SIZE=1186815472
CHUNK=8000000


def fetch(i):
    p=ROOT/f"part{i:03}"
    start=i*CHUNK
    end=min(SIZE,start+CHUNK)-1
    n=end-start+1
    for _ in range(4):
        if p.exists() and p.stat().st_size==n:
            return p
        subprocess.run(["curl.exe","-fsSL","--max-time","150","-r",f"{start}-{end}",
                        "--max-filesize",str(n),URL,"-o",str(p)],capture_output=True)
    assert p.stat().st_size==n
    return p


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    dest=ROOT/"tokyo.zip"
    expected="c17c2cba6c74ec8e84f2bfbccff267c3d26a6203db3c32bd5ea9f3489f7cbe3f"
    if dest.exists() and hashlib.file_digest(dest.open("rb"),"sha256").hexdigest()==expected:
        return
    with ThreadPoolExecutor(10) as pool, (ROOT/"tokyo.zip").open("wb") as f:
        for i,part in enumerate(pool.map(fetch,range((SIZE+CHUNK-1)//CHUNK))):
            f.write(part.read_bytes())
            if i%10==0:
                print(i,flush=True)
    with zipfile.ZipFile(ROOT/"tokyo.zip") as z:
        assert z.testzip() is None
        print(len(z.filelist))
    assert hashlib.file_digest(dest.open("rb"),"sha256").hexdigest()==expected


if __name__=="__main__":
    main()
