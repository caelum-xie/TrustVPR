"""Fetch only Corridor files, with pinned Git blob integrity checks."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHA = "77ad30f3684476717188c67d7f3f66be19f832af"
ROOT = Path("data/corridor")
TREE = Path("data/vpr-tree.json")
FILES = ["ReadMe.txt","ground_truth_new.npy"]+[f"{seq}/{i:07d}.jpg" for seq in ("ref","query") for i in range(111)]


def manifest():
    if not TREE.exists():
        subprocess.run(["curl.exe","-fsSL","-o",str(TREE),
                        f"https://api.github.com/repos/MubarizZaffar/VPR-Bench/git/trees/{SHA}?recursive=1"],check=True)
    tree = json.loads(TREE.read_bytes())
    assert tree["sha"]==SHA
    return {a["path"]:a["sha"] for a in tree["tree"] if a["type"]=="blob"}


def valid(p,oid):
    if not p.is_file():
        return False
    blob = p.read_bytes()
    return hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()==oid


def main():
    tree = manifest()
    def download(k):
        path = ROOT/k
        path.parent.mkdir(exist_ok=True,parents=True)
        oid = tree["datasets/corridor/"+k]
        if valid(path,oid):
            return True
        url = f"https://raw.githubusercontent.com/MubarizZaffar/VPR-Bench/{SHA}/datasets/corridor/{k}"
        r = subprocess.run(["curl.exe","-fsSL","--retry","2","--max-time","35","-o",str(path),url],capture_output=True)
        if not valid(path,oid):
            print(k,r.stderr[:120],flush=True)
            return False
        return True
    with ThreadPoolExecutor(max_workers=8) as pool:
        checks = list(pool.map(download,FILES))
    print("verified",sum(checks))
    assert all(checks)


if __name__=="__main__":
    main()
