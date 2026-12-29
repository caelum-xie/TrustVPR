"""WSL helper to checkpoint completed scenes from a running EXP-18 Colab job."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

session = sys.argv[1]
out = Path("results/exit18/run18")
out.mkdir(parents=True,exist_ok=True)


def cli(action,*args):
    return subprocess.check_output(["colab",action,"-s",session,*args],text=True,timeout=100)


def valid(p,sha):
    return p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==sha


def sync():
    lines = cli("exec","-f","trustvpr/exit18_status.py")
    status = json.loads(lines.split("STATUS18 ")[-1].splitlines()[0])
    print(status["tail"].strip(),flush=True)
    if "Traceback" in status["tail"]:
        raise RuntimeError(status["tail"])
    for name,sha in status["ready"].items():
        assert Path(name).name==name and name.endswith((".gz",".json",".pt",".npz"))
        dst = out/name
        if not valid(dst,sha):
            cli("download","/content/run18/"+name,str(dst))
            if not valid(dst,sha):
                raise IOError(name)
            print("Verified",name,flush=True)
    if status["finished"]:
        assert len(status["ready"])==15
        (out/"checksums.json").write_text(json.dumps(status["ready"],indent=2))
        cli("download","/content/run18.log",str(out/"log.txt"))
        return True


if __name__=="__main__":
    for _ in range(150):
        try:
            if sync():
                print("ALL VERIFIED")
                break
        except (subprocess.SubprocessError,IOError,ValueError) as error:
            print(error,flush=True)
        time.sleep(32)
    else:
        raise TimeoutError(session)
