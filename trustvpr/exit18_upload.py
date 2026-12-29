"""WSL upload helper for Colab."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time


def upload(file):
    for retry in range(5):
        try:
            rc = subprocess.run(["colab","upload","-s",sys.argv[1],str(file),"/content/"+file.name],
                                capture_output=True,timeout=120).returncode
            if rc==0:
                return file.name
        except subprocess.TimeoutExpired:
            pass
        time.sleep(2**retry)
    raise RuntimeError(file)


if __name__=="__main__":
    files = sorted(Path("data/deploy17").glob("chunk???"))+sorted(Path("data/exit18").glob("train???"))
    files.append(Path("data/exit18/inputs.json"))
    with ThreadPoolExecutor(7) as pool:
        for i,f in enumerate(pool.map(upload,files)):
            if i%20==0:
                print(i,f,flush=True)
    print("UPLOADED",len(files))
