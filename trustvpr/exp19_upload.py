"""WSL helper for EXP-19. No training images or test labels are needed for fitting on GPU."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from exit18_upload import upload

files = sorted(Path("data/deploy17").glob("chunk???"))
assert len(files)==112
files.extend([Path("results/exit18/run18/heads.pt"), Path("trustvpr/deploy_gpu.py")])
with ThreadPoolExecutor(7) as pool:
    for i,f in enumerate(pool.map(upload,files)):
        if i%20==0:
            print(i,f,flush=True)
print("UPLOADED",len(files))
