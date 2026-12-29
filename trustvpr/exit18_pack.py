"""Prepare train-only frames and reuse the exact EXP-17 evaluation pack."""
import hashlib
import inspect
import json
from pathlib import Path
from zipfile import ZipFile
from . import crossfit_gates as cg, crossfit, distill as d, robust_rank as rr

ROOT = Path("data/exit18")


def main():
    ROOT.mkdir(exist_ok=True)
    with ZipFile(ROOT/"train.zip","w") as z, ZipFile(d.nl.DEFAULT_ARCHIVE) as src:
        names = []
        for seq in d.nl.read_sequences(src,"NL1"):
            frames = seq[d.nl.ROUTE_SPLITS["train"]]
            assert len(frames)==1020 and frames[0].number==981
            names.append([f.member for f in frames])
            for f in frames:
                z.writestr(f.member,src.read(f.member))
        z.writestr("train.json",json.dumps(names))
        imports = "import numpy as np, torch\nimport torch.nn.functional as F\nfrom sklearn.linear_model import LogisticRegression\n"
        z.writestr("training18.py",imports+"\n".join(inspect.getsource(f) for f in
            (d.fit_head,d.project,crossfit.split,cg.fit,rr.sample_pairs)))
    cfg = {}
    for label,path in [("train",ROOT/"train.zip"),("frames",Path("data/deploy17/frames.zip"))]:
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            count = 0
            while blob:=stream.read(5*1024**2):
                sha.update(blob)
                if label=="train":
                    (ROOT/f"train{count:03}").write_bytes(blob)
                else:
                    assert blob==(path.parent/f"chunk{count:03}").read_bytes()
                count += 1
        cfg[label] = [count,sha.hexdigest()]
    assert cfg["frames"][1]==json.loads(Path("results/deploy17/audit.json").read_text())["pack_sha256"]
    (ROOT/"inputs.json").write_text(json.dumps(cfg))
    print(cfg)


if __name__=="__main__":
    main()
