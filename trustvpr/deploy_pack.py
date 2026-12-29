"""Build EXP-17 inputs locally using the original compressed frames."""
import csv
import json
import hashlib
from pathlib import Path
from zipfile import ZipFile
import torch
from .exit_features import groups, verify_archive
from .corridor import check, ROOT
from .oxford_eval import OUT, digest, local

PACK = Path("data/deploy17")


def main():
    PACK.mkdir(exist_ok=True)
    lock = json.loads((OUT/"locked.json").read_text())
    assert digest(OUT/"manifest.csv")==lock["manifest_sha256"]
    model = Path("results/spatial/model.pt")
    assert digest(model)==lock["head_sha256"]
    torch.save(torch.load(model,map_location="cpu",weights_only=True)[0]["gem"]["10"],PACK/"head.pt")
    scenes = {}
    seen = set()
    with ZipFile(PACK/"frames.zip","w") as out:
        def add(key,read):
            if key not in seen:
                out.writestr(key,read())
                seen.add(key)
            return key

        for split,ds,pairs,part in groups():
            verify_archive(ds.DEFAULT_ARCHIVE,ds.ORIGINAL_ARCHIVE_MD5)
            with ZipFile(ds.DEFAULT_ARCHIVE) as z:
                for scene in pairs:
                    name = ("val_" if split=="validation" else "")+scene
                    scenes[name] = [[[add(f.member,lambda:z.read(f.member)),f.number,[f.number]]
                                     for f in seq[part]] for seq in ds.read_sequences(z,scene)]
        check()
        scenes["Corridor"] = [[[add(f"{s}/{i}",(ROOT/s/f"{i:07d}.jpg").read_bytes),i,[i]]
                               for i in range(111)] for s in ("ref","query")]
        runs = [[],[],[]]
        for r in csv.DictReader((OUT/"manifest.csv").open()):
            p = local(r)
            assert digest(p)==r["sha"]
            runs[int(r["run"])].append([add(r["path"],p.read_bytes),int(r["timestamp"]),
                                        [float(r["north"]),float(r["east"])]])
        for i,s in enumerate(("Oxford_Night","Oxford_Day"),1):
            scenes[s] = [runs[0],runs[i]]
        for file in ("salad","feature_cache","image_archive"):
            out.write(f"trustvpr/{file}.py",f"trustvpr/{file}.py")
        out.write(PACK/"head.pt","head.pt")
        out.writestr("config.json",json.dumps(dict(lock=lock,scenes=scenes)))
    with (PACK/"frames.zip").open("rb") as stream:
        i = 0
        while blob:=stream.read(5*1024**2):
            (PACK/f"chunk{i:03}").write_bytes(blob)
            i += 1
    print(i,hashlib.file_digest((PACK/"frames.zip").open("rb"),"sha256").hexdigest())


if __name__=="__main__":
    main()
