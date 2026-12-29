import hashlib
import json
from pathlib import Path

log18 = Path("run18.log").read_text()
files18 = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path("run18").glob("*")
           if p.suffix in (".gz",".pt",".json",".npz")}
print("STATUS18",json.dumps(dict(ready=files18,tail=log18[-1500:] if "Traceback" in log18 else log18[-80:],
                                finished="COMPLETE" in log18)))
