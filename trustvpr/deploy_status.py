"""Report immutable output hashes for completed scenes only, without interrupting timing."""
from pathlib import Path
import hashlib
import json
log17 = Path("run17.log").read_text()
ready17 = {}
counts17 = dict(NL1=340,NL2=340,GP1=200,GP2=200,GP3=200,Corridor=111,Oxford_Night=397,Oxford_Day=293)
for p17 in Path("run17").glob("*"):
    payload17 = p17.read_bytes()
    if p17.suffix==".json" or (p17.suffix==".csv" and payload17.count(b"\n")==counts17[p17.stem]*28+1):
        ready17[p17.name] = hashlib.sha256(payload17).hexdigest()
print("STATUS17",json.dumps(dict(ready=ready17,tail=log17[-500:] if "Traceback" in log17 else log17[-55:],
                               finished="COMPLETE" in log17)))
