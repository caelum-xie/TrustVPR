"""Independent Corridor inference. Never unpickle the downloaded ground truth."""
import json
import numpy as np
import torch
from PIL import Image
from .corridor_fetch import ROOT,FILES,manifest,valid,SHA
from .robust_rank import OUT,scores,sp,d,write_table
from .spatial_features import load,stages


def check():
    tree = manifest()
    for k in FILES:
        assert valid(ROOT/k,tree["datasets/corridor/"+k])
    # Compare the literal protocol-2 integer/list payload without evaluating it.
    payload = (ROOT/"ground_truth_new.npy").read_bytes()
    expected = b"".join(b"K"+bytes([i])+b"]q"+bytes([i+7])+b"("+
                        b"".join(b"K"+bytes([j]) for j in range(max(0,i-2),min(111,i+3)))+b"e"
                        for i in range(111))
    assert payload.endswith(expected+b"etb.")
    assert not ({tree["datasets/corridor/"+k] for k in FILES if k.startswith("ref/")} &
                {tree["datasets/corridor/"+k] for k in FILES if k.startswith("query/")})


@torch.inference_mode()
def main():
    check()
    frozen = json.loads((OUT/"frozen.json").read_text())
    enc = load()
    head = torch.load(sp.OUT/"model.pt",weights_only=True,map_location="cpu")[0]["gem"]["10"]
    bank = {}
    for seq in ("ref","query"):
        x,y = [],[]
        for start in range(0,111,8):
            images = []
            for i in range(start,min(111,start+8)):
                with Image.open(ROOT/seq/f"{i:07d}.jpg") as im:
                    images.append(enc.transform(im.convert("RGB")))
            batch = torch.stack(images)
            z = dict(stages(enc.model,batch,("10",)))
            x.append(d.project(sp.pool(z["10"][:,1:],"gem"),head))
            y.append(z["full"])
            if start==0:
                torch.testing.assert_close(z["full"],torch.nn.functional.normalize(enc.encode_batch(batch)),
                                           atol=1e-5,rtol=1e-4)
        bank[seq] = torch.cat(x),torch.cat(y)
    ids = torch.arange(111)
    a,b = bank["ref"]
    u,v = bank["query"]
    first,f = d.lookup(u,a,ids)
    full = (v@b.T).argmax(1)
    z = dict(ids=ids.numpy(),first=first.numpy(),full=full.numpy(),**scores(f,frozen["trained"]))
    target = OUT/"independent_Corridor.npz"
    if target.exists():
        with np.load(target) as existing:
            for k,vv in z.items():
                np.testing.assert_allclose(existing[k],vv,atol=1e-6)
    np.savez(target,features=f.numpy(),**z)
    write_table(OUT/"corridor_predictions.csv",[dict(frame=i,gem=int(first[i]),salad=int(full[i]),
                gem_error=abs(i-int(first[i])),salad_error=abs(i-int(full[i]))) for i in range(111)])
    print(SHA,"GeM and full hits",int(((ids-first).abs()<=2).sum()),int(((ids-full).abs()<=2).sum()))


if __name__=="__main__":
    main()
