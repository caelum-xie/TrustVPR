"""EXP-14. Blocked, buffered cross-fitting of the frozen-backbone GeM-10 head."""
from pathlib import Path
import numpy as np
import torch
from .spatial_gain import sp,d,targets,write_table

OUT = Path("results/crossfit")
FOLDS = (0,1,2)


def split(k):
    pos = np.arange(1020)
    test = pos[340*k:340*(k+1)]
    train = pos[(pos<test[0]-25)|(pos>test[-1]+25)]
    return train,test


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    labels = d.nl.NL_EXPERIMENTS["NL1"]
    data = [d.read("train",s) for s in labels]
    x = [torch.cat([sp.pool(a,"gem") for a in sp.patches("train",s,"10").split(64)]) for s in labels]
    original = torch.load(sp.OUT/"model.pt",map_location="cpu",weights_only=True)[0]["gem"]["10"]
    records,logs,heads = [],[],{}
    for k in FOLDS:
        tr,te = split(k)
        assert np.min(abs(tr[:,None]-te))>25
        if k==2:
            np.testing.assert_array_equal(tr,np.arange(655))
            head = original
        else:
            torch.manual_seed(1111)
            head,log = d.fit_head(torch.cat([a[tr] for a in x]),torch.cat([a["full"][tr] for a in data]))
            logs.extend(dict(fold=k,**row) for row in log)
        heads[k] = head
        emb = [d.project(a[te],head) for a in x]
        feats,meta = [],[]
        for i in (1,0):  # NL1 then NL2, matching EXP-13
            q,a = data[i],data[1-i]
            ids = q["ids"][te]
            ref = a["ids"][te]
            first,f = d.lookup(emb[i],emb[1-i],ref)
            full = ref[(q["full"][te]@a["full"][te].T).argmax(1)]
            feats.append(f.numpy())
            meta.append(np.stack((ids.numpy(),first.numpy(),full.numpy()),1))
        ids,first,full = np.vstack(meta).T
        early,final = abs(first-ids),abs(full-ids)
        labels_y = targets(early,final)
        np.savez(OUT/f"fold{k}.npz",x=np.vstack(feats),position=np.tile(te,2),train=tr,ids=ids,
                 first=first,full=full,wrong=(early>2).astype(int),**labels_y)
        info = dict(fold=k,start=int(te[0]),end=int(te[-1]),train_positions=len(tr),queries=len(ids),
                    early_hits=int((early<=2).sum()),full_hits=int((final<=2).sum()),
                    corrected=int((labels_y["gain"]==1).sum()),spoiled=int((labels_y["gain"]==-1).sum()))
        print(info,flush=True)
        records.append(info)
    write_table(OUT/"folds.csv",records)
    write_table(OUT/"head_training.csv",logs)
    torch.save(heads,OUT/"heads.pt")


if __name__=="__main__":
    main()
