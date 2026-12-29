"""Paired CPU wall-clock spot check with pre-arrival controller snapshots."""
import torch
import numpy as np
import pandas as pd
from .exp36_global import SequenceFeatures, Images, decode_image, inputs, clock, CACHE
from .exp37_local import Local, cv2, detect, subset, match, solve
from .exp39 import OUT,search
from .exp38 import SCENES,load,fit,sg,priority


@torch.inference_mode()
def main(variant="balanced5"):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    images = Images()
    enc = SequenceFeatures(CACHE,"cpu",1)
    enc.load_model()
    engine = Local()
    engine.point.conf.max_num_keypoints = None
    data = load()
    logs = pd.read_csv(OUT/"queries.csv")
    rows = []
    for s in SCENES:
        a = data[s]
        models,cuts = fit(data,s)
        _,queries,desc,_,_ = inputs(s,images.scenes)
        db = torch.from_numpy(desc)
        z = logs[logs.scene==s]
        adaptive = z[(z.budget==70)&(z.policy==variant)].set_index("i")
        full = z[(z.budget==70)&(z.policy=="stop5")].set_index("i")
        n = len(queries)
        assert n==len(adaptive)
        indices = ((np.arange(6)+.5)*n/6).astype(int)
        refs = {}
        for name in np.unique(a["file"][indices]):
            refs[name] = subset(detect(engine,decode_image(images.read(name)),640),512)
        for t,i in enumerate(indices):
            buf = images.read(queries[i][0])
            left = n*70//100-int(adaptive.call.iloc[:i].sum())
            price = adaptive.at[i,"price"]
            order = ["full","adaptive"] if t%2==0 else ["adaptive","full"]
            for label in (["warmup"] if t==0 else [])+order:
                policy = variant if label=="adaptive" else "stop5"
                start = clock()
                im = decode_image(buf)
                v = torch.nn.functional.normalize(enc.encode_batch(enc.transform(im)[None]).float())
                val,idx = torch.topk(v@db.T,10,dim=1)
                c,r = val[0].numpy(),idx[0].numpy()
                global_end = clock()
                score = priority(c,r,"margin",models)
                call,_ = sg.step(score,cuts["margin"],70,price,left,n-i)
                k,j = 0,0
                if call or label=="warmup":
                    q = subset(detect(engine,im,640),512)
                    def stream():
                        for ref in a["file"][i]:
                            xy = match(engine,q,refs[ref])
                            yield solve(np.ascontiguousarray(xy[:,:2]),np.ascontiguousarray(xy[:,2:]),"F"),len(xy)
                    k,j,_,_ = search(c,stream(),policy)
                end = clock()
                if label=="warmup":continue
                baseline = (adaptive if label=="adaptive" else full).loc[i]
                rows.append(dict(scene=s,i=i,method=label,policy=policy,call=call,pairs=k,rank=j+1,
                    same_candidates=np.array_equal(r,a["r"][i]),same_path=k==baseline.pairs,
                    same_choice=j+1==baseline.chosen_rank,global_ms=1000*(global_end-start),
                    total_ms=1000*(end-start),replay_ms=baseline.total_ms))
            pd.DataFrame(rows).to_csv(OUT/f"wall_{variant}.csv",index=False)
            print(s,i,flush=True)


if __name__=="__main__":
    main()
