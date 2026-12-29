"""Paired CPU wall-clock spot check with pre-arrival controller snapshots."""
import torch
import numpy as np
import pandas as pd
from .exp36_global import SequenceFeatures, Images, decode_image, inputs, clock, CACHE
from .exp37_local import Local, cv2, detect, subset, match, solve
from .exp42 import OUT as PRIOR,SCENES,load,choose,FOLD,json
from .exp43 import OUT,decide
from .exp43_spatial import distribution,residual,repetition,gray,consensus
METHODS=("fixed8","dynamic","spatial","guard")
from .exp39 import search
from .exp38 import sg,priority


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    images = Images()
    enc = SequenceFeatures(CACHE,"cpu",1)
    enc.load_model()
    engine = Local()
    engine.point.conf.max_num_keypoints = None
    data,_=load()
    params=json.loads((PRIOR/"models.json").read_text())
    spatial=json.loads((OUT/"models.json").read_text())
    logs=pd.read_csv(OUT/"queries.csv")
    rows=[]
    for s in SCENES:
        a=data[s]
        a["file"]=a["files"]
        beta=np.array(spatial[FOLD[s]]["spatial"]["beta"])
        model=params[FOLD[s]]
        cuts=dict(margin=np.array(model["cuts"]))
        coef=np.array(model["coef"])
        _,queries,desc,_,_ = inputs(s,images.scenes)
        db = torch.from_numpy(desc)
        z = logs[logs.scene==s]
        adaptive = z[(z.budget==70)&(z.method=="fixed8")].set_index("i")
        n = len(queries)
        assert n==len(adaptive)
        indices = ((np.arange(4)+.5)*n/4).astype(int)
        refs,grays = {},{}
        for name in np.unique(a["file"][indices]):
            refim=decode_image(images.read(name))
            refs[name]=subset(detect(engine,refim,640),512)
            grays[name]=gray(refim)
        for t,i in enumerate(indices):
            buf = images.read(queries[i][0])
            assert queries[i][0]==a["queries"][i]
            left = n*70//100-int(adaptive.call.iloc[:i].sum())
            price = adaptive.at[i,"price"]
            for warm in ([True,False] if t==0 else [False]):
                start = clock()
                im = decode_image(buf)
                v = torch.nn.functional.normalize(enc.encode_batch(enc.transform(im)[None]).float())
                val,idx = torch.topk(v@db.T,10,dim=1)
                c,r = val[0].numpy(),idx[0].numpy()
                global_end = clock()
                # Match the frozen top ten even if the live descriptor differs slightly.
                score = priority(a["c"][i],r,"margin",{})
                call,_ = sg.step(score,cuts["margin"],70,price,left,n-i)
                k,j = 0,0
                observed,points = [],[]
                if call or warm:
                    q = subset(detect(engine,im,640),512)
                    def stream():
                        for ref in a["file"][i]:
                            xy = match(engine,q,refs[ref])
                            F,pts=consensus(xy)
                            points.append((F,pts,ref))
                            value=len(pts),len(xy)
                            observed.append(value)
                            yield value
                    k,j,_,_ = search(a["c"][i],stream(),"balanced5")
                end = clock()
                if warm:continue
                counts=np.asarray(observed,dtype=int).reshape(-1,2)
                for method in METHODS:
                    baseline=z[(z.budget==70)&(z.i==i)&(z.method==method)].iloc[0]
                    start_head=clock()
                    result=j
                    if call:
                        cosine=a["c"][i,:k]
                        f,m=counts.T
                        result=choose("dynamic" if method=="dynamic" else "fixed8",cosine,f,m,coef,j)[0]
                        if method in ("spatial","guard"):
                            ids=np.r_[0,np.flatnonzero((f>=8)&(f>=f[0]+3))]
                            if len(ids)>1 and (method!="guard" or result!=0):
                                query_gray=gray(im)
                                x=[]
                                for h in ids:
                                    F,pts,ref=points[h]
                                    ref_gray=grays[ref]
                                    u,v=pts[:,:2],pts[:,2:]
                                    aq,eq=distribution(u,query_gray.shape)
                                    ar,er=distribution(v,ref_gray.shape)
                                    x.append([min(aq,ar),min(eq,er),residual(F,pts)[1],
                                              max(repetition(query_gray,u),repetition(ref_gray,v))])
                                result=decide(dict(ids=ids,x=np.array(x),fixed8=result,
                                    score=np.log1p(f.astype(float))+8*cosine),method,beta)
                    extra=1000*(clock()-start_head) if call else 0.
                    rows.append(dict(scene=s,i=i,method=method,call=call,pairs=k,rank=result+1,
                        same_candidates=np.array_equal(r,a["r"][i]),same_top1=r[0]==a["r"][i,0],
                        same_path=k==baseline.pairs,same_choice=result+1==baseline.chosen_rank,
                        global_ms=1000*(global_end-start),common_ms=1000*(end-start),
                        fusion_ms=extra,total_ms=1000*(end-start)+extra,replay_ms=baseline.total_ms))
            pd.DataFrame(rows).to_csv(OUT/"wall.csv",index=False)
            print(s,i,flush=True)


if __name__=="__main__":
    main()
