"""Recheck the single inconsistent replacement in the CPU spot check."""
from .exp39_live import (torch,cv2,Images,SequenceFeatures,CACHE,Local,load,inputs,decode_image,
                        subset,detect,solve,match,np,search,OUT,pd)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    images = Images()
    enc = SequenceFeatures(CACHE,"cpu",1)
    enc.load_model()
    engine = Local()
    engine.point.conf.max_num_keypoints = None
    s,i = "GP3",183
    a = load()[s]
    _,queries,desc,_,_ = inputs(s,images.scenes)
    im = decode_image(images.read(queries[i][0]))
    v = torch.nn.functional.normalize(enc.encode_batch(enc.transform(im)[None]).float())
    val,idx = torch.topk(v@torch.from_numpy(desc).T,10,dim=1)
    np.testing.assert_array_equal(idx[0].numpy(),a["r"][i])
    q = subset(detect(engine,im,640),512)
    live = []
    for ref in a["file"][i]:
        r = subset(detect(engine,decode_image(images.read(ref)),640),512)
        xy = match(engine,q,r)
        live.append(solve(np.ascontiguousarray(xy[:,:2]),np.ascontiguousarray(xy[:,2:]),"F"))
    rows = []
    for source,c in [("cached",a["c"][i]),("live",val[0].numpy())]:
        for local,f in [("cached",a["f"][i]),("live",np.array(live))]:
            k,j,p,_ = search(c,iter(f),"balanced_soft")
            scores = np.log1p(f.astype(float))+10*c
            rows.append(dict(global_source=source,local_source=local,selected=j+1,proposal=p+1,
                             lead=scores[1]-scores[0],threshold=np.log(1.05),inliers=f.tolist(),
                             cosines=c.tolist(),risk=a["risk"][i,j]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"check_gp3_183.csv",index=False)
    print(df.drop(columns="cosines").to_string(index=False))


if __name__=="__main__":
    main()
