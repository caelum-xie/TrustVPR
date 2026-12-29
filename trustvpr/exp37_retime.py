"""Repeat complete queries with a single stage exceeding 30 s, keeping the original run."""
from .exp37_local import *
import time


@torch.inference_mode()
def repeat():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3601)
    engine = Local()
    engine.point.conf.max_num_keypoints = None
    images = Images()
    source = pd.read_csv(SOURCE/"candidates.csv")
    repeats = []
    for path in sorted(CACHE.glob("*/*.csv")):
        p = pd.read_csv(path)
        for i,g in p[p.filter(regex="_ms$").max(axis=1)>30000].groupby("i"):
            s,size = g.scene.iat[0],int(g["size"].iat[0])
            print(s,size,i,flush=True)
            z = source[(source.scene==s)&(source.i==i)].sort_values("rank")
            refs = []
            for name in z.ref_file:
                pred = detect(engine,decode_image(images.read(name)),size)
                refs.append({k:subset(pred,k) for k in CAPS})
            im = decode_image(images.read(z.query_file.iat[0]))
            compute(engine,im,refs,size)
            scores,_ = compute(engine,im,refs,size)
            second = pd.DataFrame(scores).assign(scene=s,size=size,i=i)
            cols = ["cap","rank","nq","nr","matches","H","F"]
            np.testing.assert_array_equal(p[p.i==i][cols],second[cols])
            repeats.append(second)
    if repeats:
        pd.concat(repeats).to_csv(OUT/"repeats.csv",index=False)


if __name__=="__main__":
    repeat()
