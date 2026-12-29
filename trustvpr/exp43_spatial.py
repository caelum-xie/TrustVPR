"""Spatial evidence from a frozen F consensus and the original resized grayscale pair."""
from time import perf_counter_ns as ns
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from .exp43_cache import CACHE,OUT,cv2,Images,decode_image


def gray(im):
    w,h=im.size
    shape=tuple(max(8,8*round(s*640/max(w,h)/8)) for s in (w,h))
    return cv2.resize(np.asarray(im.convert("L")),shape,interpolation=cv2.INTER_AREA)


def consensus(xy):
    if len(xy)>=8:
        F,m=cv2.findFundamentalMat(np.ascontiguousarray(xy[:,:2]),np.ascontiguousarray(xy[:,2:]),
                                  cv2.FM_RANSAC,3.,.99,500)
        if F is not None and m is not None and np.isfinite(F).all():
            return F,xy[m.ravel().astype(bool)]
    return None,xy[:0]


def distribution(points,shape):
    h,w=shape
    if len(points)<3:return 0.,0.
    area=cv2.contourArea(cv2.convexHull(points.copy()))/(w*h)
    cells=(points*np.array([4/w,4/h])).astype(int).clip(0,3)
    counts=np.bincount(cells[:,0]+4*cells[:,1],minlength=16)
    p=counts[counts>0]/len(points)
    return area,float(-p@np.log(p)/np.log(16))


def residual(F,pts):
    if len(pts)==0:return 3.,3.
    u=np.column_stack((pts[:,:2],np.ones(len(pts))))
    v=np.column_stack((pts[:,2:],np.ones(len(pts))))
    a,b=u@F.T,v@F
    den=(a[:,:2]**2+b[:,:2]**2).sum(1)
    e=np.abs((a*v).sum(1))/np.sqrt(np.maximum(den,1e-12))
    return tuple(np.percentile(e,[50,90]))


def repetition(im,points):
    # Distant duplicate patches in the same image, ignoring flat patches.
    if len(points)<2:return 0.
    h,w=im.shape
    ids=np.rint(points).astype(int)
    offsets=np.arange(-6,7,2)
    x=(ids[:,0,None]+offsets).clip(0,w-1)
    y=(ids[:,1,None]+offsets).clip(0,h-1)
    p=im[y[:,:,None],x[:,None,:]].reshape(len(ids),-1).astype(np.float32)
    p-=p.mean(1,keepdims=True)
    length=np.linalg.norm(p,axis=1,keepdims=True)
    p/=np.maximum(length,1e-6)
    p[length[:,0]<35]=0
    dots=p@p.T
    far=(points[:,None,0]-points[:,0])**2+(points[:,None,1]-points[:,1])**2>=32**2
    return float(np.any((dots>=.85)&far,axis=1).mean())


def measure(xy,q,r,expected):
    t=ns()
    F,pts=consensus(xy)
    start=ns()
    assert len(pts)==expected
    aq,eq=distribution(pts[:,:2],q.shape)
    ar,er=distribution(pts[:,2:],r.shape)
    med,p90=residual(F,pts)
    mid=ns()
    rq=repetition(q,pts[:,:2])
    rr=repetition(r,pts[:,2:])
    end=ns()
    return dict(area_q=aq,area_r=ar,coverage=min(aq,ar),entropy_q=eq,entropy_r=er,entropy=min(eq,er),
                median_px=med,p90_px=p90,repeat_q=rq,repeat_r=rr,repeat=max(rq,rr),
                reconstruction_ms=(start-t)/1e6,geometry_ms=(mid-start)/1e6,texture_ms=(end-mid)/1e6)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3601)
    g=pd.read_csv(OUT/"manifest.csv")
    images=Images()
    rows=[]
    warm=True
    for s,scene in g.groupby("scene"):
        refs={}
        for i,z in scene.groupby("i"):
            q=gray(decode_image(images.read(z.query_file.iat[0])))
            with np.load(CACHE/f"{s}_{i}.npz") as d:
                for v in z.itertuples():
                    if v.ref_file not in refs:refs[v.ref_file]=gray(decode_image(images.read(v.ref_file)))
                    r=refs[v.ref_file]
                    xy=d[str(v.rank)]
                    if warm:
                        measure(xy,q,r,v.F)
                        warm=False
                    rows.append(dict(scene=s,i=i,rank=v.rank,**measure(xy,q,r,v.F)))
        print(s,len(rows),flush=True)
    result=g.merge(pd.DataFrame(rows),on=["scene","i","rank"],validate="1:1")
    assert len(result)==len(g)
    result.to_csv(OUT/"spatial.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):main()
