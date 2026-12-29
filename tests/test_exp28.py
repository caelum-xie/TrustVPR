import unittest
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
from threadpoolctl import threadpool_limits
from trustvpr.exp28_features import aux,select,NAMES
from trustvpr.exp28_fit import fit
from trustvpr.exp28_model import pair_xy,features,linear
from trustvpr.exp28_classify import candidates,measures,clusters
from trustvpr.exp28_summary import reduce_route


class TestInformation(unittest.TestCase):
    def test_features_are_order_invariant(self):
        rng=np.random.default_rng(28)
        a,b=rng.random((2,40,2311))
        for x in (a,b):
            for j in range(3):
                q=x[:,j*768:(j+1)*768]
                q/=np.linalg.norm(q,axis=1,keepdims=True)
        z=aux(a,b)
        np.testing.assert_allclose(z,aux(a[::-1],b[::-1])[::-1],atol=1.e-9)
        np.testing.assert_allclose(z[:1],aux(a,b[:1]),atol=1.e-9)
        self.assertEqual(z.shape,(40,27))
        self.assertEqual(len(set(NAMES)),27)
        for k in "DCXL":
            np.testing.assert_array_equal(select(k),~select("DCXL".replace(k,"")))

    def test_pairs_and_feature_width(self):
        rng=np.random.default_rng(2802)
        u,d=rng.normal(size=(2,127,2))
        ref=rng.random(127)<.4
        for w in (4,8,16):
            ij=candidates(u,d,ref,w)
            i,j=ij.T
            self.assertTrue(np.all((i//w==j//w)&~ref[i]&ref[j]))
            self.assertEqual(len(ij),len(np.unique(ij,axis=0)))
            x=rng.random((127,7))
            base=features(x[i],x[j],50)
            extra=rng.normal(size=(127,27))
            for tag,n in (("F0",29),("tree_F0",29),("DCXL",137),("X",61)):
                v=pair_xy(base,extra,i,j,50,tag)
                self.assertEqual(v.shape,(len(i),n))
                np.testing.assert_array_equal(v[:,:29],base)

    def test_class_metrics(self):
        rng=np.random.default_rng(2801)
        y=rng.integers(-1,2,100)
        p=rng.integers(1,5,(100,3))
        p=p/p.sum(1,keepdims=True)
        group,draws=clusters(100,4,2801,20)
        z=measures(y,p,group,draws)
        for j,w in enumerate(draws):
            weights=w[group]
            self.assertAlmostEqual(z[0,j],roc_auc_score(y==1,p[:,2],sample_weight=weights))
            self.assertAlmostEqual(z[1,j],average_precision_score(y==1,p[:,2],sample_weight=weights))
            self.assertAlmostEqual(z[3,j],log_loss(y,p,sample_weight=weights)/np.log(2))
        no_pos=measures(np.zeros_like(y),p,group,draws)
        self.assertTrue(np.isnan(no_pos[:2]).all())
        self.assertTrue(np.isfinite(no_pos[2:]).all())

    def test_fit_objective(self):
        rng=np.random.default_rng(2803)
        x,y=rng.normal(size=(600,8)),rng.integers(-1,2,600)
        w=rng.uniform(.25,2,600)
        with threadpool_limits(limits=1):
            coef=linear(x,y,w)
            opt=fit(x,y,w,[[0]*9]*3)
            np.testing.assert_allclose(coef,opt,atol=1e-3)

    def test_aggregation(self):
        data=np.zeros((2,5,1))
        data[:,:,0]=[[154,3,11,5,2],[160,2,12,8,1]]
        z=reduce_route(data,np.array([152]),2)
        np.testing.assert_allclose(z[0,:,0],[77,1.5,11,5,2,500/11,200/11,3,1])
