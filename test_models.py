import unittest
import numpy as np
from src.models import physical_prediction,kalman_filter,kalman_prediction,transition

class ModelsTest(unittest.TestCase):
    def setUp(self):
        t=np.linspace(0,.5,26);self.obs=np.column_stack([t,50+150*t,np.full_like(t,270)])
    def test_physical(self):
        m,s=physical_prediction(self.obs,200,True,20,10)
        self.assertAlmostEqual(m,200+150*np.sqrt(460/350))
        self.assertAlmostEqual(s,np.hypot(20*np.sqrt(460/350),10))
        m2,_=physical_prediction(self.obs,200,False,20,10)
        self.assertLess(m2,m)
    def test_filter(self):
        m,P=kalman_filter(self.obs,1,1)
        self.assertAlmostEqual(m[2],150,delta=1)
        self.assertAlmostEqual(m[3],0,delta=.01)
        self.assertTrue(np.linalg.eigvalsh(P).min()>=-1e-10)
    def test_covariance_and_readout(self):
        F,Q=transition(.5,100,200)
        self.assertTrue(np.linalg.eigvalsh(Q).min()>0)
        m,s=kalman_prediction(self.obs,1,1,1,10)
        self.assertAlmostEqual(m,275,delta=2)
        self.assertGreater(s,10)
        np.testing.assert_allclose((m,s),kalman_prediction(self.obs,1,1000,1,10),atol=1e-9)
if __name__=='__main__':unittest.main()
