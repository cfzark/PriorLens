import unittest
import numpy as np
from priorlens.inference import lupus_batch as batch
from priorlens.inference import lupus_logistic as lupus
from priorlens.replay.lupus_jones import run_source_path


class NumpyBatchTests(unittest.TestCase):
    def test_grouped_kernels_against_scalar(self):
        x = np.array([-1., 0., 1.5])
        n = np.array([[6, 2, 3], [4, 3, 5]])
        y = np.array([[0, 2, 1], [1, 2, 4]])
        points = np.array([[-2., 1.], [.3, 0.], [1., 3.]])
        prior = lupus.make_prior(0., 2., 2.5)
        args = prior.loc[None,:], prior.scale[None,:], [prior.df]
        ll = batch.batch_count_loglik(points,x,n,y)
        pp = np.stack((points, points+.1))
        lp = batch.batch_count_logposterior(pp,x,n,y,*args)
        modes = batch.batch_newton_modes(x,n,y,*args,np.zeros((2,2)))
        for i in range(2):
            np.testing.assert_allclose(ll[i], lupus.logistic_loglik_counts(points,x,n[i],y[i]),atol=1e-12)
            np.testing.assert_allclose(lp[i], lupus.log_posterior_counts(pp[i],x,n[i],y[i],prior),atol=1e-12)
            ref,_,_,_ = lupus.posterior_mode_covariance_counts(x,n[i],y[i],prior)
            self.assertTrue(modes['converged'][i])
            np.testing.assert_allclose(modes['modes'][i],ref,atol=2e-5)

    def test_former_native_jones_objectives_and_selections(self):
        d = lupus.lupus_patient_data()
        x,y = d['x_std'],d['y']
        counts = lupus.grouped_binomial_counts(x,y)
        p,b = lupus.make_prior(0,11.,2.5),lupus.make_baseline()
        r = run_source_path(x=x,y=y,prior=p,baseline=b,info_full=lupus.fit_logistic_posterior_counts(*counts,p),
            base_full=lupus.fit_logistic_posterior_counts(*counts,b),targets=['beta1','beta_joint'],
            m_grid=[0,1,3],seed=230,projections=8,execution_engine='numpy',gh_nodes=(21,31,41),
            tolerance=.001,sobol_power=13)
        # Frozen on the original kernel. Both branches, including non-winners.
        expected = [[.404583220817,.404583220817],[.831953798694,.194477589698],[.540443672686,.416306476262],
                    [.360508670171,.377596089147],[.708858260587,.267969347566],[.423608919010,.465061791140]]
        np.testing.assert_allclose([[d['positive_objective'],d['negative_objective']] for d in r['details']],
                                   expected,rtol=2e-5,atol=2e-6)
        self.assertEqual([r['selection'][t]['signed_m'] for t in ('beta1','beta_joint')],[-1,-1])
