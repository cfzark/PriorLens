"""Regression checks for the scalar updates shared by CP, Lin and fitted models."""
import unittest
import numpy as np
from priorlens.models.builtin import BuiltinModel
from priorlens.models.scalar_conjugacy import posterior_law, posterior_parameters
from priorlens.core import InadmissiblePosterior


class ScalarUpdates(unittest.TestCase):
    def test_normal_fitted_and_sufficient_statistic_conventions(self):
        model = BuiltinModel("normal_known", sigma=1.7)
        prior = dict(family="normal", mean=.3, sd=.7)
        n, total = 7, 4.1
        var = 1 / (1/.7**2 + n/1.7**2)
        mean, variance = posterior_parameters(model, prior, n, total)
        self.assertEqual((mean, variance), (((1/.7**2)*.3 + total/1.7**2)*var, var))
        fitted = posterior_law(model, prior, n, total, observed_mean=total/n)
        self.assertEqual(fitted.mean(), var * (n*(total/n)/1.7**2 + .3/.7**2))
        with self.assertRaises(InadmissiblePosterior):
            posterior_parameters(model, {"family":"flat"}, 0, 0)

    def test_beta_noninteger_prior_preserves_each_accumulation_order(self):
        model = BuiltinModel("beta_binomial", trials=1)
        n, total = np.array([9, 20]), np.array([9, 19])
        prior = dict(family="beta", a=.25, b=.1)
        _, fitted = posterior_parameters(model, prior, n, total)
        _, lin = posterior_parameters(model, prior, n, total, failures_first=True)
        np.testing.assert_array_equal(fitted, (.1+n)-total)
        np.testing.assert_array_equal(lin, (n-total)+.1)
        self.assertFalse(np.array_equal(fitted,lin))
