from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import quad
import yaml

from priorlens import epss
from priorlens.methods import lin_kl as lin
from priorlens.core import DefinitionError
from priorlens.execution.experiments import resolved_tasks
from priorlens.models.builtin import BuiltinModel

ROOT = Path(__file__).resolve().parents[1]


class LinKLTests(unittest.TestCase):
    def test_tie_and_aggregation_order(self):
        m=np.array([-3,-1,0,1,2])
        sel,_,_=lin.reduce_bank(m,np.array([[0,0,2,0,0],[1,0,0,2,1],[1,0,1,0,2]]))
        np.testing.assert_array_equal(sel,[0,0,0])
        split,_,pooled=lin.reduce_bank([-2,0,2],np.array([[0.,1.,0.]]))
        self.assertEqual((split[0],pooled),(0,0))
        sel,_,pooled=lin.reduce_bank([-1,0,1],np.array([[1,3,0],[1,3,0],[0,2,10]]))
        self.assertEqual(sel.mean(),1/3)
        self.assertEqual(pooled,-1)

    def test_three_conjugates_against_integrated_log_density_ratios(self):
        cases=[("normal_known",[-1,1,0],[-2,.1,.3,.5,1],dict(family="normal",mean=.8,sd=.5)),
               ("poisson_gamma",[2,4,1],[1,0,3,4,0],dict(family="gamma",shape=2,rate=.8)),
               ("beta_binomial",[1,0,1],[0,1,1,0,1],dict(family="beta",a=3,b=2))]
        for name,x,y,prior in cases:
            model=BuiltinModel(name,trials=1,sigma=1.3)
            base=dict(family="jeffreys")
            measure=lambda vals,pr:model.optimized(model.validate_data({"y":vals}),pr).rv
            p=measure(x,base)
            grid=np.arange(-2,3)
            loss=lin.loss_bank(model,prior,lin.posterior(model,base,len(x),sum(x)),
                               np.cumsum(y)[None,:],grid,n=len(x))[0]
            for m,d in zip(grid,loss):
                q=measure(y[:len(x)-m],prior)
                def integrand(t):
                    return p.pdf(t)*(p.logpdf(t)-q.logpdf(t))
                integral=quad(integrand,*p.support(),epsabs=1e-9)[0]
                self.assertAlmostEqual(d,integral,places=7)

    def test_public_yaml_and_grid(self):
        cfg=ROOT/"examples/easy/lin/poisson.yaml"
        path=epss(config=cfg)
        pooled=epss(config=cfg,lin_aggregation="average_then_select")
        for key in lin.ORDERS:
            self.assertEqual(path[key][0],pooled[key][0])
        self.assertEqual(path.epss[0],path.select_then_average[0])
        self.assertEqual(pooled.epss[0],path.average_then_select[0])
        for grid in ([0,200],[-1,0,0]):
            with self.assertRaises(ValueError): epss(config=cfg,candidates=grid)
        with self.assertRaises(ValueError): epss(config=cfg,lin_aggregation="median")

    def test_manifest_paths_are_paired(self):
        spec=yaml.safe_load((ROOT/"tests/fixtures/clarke_central_smoke.yaml").read_text())
        spec["methods"]=[dict(id=order,preset="lin_kl_predictive",paths=12,lin_aggregation=order)
                         for order in lin.ORDERS]
        spec["candidates"].update(meaning="informative_fresh_size_reduction",values=[-2,0,2])
        tasks=resolved_tasks(spec)
        self.assertEqual(len(tasks),4)
        self.assertEqual(len({task["seed"] for task in tasks}),1)
        spec["candidates"]["values"]=[0,3]
        with self.assertRaises(DefinitionError): resolved_tasks(spec)

    def test_extended_bank_and_prior_only_against_gaussian_formula(self):
        model=BuiltinModel("normal_known")
        n=3
        data={"y":[-.2,.4,1.]}
        base=dict(family="flat")
        info=dict(family="normal",mean=.7,sd=.8)
        p,totals=lin.predictive_totals(model,data,base,4,42,size=n+20)
        grid=np.array([-20,0,n])
        self.assertEqual(totals.shape,(4,23))
        losses=lin.loss_bank(model,info,p,totals,grid,n=n)
        for j,m in enumerate(grid):
            k=n-m
            v=1/(1/.8**2+k)
            mean=v*(.7/.8**2+(totals[:,k-1] if k else 0))
            oracle=.5*(np.log(v/p[1])+(p[1]+(p[0]-mean)**2)/v-1)
            np.testing.assert_allclose(losses[:,j],oracle)
