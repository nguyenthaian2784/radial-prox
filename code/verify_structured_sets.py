"""Deterministic regression/identity checks for complete structured proximal sets.

These checks do not turn finite sampling or floating-point calculations into a
proof of a mathematical theorem. The exact Max-Cut identity uses integer sums.
"""
from output_paths import OUTPUT_ROOT
import itertools
import json
import platform
import unittest
import numpy as np
import scipy
from proximal_sets import *



class CompleteSetTests(unittest.TestCase):
    def test_invalid_parameter_domains(self):
        for bad in [[],[0.,0.],[.2,1.],[1.,-.1]]:
            with self.assertRaises(ValueError):owl_prox_dc(bad,1,.5,np.zeros(len(bad)))
        for lam,alpha in [(0,.5),(-1,.5),(1,-.2),(np.inf,.5),(1,np.nan)]:
            with self.assertRaises(ValueError):owl_prox_dc([1.,.5],lam,alpha,[0.,0.])
        for k in [0,3,1.5,True]:
            with self.assertRaises(ValueError):ksupport_norm(k,[1.,2.])
        with self.assertRaises(ValueError):latent_group_prox_interior([[0],[2]],1,1.2,np.zeros(3))

    def test_convex_limit_and_convex_zero_step(self):
        np.testing.assert_allclose(owl_prox([1.,1.,1.],.5,[3.,1.,-2.]),[2.5,.5,-1.5])
        np.testing.assert_array_equal(owl_prox([1.,.6,.2],0,[3.,1.,-2.]),[3.,1.,-2.])
        for y in [np.array([.1,.2]),np.array([1.,.3]),np.array([2.,3.])]:
            r=owl_prox_dc([1.,1.],1,0,y)
            self.assertEqual(r.cardinality,1)
            np.testing.assert_allclose(r.select(),np.sign(y)*np.maximum(np.abs(y)-1,0))

    def test_boundary_alpha_zero_is_a_complete_singleton(self):
        r=owl_prox_dc([1.,0.,0.],1,0,[.6,-.4,0.])
        self.assertEqual(r.regime,"boundary");self.assertEqual(r.cardinality,1)
        np.testing.assert_array_equal(r.finite_points()[0],np.zeros(3))
        self.assertTrue(r.contains(np.zeros(3)))

    def test_boundary_linf_full_arc(self):
        y=np.array([.6,-.4,0.]);w=np.array([1.,0.,0.])
        r=owl_prox_dc(w,1,.8,y)
        self.assertIsNone(r.cardinality)
        for t in np.linspace(-1,1,101):
            x=r.from_direction([1.,-1.,t]);self.assertTrue(r.contains(x))
            self.assertAlmostEqual(objective(lambda z:owl_norm(w,z),.8,1,y,x),r.minimum,places=12)
        with self.assertRaises(ValueError):r.from_direction([1.,-1.,1.5])
        with self.assertRaises(ValueError):r.finite_points()

    def test_boundary_l1_full_quadrant_arc(self):
        r=owl_prox_dc([1.,1.],1,.7,[1.,1.])
        self.assertIsNone(r.cardinality)
        for theta in np.linspace(0,np.pi/2,31):
            self.assertTrue(r.contains(.7*np.array([np.cos(theta),np.sin(theta)])))
        self.assertFalse(r.contains(.7*np.array([-1.,0.])))
        unique=owl_prox_dc([1.,1.],1,.7,[1.,.2])
        self.assertEqual(unique.cardinality,1)
        np.testing.assert_allclose(unique.select(),[.7,0.])

    def test_near_boundary_is_not_snapped(self):
        r=owl_prox_dc([1.,1.],1,.7,[1.-1e-13,.2])
        self.assertEqual(r.regime,"interior");self.assertEqual(r.cardinality,1)
        r=owl_prox_dc([1.,1.],1,.7,[1.+1e-13,.2])
        self.assertEqual(r.regime,"exterior");self.assertEqual(r.cardinality,1)

    def test_signed_owl_exterior_below_one_ulp(self):
        for epsilon in (2.**-53, 2.**-54, np.nextafter(0.,1.)):
            for sign in (-1.,1.):
                y=np.array([sign*epsilon,-1.])
                result=owl_prox_dc([1,0],1,1,y)
                self.assertEqual((result.regime,result.cardinality),("exterior",1))
                expected=(1/np.sqrt(2)+epsilon/2)*np.array([sign,-1.])
                np.testing.assert_allclose(result.select(),expected,atol=0,rtol=3e-16)
        true_boundary=owl_prox_dc([1,0],1,1,[1,0])
        self.assertEqual(true_boundary.regime,"boundary")
        self.assertIsNone(true_boundary.cardinality)
        self.assertTrue(true_boundary.contains([1,0]))
        self.assertTrue(true_boundary.contains(np.ones(2)/np.sqrt(2)))

    def test_owl_exact_interior_branch_and_zero_radius(self):
        y=[1.-2.**-53, 2.**-54]
        result=owl_prox_dc([1,0],1,1,y)
        self.assertEqual((result.regime,result.cardinality),("interior",1))
        np.testing.assert_allclose(result.select(),np.ones(2)/np.sqrt(2),rtol=3e-16)
        self.assertEqual(owl_prox_dc([1,1],1,.5,[.5,.5]).radius,0)

    def test_exponential_set_has_a_compact_description(self):
        n=20;w=np.r_[1.,np.zeros(n-1)]
        r=owl_prox_dc(w,1,.8,np.zeros(n))
        self.assertEqual(r.cardinality,2**n)
        self.assertTrue(r.contains(r.select()))
        with self.assertRaises(ValueError):r.finite_points(max_points=1000)
        self.assertAlmostEqual(r.radius,.8-1/np.sqrt(n))

    def test_interior_cutoff_and_zero_sign_ties(self):
        y=np.array([.3,0.,0.]);w=[1.,0.,0.]
        r=owl_prox_dc(w,1,.8,y)
        self.assertEqual(r.cardinality,4)
        for x in r.finite_points():
            self.assertTrue(r.contains(x));self.assertGreater(x[0],0)
            self.assertAlmostEqual(objective(lambda z:owl_norm(w,z),.8,1,y,x),r.minimum,places=12)
        self.assertFalse(r.contains(np.array([r.radius,0.,0.])))

    def test_interior_ties_between_support_sizes(self):
        w=np.array([1.,np.sqrt(2)-1])
        r=owl_prox_dc(w,1,1.2,np.zeros(2),tie_tol=1e-14)
        self.assertEqual(r.cardinality,8)
        self.assertEqual({np.count_nonzero(x) for x in r.finite_points()},{1,2})
        for x in r.finite_points():
            self.assertAlmostEqual(objective(lambda z:owl_norm(w,z),1.2,1,np.zeros(2),x),r.minimum,places=12)

    def test_atom_domain_and_redundant_zero(self):
        atoms=np.vstack([np.eye(2),-np.eye(2),np.zeros((1,2))])
        delta,directions=interior_radius_from_atoms(atoms,1,[.3,.2])
        self.assertAlmostEqual(delta,.7);np.testing.assert_allclose(directions,[[1.,0.]])
        for y in [[1.,0.],[1.1,0.]]:
            with self.assertRaises(ValueError):prox_set_interior(atoms,1,.8,y)
        with self.assertRaises(ValueError):prox_set_interior([[1.,0.],[-1.,0.]],1,.8,[0.,0.])
        with self.assertRaises(ValueError):prox_set_interior([[1.,0.],[0.,1.],[1.,1.]],1,.8,[0.,0.])

    def test_asymmetric_gauge_atoms(self):
        y=np.array([0.]);r=prox_set_interior([[-1.],[2.]],1,.7,y)
        np.testing.assert_allclose(r.select(),[.2])
        gauge=lambda x:float(x[0]/2 if x[0]>=0 else -x[0])
        self.assertAlmostEqual(objective(gauge,.7,1,y,r.select()),-.02)
        self.assertAlmostEqual(r.minimum,-.02)

    def test_ksupport_norm_exact_cases(self):
        for x in [np.zeros(4),np.array([3.,-1.,2.,0.]),np.ones(4)]:
            self.assertAlmostEqual(ksupport_norm(1,x),np.abs(x).sum())
            self.assertAlmostEqual(ksupport_norm(len(x),x),np.linalg.norm(x))
        self.assertAlmostEqual(ksupport_norm(2,[3.,1.,1.]),np.sqrt(13))
        self.assertAlmostEqual(ksupport_norm(2,[1.,1.,1.]),3/np.sqrt(2))

    def test_ksupport_zero_data_continuum(self):
        r=ksupport_prox_interior(2,.7,1.4,np.zeros(4))
        self.assertIsNone(r.cardinality)
        self.assertAlmostEqual(r.radius,.28)
        for u in [[.6,.8,0.,0.],[0.,0.,-1.,0.],[0.,.6,0.,-.8]]:
            x=r.from_direction(u);self.assertTrue(r.contains(x))
            self.assertAlmostEqual(objective(lambda z:ksupport_norm(2,z),1.4,.7,np.zeros(4),x),r.minimum,places=12)
        with self.assertRaises(ValueError):r.from_direction([1.,1.,1.,0.])
        l1=ksupport_prox_interior(1,1,1.2,np.zeros(4))
        self.assertEqual(l1.cardinality,8)

    def test_ksupport_ties_and_large_lazy_enumeration(self):
        y=np.array([.4,.4,.4,0.]);r=ksupport_prox_interior(2,1,.8,y)
        self.assertEqual(r.cardinality,3)
        for x in r.finite_points():
            self.assertTrue(r.contains(x))
            self.assertAlmostEqual(objective(lambda z:ksupport_norm(2,z),.8,1,y,x),r.minimum,places=12)
        big=ksupport_prox_interior(10,1,1.2,np.ones(20)*.02)
        self.assertEqual(big.cardinality,math.comb(20,10))
        with self.assertRaises(ValueError):big.finite_points(max_points=1000)
        self.assertTrue(big.contains(big.select()))

    def test_latent_norm_has_an_algebraic_certificate(self):
        rng=np.random.default_rng(9125)
        for x in list(rng.normal(size=(100,3)))+[np.array([0.,2.,0.]),np.zeros(3)]:
            denominator=abs(x[0])+abs(x[2])
            t=x[1]*abs(x[0])/denominator if denominator else 0.
            decomposition_value=np.hypot(x[0],t)+np.hypot(x[1]-t,x[2])
            self.assertAlmostEqual(latent_two_overlap_norm(x),decomposition_value,places=12)

    def test_latent_ties_overlap_and_zero_data(self):
        groups=[[0,1],[1,2]];y=np.array([.3,.4,.3])
        r=latent_group_prox_interior(groups,1,.8,y)
        self.assertEqual(r.cardinality,2)
        for x in r.finite_points():
            self.assertAlmostEqual(objective(latent_two_overlap_norm,.8,1,y,x),r.minimum,places=12)
        shared=latent_group_prox_interior(groups,1,.8,[0.,.4,0.])
        self.assertEqual(shared.cardinality,1)
        nearby=latent_group_prox_interior(groups,1,.8,[1e-13,.4,1e-13])
        self.assertEqual(nearby.cardinality,2)  # do not merge distinct nearby directions
        zero=latent_group_prox_interior(groups,1,1.2,np.zeros(3))
        self.assertTrue(zero.contains(zero.from_direction([.6,.8,0.])))
        self.assertTrue(zero.contains(zero.from_direction([0.,.6,.8])))
        with self.assertRaises(ValueError):zero.from_direction([1.,0.,1.])

    def test_spectral_zero_data_independent_factors(self):
        r=spectral_ksupport_prox_interior(1,.7,1.4,np.zeros((2,2)))
        off_diagonal=np.array([[0.,1.],[0.,0.]])
        self.assertTrue(r.contains(r.from_direction(off_diagonal)))
        u=np.array([.6,.8]);v=np.array([-.8,.6]);x=r.from_direction(np.outer(u,v))
        self.assertAlmostEqual(objective(lambda z:spectral_ksupport_norm(1,z),1.4,.7,np.zeros((2,2)),x),r.minimum,places=12)
        with self.assertRaises(ValueError):r.from_direction(np.eye(2))

    def test_spectral_cutoff_ties_are_not_one_fixed_svd(self):
        Y=.4*np.eye(3);r=spectral_ksupport_prox_interior(1,1,.8,Y)
        self.assertIsNone(r.cardinality)
        for u in [np.array([1.,0.,0.]),np.array([.6,.8,0.]),np.ones(3)/np.sqrt(3)]:
            x=r.from_direction(np.outer(u,u));self.assertTrue(r.contains(x))
            self.assertAlmostEqual(objective(lambda z:spectral_ksupport_norm(1,z),.8,1,Y,x),r.minimum,places=12)
        with self.assertRaises(ValueError):r.from_direction(np.outer([1.,0.,0.],[0.,1.,0.]))
        q=spectral_ksupport_prox_interior(2,1,.8,.3*np.eye(3))
        u=np.ones(3)/np.sqrt(3);projector=np.eye(3)-np.outer(u,u)
        self.assertTrue(q.contains(q.from_direction(projector)))

    def test_spectral_distinct_cutoff(self):
        Y=np.diag([.5,.3,.1]);r=spectral_ksupport_prox_interior(2,1,.8,Y)
        self.assertEqual(r.cardinality,1)
        x=r.select();self.assertTrue(r.contains(x))
        self.assertAlmostEqual(objective(lambda z:spectral_ksupport_norm(2,z),.8,1,Y,x),r.minimum,places=12)

    def test_owl_homogeneity_and_attained_values(self):
        rng=np.random.default_rng(1245)
        for _ in range(160):
            w=np.sort(rng.uniform(.1,1,4))[::-1];lam=rng.uniform(.2,2);alpha=rng.uniform(0,2)
            y=rng.normal(size=4)*rng.choice([.1,2.]);scale=rng.uniform(.2,4)
            r=owl_prox_dc(w,lam,alpha,y);s=owl_prox_dc(w,scale*lam,alpha,scale*y)
            x=r.select();self.assertTrue(r.contains(x))
            np.testing.assert_allclose(s.select(),scale*x,rtol=1e-10,atol=1e-11)
            self.assertAlmostEqual(objective(lambda z:owl_norm(w,z),alpha,lam,y,x),r.minimum,places=10)

    def test_exact_integer_maxcut_identity(self):
        rng=np.random.default_rng(2225)
        checked=0
        for n in range(2,6):
            all_edges=list(itertools.combinations(range(n),2))
            for _ in range(5):
                selected=rng.choice(len(all_edges),size=min(len(all_edges),4),replace=False)
                edges=[all_edges[i] for i in selected];m=len(edges)
                cut=max(sum(s[i]!=s[j] for i,j in edges) for s in itertools.product([-1,1],repeat=n))
                norm_sq=max(sum((s[i]-s[j]+t[e])**2 for e,(i,j) in enumerate(edges))
                            for s in itertools.product([-1,1],repeat=n)
                            for t in itertools.product([-1,1],repeat=m))
                self.assertEqual(norm_sq,8*cut+m);checked+=1
        self.assertEqual(checked,20)

    def test_local_search_is_not_a_global_certificate(self):
        r=local_multistart_diagnostic(lambda x:float(np.abs(x).sum()),.5,1,np.zeros(2),starts=1,
                                     seed=9,known_candidates=[np.zeros(2)])
        self.assertFalse(r["global_certificate"])
        self.assertLessEqual(r["best_observed_value"],0.)


if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(CompleteSetTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    out=OUTPUT_ROOT/"results";out.mkdir(parents=True, exist_ok=True)
    summary={"tests_run":result.testsRun,"failures":len(result.failures),
             "errors":len(result.errors),"successful":result.wasSuccessful(),
             "environment":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
             "scope":"Floating-point regressions plus exact integer checks of 20 small Max-Cut identities; not a formal proof checker."}
    (out/"structured_sets.json").write_text(json.dumps(summary,indent=2)+"\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)
