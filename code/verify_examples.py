"""Cross-check analytic examples and printed numerical summaries against fresh outputs."""
from collections import Counter
import csv
from fractions import Fraction as Q
import json
from math import comb, isclose, sqrt

import numpy as np
import sympy as sp

from correlated_certificate import certify
from output_paths import OUTPUT_ROOT
from run_validation import prox


def analytic_examples():
    # An integer array can have a fractional output. A tiny exterior residual
    # must still select its correct direction.
    assert np.array_equal(prox([1, 0], 1, 2, 1.5), [.5, 0])
    tiny = np.finfo(float).tiny
    center = np.array([np.nextafter(tiny, np.inf), 0])
    assert np.array_equal(prox(center, tiny, 1, 1), center)

    # Section 3: singleton contact and the first nonzero coefficient of its value gap.
    b = sp.symbols("b", real=True)
    slack = sp.sqrt(1 + 3*(1-b)**2) - 2*(1-b) - b/2
    second = sp.diff(slack, b, 2).subs(b, 0)
    assert slack.subs(b, 0) == sp.diff(slack, b).subs(b, 0) == 0
    assert second == sp.Rational(3, 8)
    r, step = sp.Rational(1, 4), sp.Rational(1, 2)
    assert sp.simplify(r * (r/step**2)**2 / (2*second)) == sp.Rational(1, 3)

    # Two equal-weight Euclidean blocks reduce radially to their lengths.
    a = sp.Matrix([3, 4])/5
    bvec = sp.Matrix([-4, 3])/5
    assert a.dot(a) == bvec.dot(bvec) == 1 and a.dot(bvec) == 0
    q = sp.Rational
    lam, alpha = q(1, 4), q(3, 5)
    y1 = (1-lam)*a/10 + lam*a/2
    y2 = lam*4*bvec/5
    assert y1.norm() == y2.norm() == q(1, 5)
    assert lam*alpha - (lam-y1.norm()) == q(1, 10)
    assert 4*bvec.norm()/5 - (1-alpha) == q(2, 5)
    tie = certify([[1, 0], [0, 1]], ["3/5"]*2, 1, "3/5", "1/2", "1/2")
    assert tie["global_indices"] == (0, 1) and tie["optimal_value"] == Q(-1, 50)

    # Sections 5.4 and 5.8: singular K_{4,4} and the flat ray at zero margin.
    H = sp.eye(8)
    for i in range(4):
        for j in range(4, 8):
            H[i, j] = H[j, i] = q(1, 4)
    assert H.eigenvals() == {0: 1, 1: 6, 2: 1}
    assert 1-q(1,4)*(2**2-1) == q(1,4)
    cutoff = 1-sp.sqrt(2)/2
    for i, j in ((0, 1), (0, 4)):
        S = [i, j]
        v = (sp.eye(2)-cutoff*H.extract(S,S)).inv() * (sp.ones(2,1)*q(3,10))
        gap = sp.simplify(v.dot(v)-q(9,25))
        assert (gap == 0 if j == 1 else gap > 0)
    t = sp.symbols("t", nonnegative=True)
    one = sp.ones(4, 1)
    assert (4*sp.eye(4)-one*one.T)*one == sp.zeros(4, 1)
    assert -3*t + 4*t - q(1,2)*2*t == 0

    # Section 7.3: the fixed-observation shared-sensor window, including equality.
    radius = Q(1, 10) / Q(26, 25)
    denominator = Q(3,5)-1 + abs(Q(4,5)-radius/25)
    assert radius == Q(5,52) and radius/denominator == Q(25,103)
    z = Q(1,5)
    A, edge = 1-z*Q(26,25), z/25
    det = A*A-edge*edge
    polynomial = (A/2+edge/5)**2 + (edge/2+A/5)**2 - Q(3,5)**2*det**2
    assert polynomial == Q(836773,19531250)
    assert Q(25,102)>radius/denominator==Q(25,103)>Q(25,104)

    # Section 7.4: exact excess/budget ratio and its one-sided limit.
    step = sp.symbols("step", positive=True)
    budget = (step-q(1,4))/(25*step)
    retaining = ((2*step/5)**2-q(1,100))/(2*step)
    assert sp.simplify(retaining/budget - (2*step+q(1,2))) == 0


def read_json(name):
    return json.loads((OUTPUT_ROOT/"results"/name).read_text())


def run():
    analytic_examples()
    gram = read_json("gram_check.json")
    assert (gram["instances"],gram["full_sign_patterns"],gram["spectral_poles_rejected"],
            gram["critical_points"],gram["proximal_membership_checks"],
            gram["all_start_pair_checks"]) == (19,1034,2502,202,606,57)
    assert gram["objective_order"] == {"above":175,"equal":27,"below":0}
    diagonal = read_json("diagonal.json")
    assert diagonal["instances"] == 280 and diagonal["all_start_passes"] == 74
    assert round(diagonal["tied_diagonal_example"]["threshold_approximation"],5) == 0.49746
    planted = read_json("independent_fixtures.json")
    assert len(planted["one_in_three_exact_vertices"]) == 16
    ordered = planted["ordered_pair_test"]
    assert (ordered["cases"],ordered["ordered_pairs_including_ties"]) == (489,1222)
    assert round(ordered["nearest_boundary_fraction"],6) == 0.999528
    boundary = read_json("pair_proof_checks.json")
    assert (boundary["admissible_multisupport_comparisons"],boundary["survivors"]) == (3912,1984)
    struct = read_json("structured_sets.json")
    assert struct["tests_run"] == 24 and struct["successful"]
    with (OUTPUT_ROOT/"results/random_certificates.csv").open(newline="") as f:
        random_rows = list(csv.DictReader(f))
    assert len(random_rows) == 192 and all(int(r["unresolved_float"]) == 0 for r in random_rows)
    for family, expected in [("nonnegative",(1326,199,12)),("mixed",(1340,263,8))]:
        rows = [r for r in random_rows if r["family"] == family]
        assert len(rows) == 96
        assert (sum(int(r["admissible_supports"]) for r in rows),
                sum(int(r["surviving_supports"]) for r in rows),
                sum(r["all_start_certified"]=="True" for r in rows)) == expected

    ex = read_json("experiments.json")
    assert len(ex["benchmarks"]) == 11
    for row in ex["benchmarks"]:
        assert row["pairs"] == comb(row["n"],2)
    assert [r["exhaustive_count"] for r in ex["benchmarks"] if "exhaustive_count" in r] == [247,1002,28]
    assert [r["eligible"] for r in ex["gaussian"]] == [
        [74,0,0],[100,0,0],[100,0,0],[100,86,0],[100,100,0],[100,100,0],[100,100,94]]
    signed = read_json("signed_sensors.json")
    assert [(r["step"],r["surviving"]) for r in signed] == [("11/20",["1,2"]),("3/5",[])]
    assert Q(signed[0]["squared_norms"]["1,2"]) < Q(9,25) < Q(signed[1]["squared_norms"]["1,2"])
    draws = read_json("sensor_draws.json")
    for n, expected in [(16,(21,9,0,30)),(64,(22,27,0,11)),(96,(26,29,0,5))]:
        counts = Counter()
        for row in draws:
            if row["dimension"] != n:
                continue
            label = row["status"]
            if label != "outside_hypotheses":
                assert row["global_indices"] == [row["source"]]
            counts[row["witness"]["kind"] if label=="stationary_witness" else label] += 1
        assert tuple(counts[k] for k in ("outside_hypotheses","axis","pair","global")) == expected

    outputs = read_json("validation_summary.json")
    cycle = outputs["cycle"]["paths"]
    assert cycle["variable"]["identified_at"] == cycle["gradient_error"]["identified_at"] == 3
    assert isclose(cycle["gradient_error"]["final_gap"],1.09e-10,rel_tol=.005)
    assert isclose(cycle["gradient_error"]["distance_to_global"],1.48e-5,rel_tol=.005)
    value = outputs["value_error"]
    assert value["k"] == 22 and isclose(value["model_excess"],1.86e-9,rel_tol=.005)
    assert isclose(value["off_axis"],3.73e-9,rel_tol=.005)
    assert len(outputs["published"]) == 6
    for row in outputs["published"]:
        stays = row["method"] == "pDCA" or row["step"] == .27
        expected = (.2,0,.2) if stays else (1.2-1/sqrt(2),0,0)
        assert all(abs(row[k]-v) < 1e-10 for k,v in zip(("x1","x2","x3"),expected))
        assert round(row["objective"],6) == (.202944 if stays else .121472)
    print("Analytic examples, exact counts, sensor tables and trajectory endpoints agree.")


if __name__ == "__main__":
    run()
