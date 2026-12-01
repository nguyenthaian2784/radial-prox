"""Exact checks accompanying the pair-witness theorem. Run with Python 3.12 and SymPy.

For the three small sizes the outward-rounded boxes cover the *entire* ordered
component domain. Random Gram trials below are independent supplementary tests.
"""
from fractions import Fraction as Q
from itertools import combinations
import json
from output_paths import OUTPUT_ROOT
from math import isqrt
from random import Random

import sympy as sp


def ceil_sqrt(n):
    return isqrt(n) if isqrt(n)**2 == n else isqrt(n) + 1


def check_boxes(m, scale=128):
    # i,j are floor(scale*a), floor(scale*b), including lower box edges.
    k = isqrt(m * scale**2)
    count = 0
    for i in range(scale):
        for j in range(i, scale):
            if i*i + (m-1)*j*j > scale**2:
                continue
            count += 1
            a_high, b_high = i+1, j+1
            t_high = ceil_sqrt(a_high**2 + b_high**2)
            r_high = ceil_sqrt((m-2) * (scale**2-i*i-j*j))
            center_min = k+i+j
            axis_min = k+j
            # C, D squared, and E. All comparisons are integer and strict.
            assert t_high * (center_min+r_high) < scale*center_min
            assert (a_high**2*axis_min**2 + b_high**2*(axis_min+r_high)**2
                    < scale**2*axis_min**2)
            assert b_high * (axis_min+a_high+r_high) < scale*axis_min
    return count


def score(H, d, ell, indices):
    """Squared resolvent norm through rational elimination on an SPD block."""
    k = len(indices)
    rows = [[Q(int(i == j)) - ell*H[i][j] for j in indices] + [d[i]] for i in indices]
    for col in range(k):
        pivot = rows[col][col]
        assert pivot > 0
        rows[col] = [v/pivot for v in rows[col]]
        for row in range(k):
            if row != col:
                factor = rows[row][col]
                rows[row] = [u-factor*v for u, v in zip(rows[row], rows[col])]
    return sum(row[-1]**2 for row in rows)


def pair_score(H, d, ell, indices):
    i,j = indices
    a = 1-ell*H[i][i]
    b = 1-ell*H[j][j]
    q = ell*H[i][j]
    det = a*b-q*q
    assert det > 0
    return ((b*d[i]+q*d[j])**2 + (q*d[i]+a*d[j])**2)/det**2


def check_gram():
    rng = Random(27112026)
    counted = passed = surviving = 0
    for n, kappa in ((3,Q(9,5)), (4,Q(21,10)), (5,Q(23,10)), (6,Q(5,2)), (7,Q(27,10))):
        for trial in range(6):
            # These are the sign-transformed Gram data. Strict diagonal
            # dominance ensures positive definiteness, even near mu=0.
            cap = [Q(1,2),Q(99,100),Q(999,1000)][trial % 3] / (kappa**2-1)
            H = [[Q(i==j) for j in range(n)] for i in range(n)]
            for i,j in combinations(range(n),2):
                H[i][j] = H[j][i] = cap*Q(rng.randint(-10,10),10)
            H[0][1] = H[1][0] = -cap
            d = [1/kappa]+[Q(100+rng.randrange(3),100)/kappa for _ in range(n-1)]
            step_bound = max(sum(abs(x) for x in row) for row in H)
            for ratio in (Q(1,100),Q(1,4),Q(1,2),Q(9,10)):
                ell = ratio/step_bound
                pairs = {T: pair_score(H,d,ell,T) for T in combinations(range(n),2)}
                assert all(s == score(H,d,ell,T) for T,s in pairs.items())
                for size in range(3,n+1):
                    for S in combinations(range(n),size):
                        if sum(d[i]**2 for i in S) >= 1:
                            continue
                        counted += 1
                        if score(H,d,ell,S) <= 1:
                            surviving += 1
                            assert any(pairs[T] <= 1 for T in combinations(S,2))
                        else:
                            passed += 1
    return counted,surviving,passed


def check_other_claims():
    base = 2*(Q(2,5)/(1-Q(1,16)))**2
    hidden = 2*(Q(2,5)/(1-Q(3,4)*Q(1,16)))**2
    assert base == Q(2048,5625) and hidden == Q(32768,93025)
    assert hidden < Q(9,25) < base
    rho,s = sp.symbols('rho s', real=True)
    d,alpha = sp.Rational(1,5),sp.Rational(3,5)
    score_ray = (alpha-d*s)**2/(1+rho-rho*s**2)
    derivative = 2*(alpha-d*s)*(rho*alpha*s-d*(1+rho))/(1+rho-rho*s**2)**2
    assert sp.simplify(sp.diff(score_ray,s)-derivative) == 0
    transition = (6*sp.sqrt(2)-7)/4
    assert sp.simplify((score_ray.subs(s,1)-score_ray.subs(s,sp.sqrt(2))).subs(rho,transition)) == 0
    cutoff = sp.Rational(4,3)*(1-sp.sqrt(2)/3)
    assert cutoff < sp.Rational(3,4) < sp.Rational(4,5)
    assert sp.Rational(1,8) < transition < sp.Rational(1,2)
    r = Q(1,10)
    assert 2*r*r/(2*Q(1,4)**2) == Q(4,25)


if __name__ == '__main__':
    boxes = [check_boxes(m) for m in (3,4,5)]
    assert boxes == [3648,2543,1956]
    print('Interval boxes verified by size:', boxes, 'total', sum(boxes))
    checked, survivors, exclusions = check_gram()
    print('Admissible multisupport comparisons, survivors, exclusions:', (checked, survivors, exclusions))
    check_other_claims()
    result = {'boxes_by_size': dict(zip((3,4,5), boxes)), 'boxes_total': sum(boxes),
              'admissible_multisupport_comparisons': checked, 'survivors': survivors,
              'excluded_supports': exclusions, 'dense_query_example': True,
              'two_dimensional_transition': True, 'endpoint_slope': '4/25'}
    destination = OUTPUT_ROOT / 'results' / 'pair_proof_checks.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print('Dense lower bound, two-dimensional transition and endpoint slope verified.')
