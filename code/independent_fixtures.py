"""Constructed numerical checks for the pair and complexity results. All critical-support and vertex comparisons are rational."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from output_paths import OUTPUT_ROOT
from random import Random
import json
import sympy as sp


def pairs():
    rng = Random(19371126)
    out = Counter()
    min_gap, max_margin_ratio = F(1), F(0)
    for n in range(3, 11):
        for sample in range(75):
            # Exact rational points on the Euclidean sphere, including flat ties.
            tt = [F(rng.randint(14, 24), 12*n) for _ in range(n-1)]
            if sample % 10 == 0:
                tt = [F(2,n+1)]*(n-1)
            den = 1 + sum(t*t for t in tt)
            u = [2*t/den for t in tt] + [(2-den)/den]
            assert min(u)>0 and sum(v*v for v in u)==1
            z = rng.choice([F(1,40), F(1,8), F(3,10), F(9,20)])
            hdiag = [F(rng.randint(15,21), 16) for _ in u]
            hmin = min(hdiag)
            # Pick the coupling magnitude using the margin of the uncoupled problem.
            d0 = min(v*(1-z*h) for v,h in zip(u,hdiag))
            cap = min(hmin/(1/d0**2-1),hmin/(n-1))*rng.choice([F(2,5),F(3,4),F(19,20),F(99,100)])
            H = [[F(0)]*n for _ in u]
            for i in range(n):
                H[i][i]=hdiag[i]
                for j in range(i):H[i][j]=H[j][i]=rng.choice([-cap,cap])
            d=[u[i]-z*sum(H[i][j]*u[j] for j in range(n)) for i in range(n)]
            if min(d)<=0 or max(d)>=1 or hmin<=cap*(1/min(d)**2-1):continue
            # Strict descent for the planted root is stronger than the support requirement.
            assert z*max(sum(abs(a) for a in row) for row in H)<1
            assert sum(a*a for a in d)<1
            out['cases']+=1;out[f'dimension_{n}']+=1
            max_margin_ratio = max(max_margin_ratio,cap*(1/min(d)**2-1)/hmin)
            cutoff = sorted(u)[1]
            winners = [i for i in range(n) if u[i]<=cutoff]
            for i,j in combinations(winners,2):
                if sorted((u[i],u[j]))!=sorted(u)[:2]:continue
                a,b,q = 1-z*H[i][i],1-z*H[j][j],z*H[i][j]
                det = a*b-q*q
                score = ((b*d[i]+q*d[j])**2+(q*d[i]+a*d[j])**2)/det**2
                assert score<1
                min_gap=min(min_gap,1-score);out['ordered_pairs_including_ties']+=1
    return dict(out,min_pair_squared_norm_gap=float(min_gap),nearest_boundary_fraction=float(max_margin_ratio))


def sat_gap():
    # Independently enumerate vertices exactly, for every formula using a subset
    # of the four possible three-distinct-variable monotone triples in n=4.
    n=4;d=5; clauses=list(combinations(range(1,d),3))
    rows=[tuple(int(i==j) for j in range(d)) for i in range(d)]
    rows.extend(tuple(2*int(j==0 or j in c) for j in range(d)) for c in clauses)
    # Cache all vertices of all row subsets, labeled by rows required and violated.
    sets=[F(0)]*16
    for I in combinations(range(len(rows)),d):
        A=sp.Matrix([rows[i] for i in I]);det=A.det()
        if not det:continue
        inv=A.inv();required=sum(1<<(i-d) for i in I if i>=d)
        for signs in product((-1,1),repeat=d-1):
            z=tuple(F(e) for e in inv*sp.Matrix((1,)+signs))
            if max(map(abs,z))>1:continue
            forbidden=sum(1<<i for i,C in enumerate(clauses) if abs(2*(z[0]+sum(z[j] for j in C)))>1)
            radius=sum(v*v for v in z)
            for mask in range(16):
                if mask&required==required and not mask&forbidden:sets[mask]=max(sets[mask],radius)
    out=[]
    for mask,rad2 in enumerate(sets):
        sat=any(all(sum(x[j-1] for j in C)==1 for i,C in enumerate(clauses) if mask>>i&1) for x in product((0,1),repeat=n))
        assert (sat and rad2==d) or (not sat and rad2<=d-F(1,8));out.append([mask,sat,str(rad2)])
    return out

if __name__ == '__main__':
    results = {'ordered_pair_test': pairs(), 'one_in_three_exact_vertices': sat_gap()}
    target = OUTPUT_ROOT/'results/independent_fixtures.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results,indent=2)+'\n')
    print('Checked the planted higher-support roots and all four-variable clause subsets.')
