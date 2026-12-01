"""Exact dense-Gram all-start certificate. Run with a JSON input file or '-'.

Input keys: H, c, tau, alpha, lower, upper. Use integer or quoted decimal or
fraction values. Add --window for a separate exact strict-window diagnostic.
Witness support indices are zero based. No floating-point decisions are used.
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations
import json
import sys

from diagonal_certificate import rational


@dataclass(frozen=True)
class GramData:
    H: tuple
    c: tuple
    tau: Q
    alpha: Q
    d: tuple
    gain: tuple
    winners: tuple
    value: Q
    upper: Q


def positive_matrix(matrix, strict):
    """Symmetric Schur pivots. At a zero PSD pivot its remaining row must vanish."""
    n = len(matrix)
    bounds = [row[i]-sum(abs(v) for j,v in enumerate(row) if j != i)
              for i,row in enumerate(matrix)]
    if min(bounds) > 0 or (not strict and min(bounds) >= 0):
        return True
    work = [list(row) for row in matrix]
    for k in range(n):
        p = work[k][k]
        if p < 0 or (p == 0 and strict):
            return False
        if p == 0:
            if any(work[k][j] for j in range(k+1,n)):
                return False
            continue
        for i in range(k+1,n):
            factor = work[i][k]/p
            if factor:
                for j in range(i,n):
                    work[i][j] -= factor*work[k][j]
                    work[j][i] = work[i][j]
    return True


def validate(H, c, tau, alpha, upper):
    H = tuple(tuple(map(rational,row)) for row in H)
    c = tuple(map(rational,c))
    tau,alpha,upper = map(rational,(tau,alpha,upper))
    n = len(c)
    if not n or len(H) != n or any(len(row) != n for row in H):
        raise ValueError("H must be a nonempty square matrix matching c")
    if any(H[i][j] != H[j][i] for i,j in combinations(range(n),2)):
        raise ValueError("H must be symmetric")
    d = tuple(tau-abs(v) for v in c)
    if not 0 < min(d) < alpha <= tau:
        raise ValueError("penalty and deficits violate the Gram regime")
    gamma = max((abs(H[i][j]) for i,j in combinations(range(n),2)), default=Q(0))
    if min(H[i][i] for i in range(n)) <= gamma*((alpha/min(d))**2-1):
        raise ValueError("Gram margin is nonpositive")
    if not positive_matrix(H,False):
        raise ValueError("H is indefinite")
    scaled = [[int(i==j)-upper*H[i][j] for j in range(n)] for i in range(n)]
    if upper <= 0 or not positive_matrix(scaled,True):
        raise ValueError("upper step is outside strict descent")
    gain = tuple(max(alpha-v,Q(0)) for v in d)
    scores = [g*g/H[i][i] for i,g in enumerate(gain)]
    best = max(scores)
    return GramData(H,c,tau,alpha,d,gain,tuple(i for i,s in enumerate(scores) if s==best),
                    -best/2,upper)


def signed_edge(data,i,j):
    same_sign = (data.c[i] > 0 and data.c[j] > 0) or (data.c[i] < 0 and data.c[j] < 0)
    return data.H[i][j] if same_sign else -data.H[i][j]


def axis_obstructions(data):
    winners = set(data.winners)
    for i,gain in enumerate(data.gain):
        if not gain or i in winners:
            continue
        radius = gain/data.H[i][i]
        coordinate = radius if data.c[i] > 0 else -radius
        peak = max((abs(c-row[i]*coordinate) for j,(row,c) in
                    enumerate(zip(data.H,data.c)) if j != i), default=Q(0))
        yield i,coordinate,max(Q(0),data.alpha-data.tau+peak)


def pair_terms(data,i,j,z):
    a,b = 1-z*data.H[i][i],1-z*data.H[j][j]
    q = z*signed_edge(data,i,j)
    det = a*b-q*q
    d1,d2 = data.d[i],data.d[j]
    return a,det,b*d1+q*d2,q*d1+a*d2


def pair_margin(data,i,j,z):
    _,det,u,v = pair_terms(data,i,j,z)
    return u*u+v*v-data.alpha**2*det**2


def pair_witness(data,i,j,lower,rounds=48):
    lo,hi = lower,1/max(data.H[i][i],data.H[j][j])
    if pair_margin(data,i,j,lo) == 0:
        hi = lo
    else:
        for _ in range(rounds):
            mid = (lo+hi)/2
            a,det,_,_ = pair_terms(data,i,j,mid)
            if a <= 0 or det <= 0:
                hi = mid
                continue
            margin = pair_margin(data,i,j,mid)
            if margin == 0:
                lo = hi = mid
                break
            if margin > 0:
                hi = mid
            else:
                lo = mid
    return {"kind":"pair","support":[i,j],"threshold_interval":[lo,hi],
            "signed_gram":[data.H[i][i],signed_edge(data,i,j),data.H[j][j]],
            "deficits":[data.d[i],data.d[j]],"alpha":data.alpha,
            "signs":[1 if data.c[k]>0 else -1 for k in (i,j)]}


def decide(data, lower):
    lower = rational(lower)
    if not 0 < lower <= data.upper:
        raise ValueError("require 0 < lower <= validated upper")
    out = {"status":"global","global_indices":data.winners,"optimal_value":data.value,
           "tested_axes":0,"tested_pairs":0,"min_abs_pair_predicate":None,"witness":None}
    for i,coordinate,denominator in axis_obstructions(data):
        out["tested_axes"] += 1
        if lower*denominator <= abs(coordinate):
            out.update(status="stationary_witness",witness={"kind":"axis","support":[i],
                       "coordinate":coordinate,"threshold":abs(coordinate)/denominator
                       if denominator else "infinity"})
            return out
    deficits_squared = tuple(d*d for d in data.d)
    alpha_squared = data.alpha*data.alpha
    for i,j in combinations(range(len(data.c)),2):
        if deficits_squared[i] + deficits_squared[j] >= alpha_squared:
            continue
        margin = pair_margin(data,i,j,lower)
        smallest = out["min_abs_pair_predicate"]
        if smallest is None or abs(margin) < smallest:
            out["min_abs_pair_predicate"] = abs(margin)
        out["tested_pairs"] += 1
        if margin <= 0:
            out.update(status="stationary_witness",witness=pair_witness(data,i,j,lower))
            return out
    return out


def strict_window(data):
    """Is there ANY safe lower step below 1/L? Optional spectral calculation."""
    import sympy as sp
    from root_sign import IsolatedRoot
    t = sp.Symbol("t")
    polynomial = sp.Matrix(data.H).charpoly(t).as_poly().sqf_part()
    (lo,hi),_ = polynomial.intervals(eps=sp.Rational(1,10**12))[-1]
    root = IsolatedRoot(polynomial,lo,hi)
    for i,coordinate,denominator in axis_obstructions(data):
        if root.sign(denominator-abs(coordinate)*t) <= 0:
            return {"exists":False,"blocking_support":[i]}
    deficits_squared = tuple(d*d for d in data.d)
    alpha_squared = data.alpha*data.alpha
    for i,j in combinations(range(len(data.c)),2):
        if deficits_squared[i] + deficits_squared[j] >= alpha_squared:
            continue
        # Evaluate at z=1/L after clearing positive powers of L.
        a,b = t-data.H[i][i],t-data.H[j][j]
        edge = signed_edge(data,i,j)
        det = a*b-edge**2
        if root.sign(det)==0:  # L=L_T and z_T lies strictly below the pole.
            continue
        u = b*data.d[i]+edge*data.d[j]
        v = edge*data.d[i]+a*data.d[j]
        if root.sign(t*t*(u*u+v*v)-data.alpha**2*det**2) <= 0:
            return {"exists":False,"blocking_support":[i,j]}
    return {"exists":True}


def certify(H,c,tau,alpha,lower,upper,window=False):
    try:
        data = validate(H,c,tau,alpha,upper)
        answer = decide(data,lower)
    except (ValueError,TypeError,ZeroDivisionError) as err:
        return {"status":"outside_hypotheses","reason":str(err)}
    if window:
        answer["strict_window"] = strict_window(data)
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",help="JSON path, or '-' for stdin")
    parser.add_argument("--window",action="store_true")
    args = parser.parse_args()
    if args.input == "-":
        payload=json.load(sys.stdin)
    else:
        with open(args.input) as stream:
            payload=json.load(stream)
    print(json.dumps(certify(**payload,window=args.window),default=str,indent=2))
