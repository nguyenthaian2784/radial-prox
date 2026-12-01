"""Structured proximal sets for p - alpha*Euclidean norm, numerical routines.

The formulas describe complete sets; finite floating-point tests do not certify
symbolic equalities. OWL regimes use exact ordered-prefix comparisons on supplied binary64 inputs.
Exact tie classification uses the default zero tie tolerance. Output coordinates are numerical. Explicit finite-set enumeration is
output-sensitive and can be exponential. Boundary/zero-data continua have an
implicit membership description and a constructor for admissible directions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import itertools
from fractions import Fraction
from decimal import Decimal, localcontext
import math
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.optimize import minimize


def _vector(x, name="vector"):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be a nonempty finite vector")
    return x


def _matrix(x, name="matrix"):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) == 0 or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return x


def _scale(x, name, positive=False):
    x = float(x)
    if not np.isfinite(x) or x < 0 or (positive and x == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return x


def stable_norm(x,axis=None):
    """Scaled-safe Euclidean/Frobenius norm for finite float64 data."""
    a=np.abs(np.asarray(x,float))
    if axis is None:return float(np.hypot.reduce(a.ravel(),initial=0.0))
    return np.hypot.reduce(a,axis=axis,initial=0.0)


def _minimum_from_radius(y,radius,lam):
    # Extended intermediates avoid avoidable square overflow/underflow. This
    # remains floating evaluation; it is not a rigorous rounding certificate.
    yy=np.asarray(y,np.longdouble);rr=np.longdouble(radius);ll=np.longdouble(lam)
    return float((np.sum(yy*yy)-rr*rr)/(2*ll))


def _integer_k(k, n):
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError(f"k must be an integer between 1 and {n}")
    return int(k)


def _weights(w, n):
    w = _vector(w, "weights")
    if len(w) != n or w[0] <= 0 or np.any(w < 0) or np.any(np.diff(w) > 0):
        raise ValueError("OWL norm weights must be nonincreasing, nonnegative, with first weight positive")
    return w


def _groups(groups, n):
    normalized=[]
    for group in groups:
        a=np.asarray(group)
        if a.ndim != 1 or not len(a) or not np.issubdtype(a.dtype,np.integer):
            raise ValueError("each group must be a nonempty integer index vector")
        if np.any(a<0) or np.any(a>=n) or len(np.unique(a)) != len(a):
            raise ValueError("group indices must be valid and distinct within a group")
        normalized.append(a.astype(int))
    if not normalized or set(np.concatenate(normalized)) != set(range(n)):
        raise ValueError("latent groups must cover every coordinate")
    return normalized


def objective(p, alpha, lam, y, x):
    lam=_scale(lam,"lambda",positive=True)
    alpha=_scale(alpha,"alpha")
    y=np.asarray(y,float);x=np.asarray(x,float)
    if x.shape != y.shape or not np.all(np.isfinite(y)) or not np.all(np.isfinite(x)):
        raise ValueError("x and y must have the same finite shape")
    difference=np.asarray(x,np.longdouble)-np.asarray(y,np.longdouble)
    return float(np.longdouble(p(x))-np.longdouble(alpha)*stable_norm(x)+np.sum(difference*difference)/(2*np.longdouble(lam)))


@dataclass
class ProximalSet:
    """Complete algebraic set represented by membership and point constructors.

    cardinality=None means an implicit family, possibly a continuum. contains(..., atol) is a numerical test,
    not exact arithmetic. finite_points refuses a continuum or an excessive
    enumeration; select always gives one explicitly documented member.
    """
    regime: str
    radius: float
    minimum: float
    description: str
    cardinality: int | None
    _selector: Callable = field(repr=False)
    _contains: Callable = field(repr=False)
    _iterator: Callable | None = field(default=None,repr=False)
    _from_direction: Callable | None = field(default=None,repr=False)
    metadata: dict = field(default_factory=dict)

    def select(self):
        point=np.asarray(self._selector(),float).copy()
        if not np.all(np.isfinite(point)):raise FloatingPointError("proximal output exceeds floating-point range; rescale the data")
        return point

    def contains(self,x,atol=1e-9):
        atol=_scale(atol,"atol")
        x=np.asarray(x,float)
        if not np.all(np.isfinite(x)):
            return False
        return bool(self._contains(x,atol))

    def finite_points(self,max_points=100000):
        if isinstance(max_points,(bool,np.bool_)) or not isinstance(max_points,(int,np.integer)) or max_points<1:
            raise ValueError("max_points must be a positive integer")
        if self.cardinality is None:
            raise ValueError("this proximal family is not explicitly enumerated; use contains or from_direction")
        if self.cardinality > max_points:
            raise ValueError(f"explicit output has {self.cardinality} points, exceeding max_points={max_points}")
        return [np.asarray(x,float).copy() for x in self._iterator()]

    def from_direction(self,direction,atol=1e-9):
        atol=_scale(atol,"atol")
        if self._from_direction is None:
            raise ValueError("use select/finite_points for this representation")
        return self._from_direction(direction,atol)


def _singleton(x,regime,minimum,description="singleton"):
    x=np.asarray(x,float).copy()
    return ProximalSet(regime,float(stable_norm(x)),float(minimum),description,1,
        lambda:x,lambda z,t:z.shape==x.shape and stable_norm(z-x)<=t*max(1.,stable_norm(x)),
        lambda:iter([x]))


def _finite(points,regime,minimum,description):
    points=[np.asarray(x,float).copy() for x in points]
    if not points:raise ValueError("finite proximal set cannot be empty")
    radius=float(stable_norm(points[0]))
    return ProximalSet(regime,radius,float(minimum),description,len(points),lambda:points[0],
        lambda z,t:z.shape==points[0].shape and min(stable_norm(z-x) for x in points)<=t*max(1.,radius),
        lambda:iter(points))


def _unique(points,tol=0.0):
    out=[]
    for x in points:
        if not any(np.array_equal(x,z) if tol==0 else stable_norm(x-z)<=tol for z in out):out.append(x)
    return out


# Finite atom sets: strict interior only. Zero redundant atoms are ignored.
def _gauge_atoms(atoms):
    atoms=_matrix(atoms,"atoms")
    atoms=atoms[stable_norm(atoms,axis=1)>0]
    if not len(atoms):raise ValueError("atom set contains no nonzero atom")
    n=atoms.shape[1]
    if n==1:
        valid=atoms.min()<0<atoms.max()
    else:
        try:
            hull=ConvexHull(atoms/np.max(np.abs(atoms)))
            valid=bool(np.all(hull.equations[:,-1]<0))
        except QhullError:
            valid=False
    if not valid:raise ValueError("zero must lie in the full-dimensional interior of conv(atoms)")
    return atoms


def interior_radius_from_atoms(atoms,lam,y,tie_tol=0.0):
    atoms=_gauge_atoms(atoms);y=_vector(y,"y")
    lam=_scale(lam,"lambda",positive=True);tie_tol=_scale(tie_tol,"tie_tol")
    if atoms.shape[1]!=len(y):raise ValueError("atom and data dimensions differ")
    products=atoms@y
    if np.max(products)>=lam:raise ValueError("strict interior p*(y)<lambda is required")
    norms=stable_norm(atoms,axis=1)
    vals=(lam-products)/norms;delta=float(vals.min())
    active=vals<=delta+tie_tol*max(1.,abs(delta))
    return delta,np.array(_unique(atoms[active]/norms[active,None]))


def prox_set_interior(atoms,lam,alpha,y,tie_tol=0.0):
    y=_vector(y,"y");alpha=_scale(alpha,"alpha")
    delta,directions=interior_radius_from_atoms(atoms,lam,y,tie_tol)
    radius=max(lam*alpha-delta,0.)
    minimum=_minimum_from_radius(y,radius,lam)
    if radius==0:return _singleton(np.zeros_like(y),"interior",minimum)
    result=_finite(radius*directions,"interior",minimum,"minimizing nonzero atom ratios")
    result.metadata={"delta":delta,"tie_tolerance":tie_tol}
    return result


# OWL norm and its full proximal family in all three regimes.
def owl_norm(w,x):
    x=_vector(x,"x");w=_weights(w,len(x))
    return float(np.sort(np.abs(x))[::-1]@w)


def owl_dual(w,y):
    y=_vector(y,"y");w=_weights(w,len(y))
    return float(np.max(np.cumsum(np.sort(np.abs(y))[::-1])/np.cumsum(w)))


def _decimal_ratio(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _owl_pooled_residual(shifts, order, y):
    """Exact nonincreasing isotonic projection followed by truncation at zero."""
    blocks = []
    for end, shift in enumerate(shifts, 1):
        blocks.append((end - 1, end, shift))
        while len(blocks) >= 2:
            start, mid, left = blocks[-2]
            _, stop, right = blocks[-1]
            if left * (stop-mid) > right * (mid-start):
                break
            blocks[-2:] = [(start, stop, left + right)]
    residual = [Fraction(0)] * len(order)
    for start, stop, total in blocks:
        if total > 0:
            mean = total / (stop-start)
            for i in order[start:stop]:
                residual[i] = mean if y[i] >= 0 else -mean
    return residual


def owl_prox(w, lam, y):
    y = _vector(y, "y")
    w = _weights(w, len(y))
    lam = _scale(lam, "lambda")
    if lam == 0:
        return y.copy()
    order = np.argsort(-np.abs(y), kind="stable")
    step = Fraction(lam)
    shifts = [Fraction(abs(y[i]))-step*Fraction(weight) for i, weight in zip(order, w)]
    return np.array([float(v) for v in _owl_pooled_residual(shifts, order, y)])


def _signed_top_supports(y,k):
    a=np.abs(y);threshold=np.sort(a)[::-1][k-1]
    top=np.flatnonzero(a>threshold).tolist();tied=np.flatnonzero(a==threshold).tolist()
    for extra in itertools.combinations(tied,k-len(top)):
        support=top+list(extra)
        zeros=[i for i in support if y[i]==0]
        for signs in itertools.product([-1.,1.],repeat=len(zeros)):
            u=np.zeros_like(y);u[support]=np.sign(y[support])
            for i,sign in zip(zeros,signs):u[i]=sign
            yield u/np.sqrt(k)


def _support_count(y,k):
    a=np.abs(y);threshold=np.sort(a)[::-1][k-1]
    above=int(np.count_nonzero(a>threshold));tied=int(np.count_nonzero(a==threshold));need=k-above
    return math.comb(tied,need)*(2**need if threshold==0 else 1)


def owl_prox_dc(w,lam,alpha,y,tie_tol=0.0):
    """Use exact dyadic predicates on the binary64 inputs. Positive tie_tol groups near ties."""
    y=_vector(y,"y");w=_weights(w,len(y));lam=_scale(lam,"lambda",positive=True)
    alpha=_scale(alpha,"alpha");tie_tol=_scale(tie_tol,"tie_tol")
    order = np.argsort(-np.abs(y), kind="stable")
    step = Fraction(lam)
    coefficient = step * Fraction(alpha)
    c = float(coefficient)
    shifts = [Fraction(abs(y[i]))-step*Fraction(weight) for i, weight in zip(order, w)]
    prefixes = list(itertools.accumulate(shifts))
    largest = max(prefixes)
    if largest > 0:
        residual = _owl_pooled_residual(shifts, order, y)
        norm_squared = sum(v*v for v in residual)
        with localcontext() as ctx:
            ctx.prec = 80
            norm = _decimal_ratio(norm_squared).sqrt()
            radius = _decimal_ratio(coefficient) + norm
            # Normalize the exact residual before converting small coordinates to binary64.
            point = np.array([float(_decimal_ratio(v) * radius / norm) for v in residual])
        if not np.all(np.isfinite(point)) or stable_norm(point) == 0:
            raise FloatingPointError("OWL output outside the representable range; rescale the inputs")
        return _singleton(point, "exterior", _minimum_from_radius(y,float(radius),lam))
    if alpha == 0:
        return _singleton(np.zeros_like(y), "boundary" if largest == 0 else "interior",
                          _minimum_from_radius(y,0.,lam))
    if largest == 0:
        if c == 0:
            raise FloatingPointError("Positive OWL radius underflows; rescale the inputs")
        weights = itertools.accumulate(Fraction(weight) for weight in w)
        tolerance = Fraction(tie_tol) * max(1, step)
        ks = [k for k,(excess,total) in enumerate(zip(prefixes,weights),1)
              if -excess <= total*tolerance]
        def directions():
            for k in ks:yield from _signed_top_supports(y,int(k))
        first=list(itertools.islice(directions(),2))
        minimum=_minimum_from_radius(y,c,lam)
        if len(first)==1:return _singleton(c*first[0],"boundary",minimum,"one-dimensional normal cone")
        def contains(x,t):
            if x.shape != y.shape:
                return False
            length = stable_norm(x)
            if length == 0 or abs(length-c) > t*c:
                return False
            unit = x/length
            support = lam*owl_norm(w,unit)
            return abs(y@unit-support) <= t*max(support,stable_norm(y))
        def from_direction(d,t):
            d=_vector(d,"direction");nd=stable_norm(d)
            if d.shape!=y.shape or nd==0:raise ValueError("a nonzero normal direction is required")
            x=(d/nd)*c
            if not contains(x,t):raise ValueError("direction is not in the dual-ball normal cone")
            return x
        return ProximalSet("boundary",c,minimum,
            "{x: ||x||=lambda*alpha, <y,x>=lambda*OWL_w(x)}",None,
            lambda:c*first[0],contains,None,from_direction,
            {"active_sizes":ks,"normal_cone":"N_{lambda P}(y)","tie_tolerance":tie_tol})
    # The slacks are positive. Squaring orders them without any square-root comparison.
    squares = [excess**2/k for k,excess in enumerate(prefixes,1)]
    smallest = min(squares)
    difference = coefficient**2 - smallest
    if difference <= 0:
        return _singleton(np.zeros_like(y), "interior", _minimum_from_radius(y,0.,lam))
    with localcontext() as ctx:
        ctx.prec = 80
        delta_dec = _decimal_ratio(smallest).sqrt()
        # Rationalized difference avoids cancellation arbitrarily close to zero radius.
        radius = float(_decimal_ratio(difference)/(_decimal_ratio(coefficient)+delta_dec))
        active = [k for k,value in enumerate(squares,1) if value==smallest]
        if tie_tol:
            limit = delta_dec + Decimal.from_float(tie_tol)*max(1,delta_dec)
            active = [k for k,value in enumerate(squares,1) if _decimal_ratio(value).sqrt()<=limit]
    if radius == 0 or not np.isfinite(radius):
        raise FloatingPointError("Positive OWL radius outside the representable range; rescale the inputs")
    delta = float(delta_dec)
    minimum = _minimum_from_radius(y,radius,lam)
    cardinality=sum(_support_count(y,int(k)) for k in active)
    def points():
        for k in active:
            for u in _signed_top_supports(y,int(k)):yield radius*u
    def contains(x,t):
        if x.shape != y.shape:
            return False
        length = stable_norm(x)
        if length == 0 or abs(length-radius) > t*radius:
            return False
        direction = x/length
        support = np.flatnonzero(np.abs(direction)>t)
        k = len(support)
        if k not in active:
            return False
        if np.max(np.abs(np.abs(direction[support])-1/np.sqrt(k))) > t:
            return False
        if any(y[i]!=0 and np.sign(x[i])!=np.sign(y[i]) for i in support):return False
        target = sum(Fraction(abs(y[i])) for i in order[:k])
        actual = sum(Fraction(abs(y[i])) for i in support)
        return target-actual <= Fraction(t)*target
    return ProximalSet("interior",radius,minimum,
        "signed flat vectors on every minimizing top-k support",cardinality,
        lambda:next(points()),contains,points,None,
        {"delta":delta,"active_sizes":active,"tie_tolerance":tie_tol,
         "enumeration":"output-sensitive; may require exponentially many outputs"})


# Spherical atom families in the strict interior; zero-data cases are explicit.
def ksupport_norm(k,x):
    x=_vector(x,"x");k=_integer_k(k,len(x))
    scale=float(np.max(np.abs(x)))
    if scale==0:return 0.0
    a=np.sort(np.abs(x)/scale)[::-1];a_ext=np.r_[np.inf,a]
    for r in range(k):
        tail=a[k-r-1:].sum();level=tail/(r+1)
        if a_ext[k-r-1]>level>=a_ext[k-r]:
            return float(scale*np.sqrt(np.sum(a[:k-r-1]**2)+tail*tail/(r+1)))
    raise FloatingPointError("k-support threshold comparison failed; rescale the data")


def topk_l2(k,y):
    y=_vector(y,"y");k=_integer_k(k,len(y))
    return float(stable_norm(np.sort(np.abs(y))[::-1][:k]))


def latent_two_overlap_norm(x):
    x=_vector(x,"x")
    if len(x)!=3:raise ValueError("the explicit two-overlap formula requires three coordinates")
    return float(np.hypot(abs(x[0])+abs(x[2]),x[1]))


def _spherical_result(y,lam,alpha,pstar,selector,atom_contains,description,cardinality=None,points=None):
    lam=_scale(lam,"lambda",positive=True);alpha=_scale(alpha,"alpha")
    if pstar>=lam:raise ValueError("this spherical-atom routine requires strict interior p*(y)<lambda")
    radius=max(float(np.longdouble(lam)*(np.longdouble(alpha)-1)+np.longdouble(pstar)),0.)
    if not np.isfinite(radius):raise FloatingPointError("proximal radius exceeds floating-point range; rescale the data")
    minimum=_minimum_from_radius(y,radius,lam)
    if radius==0:return _singleton(np.zeros_like(y),"interior",minimum)
    if points is not None:return _finite([radius*u for u in points],"interior",minimum,description)
    def contains(x,t):
        if x.shape!=y.shape or abs(stable_norm(x)-radius)>t*max(1.,radius):return False
        u=x/radius
        return atom_contains(u,t) and abs(float(np.sum(y*u))-pstar)<=t*max(1.,pstar)
    def from_direction(d,t):
        d=np.asarray(d,float)
        if d.shape!=y.shape or not np.all(np.isfinite(d)) or stable_norm(d)==0:
            raise ValueError("a nonzero finite atom direction with the input shape is required")
        x=(d/stable_norm(d))*radius
        if not contains(x,t):raise ValueError("direction is not an exposed spherical atom")
        return x
    return ProximalSet("interior",radius,minimum,description,cardinality,
        lambda:radius*selector(),contains,None,from_direction,{"polar_value":pstar})


def ksupport_prox_interior(k,lam,alpha,y):
    y=_vector(y,"y");k=_integer_k(k,len(y));pstar=topk_l2(k,y);n=len(y)
    atom=lambda u,t:np.count_nonzero(np.abs(u)>t)<=k and abs(stable_norm(u)-1)<=t*max(1.,stable_norm(u))
    if pstar==0:
        if k==1:
            points=list(np.vstack([np.eye(n),-np.eye(n)]))
            return _spherical_result(y,lam,alpha,pstar,lambda:points[0],atom,"all signed coordinate atoms",points=points)
        return _spherical_result(y,lam,alpha,pstar,lambda:np.eye(n)[0],atom,
            "all unit vectors with at most k nonzero coordinates (zero-data continuum)")
    count=np.count_nonzero(y)
    if count<=k:
        points=[y/stable_norm(y)]
        return _spherical_result(y,lam,alpha,pstar,lambda:points[0],atom,"unique exposed k-sparse unit atom",points=points)
    threshold=np.sort(np.abs(y))[::-1][k-1]
    top=np.flatnonzero(np.abs(y)>threshold).tolist();tied=np.flatnonzero(np.abs(y)==threshold).tolist()
    cardinality=math.comb(len(tied),k-len(top))
    def directions():
        for extra in itertools.combinations(tied,k-len(top)):
            I=top+list(extra);u=np.zeros(n);u[I]=y[I];u/=stable_norm(u)
            yield u
    result=_spherical_result(y,lam,alpha,pstar,lambda:next(directions()),atom,
        "all exposed k-sparse unit atoms; enumeration is output-sensitive",cardinality=cardinality)
    if result.radius>0:result._iterator=lambda:(result.radius*u for u in directions())
    return result


def latent_group_prox_interior(groups,lam,alpha,y):
    y=_vector(y,"y");groups=_groups(groups,len(y));values=np.array([stable_norm(y[g]) for g in groups]);pstar=float(values.max())
    atom=lambda u,t:abs(stable_norm(u)-1)<=t and any(set(np.flatnonzero(np.abs(u)>t))<=set(g) for g in groups)
    if pstar==0:
        if all(len(g)==1 for g in groups):
            points=list(np.vstack([np.eye(len(y)),-np.eye(len(y))]))
            return _spherical_result(y,lam,alpha,pstar,lambda:points[0],atom,"all signed coordinate atoms",points=points)
        first=np.zeros_like(y);first[groups[0][0]]=1
        return _spherical_result(y,lam,alpha,pstar,lambda:first,atom,"union of unit spheres supported in latent groups")
    points=[]
    for g,value in zip(groups,values):
        if value==pstar:
            u=np.zeros_like(y);u[g]=y[g]/pstar;points.append(u)
    points=_unique(points)
    return _spherical_result(y,lam,alpha,pstar,lambda:points[0],atom,"all maximizing latent-group atoms",points=points)


def spectral_ksupport_norm(k,X):
    X=_matrix(X,"X");k=_integer_k(k,min(X.shape))
    return ksupport_norm(k,np.linalg.svd(X,compute_uv=False))


def spectral_ksupport_prox_interior(k,lam,alpha,Y):
    Y=_matrix(Y,"Y");k=_integer_k(k,min(Y.shape));U,s,Vt=np.linalg.svd(Y,full_matrices=False)
    pstar=float(stable_norm(s[:k]));shape=Y.shape
    def atom(X,t):
        sx=np.linalg.svd(X,compute_uv=False)
        return abs(stable_norm(X)-1)<=t and (k==len(sx) or sx[k]<=t)
    if pstar==0:
        first=np.zeros(shape);first[0,0]=1
        if shape==(1,1):
            return _spherical_result(Y,lam,alpha,pstar,lambda:first,atom,"two signed scalar atoms",points=[first,-first])
        return _spherical_result(Y,lam,alpha,pstar,lambda:first,atom,
            "all matrices of unit Frobenius norm and rank at most k; left/right factors independent")
    truncated=(U[:,:k]*s[:k])@Vt[:k];direction=truncated/stable_norm(truncated)
    gap_tolerance=100*np.finfo(float).eps*float(s[0])
    unique=(k==len(s) or s[k-1]-s[k]>gap_tolerance or np.count_nonzero(s)>0 and np.count_nonzero(s)<=k)
    if unique:
        return _spherical_result(Y,lam,alpha,pstar,lambda:direction,atom,"unique best rank-k direction",points=[direction])
    return _spherical_result(Y,lam,alpha,pstar,lambda:direction,atom,
        "implicit exposed rank-at-most-k unit matrices; near a singular-value tie, membership is numerical")


def local_multistart_diagnostic(p,alpha,lam,y,starts=40,seed=0,known_candidates=()):
    """Heuristic diagnostic only; retains known feasible candidates before polishing."""
    y=_vector(y,"y");lam=_scale(lam,"lambda",positive=True);alpha=_scale(alpha,"alpha")
    if not isinstance(starts,int) or starts<0:raise ValueError("starts must be a nonnegative integer")
    rng=np.random.default_rng(seed)
    seeds=[_vector(x,"known candidate") for x in known_candidates]
    if any(x.shape!=y.shape for x in seeds):raise ValueError("candidate dimension mismatch")
    seeds += [rng.normal(size=len(y))*(1+stable_norm(y)+lam*alpha) for _ in range(starts)]
    if not seeds:raise ValueError("at least one starting or known candidate is required")
    fun=lambda x:objective(p,alpha,lam,y,x)
    candidates=[(fun(x),x.copy()) for x in seeds];successes=0
    for x in seeds:
        result=minimize(fun,x,method="Nelder-Mead",options={"xatol":1e-11,"fatol":1e-13,"maxiter":20000})
        successes+=int(result.success);candidates.append((float(result.fun),result.x.copy()))
    value,point=min(candidates,key=lambda item:item[0])
    return {"best_observed_value":value,"best_observed_point":point,"successful_local_terminations":successes,
            "starts":len(seeds),"global_certificate":False}
