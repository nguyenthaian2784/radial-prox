"""Linear-scan certificate for diagonal norm-difference quadratics.

Use integers, Fraction objects or exact decimal/rational strings. Index
coordinates from zero. The decision uses rational arithmetic. A pair
witness encodes its algebraic point by a monotone root and its support.
Run this module directly for endpoint and degeneracy checks.
"""
from dataclasses import dataclass
from fractions import Fraction as Q


def rational(value):
    if isinstance(value, Q):
        return value
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return Q(value)
    raise TypeError("Supply an integer, Fraction or exact rational string.")


@dataclass(frozen=True)
class AxisWitness:
    index: int
    coordinate: Q
    cutoff: Q


@dataclass(frozen=True)
class PairWitness:
    indices: tuple
    curvature: tuple
    deficits: tuple
    signs: tuple
    alpha: Q
    step: Q

    def excess(self, z):
        return sum((d / (1 - h*z))**2 for d, h in
                   zip(self.deficits, self.curvature)) - self.alpha**2

    def root_interval(self, rounds=40):
        """Bracket the threshold. An exact rational root returns equal ends."""
        if not isinstance(rounds, int) or rounds < 0:
            raise ValueError("rounds must be a nonnegative integer")
        lo = self.step
        hi = 1 / max(self.curvature)  # pole, never evaluated
        if self.excess(lo) == 0:
            return lo, lo
        for _ in range(rounds):
            mid = (lo + hi) / 2
            value = self.excess(mid)
            if value == 0:
                return mid, mid
            if value < 0:
                lo = mid
            else:
                hi = mid
        return lo, hi

    def coordinates(self, z):
        """Two signed components; exact at the root, approximate nearby."""
        return tuple(s*z*d/(1-h*z) for s, h, d in
                     zip(self.signs, self.curvature, self.deficits))


@dataclass(frozen=True)
class Certificate:
    global_indices: tuple
    witness: AxisWitness | PairWitness | None

    @property
    def global_convergence(self):
        return self.witness is None


def diagonal_certificate(curvature, c, tau, alpha, step):
    """Classify all permitted orbits at this lower step in O(n) operations."""
    h = tuple(map(rational, curvature))
    c = tuple(map(rational, c))
    tau, alpha, step = map(rational, (tau, alpha, step))
    if not h or len(c) != len(h) or min(h) <= 0:
        raise ValueError("Use a positive diagonal and matching linear data.")
    d = [tau - abs(t) for t in c]
    if not 0 < min(d) < alpha <= tau or not 0 < step < 1/max(h):
        raise ValueError("The data or step fall outside the theorem hypotheses.")

    b = [max(Q(0), alpha - t) for t in d]
    scores = [gain**2 / hh for gain, hh in zip(b, h)]
    best = max(scores)
    winners = tuple(i for i, score in enumerate(scores) if score == best)
    largest = max(range(len(b)), key=b.__getitem__)
    runner_up = max((gain for i, gain in enumerate(b) if i != largest),
                    default=Q(0))

    for i, gain in enumerate(b):
        if gain == 0 or scores[i] == best:
            continue
        other = runner_up if i == largest else b[largest]
        radius = gain / h[i]
        if step * other <= radius:
            sign = 1 if c[i] > 0 else -1
            return Certificate(winners, AxisWitness(i, sign*radius, radius/other))

    if len(winners) == 1:
        return Certificate(winners, None)
    # Keep the values and indices of the two smallest entries, with ties.
    smallest = second = None
    for i, (hh, deficit) in enumerate(zip(h, d)):
        entry = (deficit/(1 - hh*step), i)
        if smallest is None or entry < smallest:
            second, smallest = smallest, entry
        elif second is None or entry < second:
            second = entry

    if smallest[0]**2 + second[0]**2 <= alpha**2:
        indices = (smallest[1], second[1])
        pair = PairWitness(indices, tuple(h[i] for i in indices),
                           tuple(d[i] for i in indices),
                           tuple(1 if c[i] > 0 else -1 for i in indices),
                           alpha, step)
        return Certificate(winners, pair)
    return Certificate(winners, None)


def self_check():
    h = (2, 3, 1)
    c = ("9/10", "-7/10", "1/2")
    result = diagonal_certificate(h, c, 1, "3/5", "1/5")
    assert result.global_indices == (0,)
    assert result.witness == AxisWitness(1, Q(-1,10), Q(1,5))
    assert diagonal_certificate(h, c, 1, "3/5", "1/4").global_convergence
    assert diagonal_certificate([2], ["-4/5"], 1, "3/5", "1/3").global_convergence

    # Two tied global axes and an irrational pair threshold.
    h = (1, 1, 1)
    c = ("4/5", "4/5", "1/10")
    pair = diagonal_certificate(h, c, 1, "3/5", "1/4").witness
    assert isinstance(pair, PairWitness) and pair.indices == (0, 1)
    lo, hi = pair.root_interval()
    assert pair.excess(lo) <= 0 < pair.excess(hi)
    # Exact pair endpoint with unequal curvature and negative second sign.
    step = Q(35, 54)
    inputs = ((1, "36/25"), ("71/90", "-71/75"), 1, 1)
    result = diagonal_certificate(*inputs, step)
    assert result.global_indices == (0, 1) and isinstance(result.witness, PairWitness)
    assert result.witness.root_interval() == (step, step)
    assert result.witness.coordinates(step) == (Q(7,18), Q(-14,27))
    assert diagonal_certificate(*inputs, step + Q(1,1000)).global_convergence


if __name__ == "__main__":
    self_check()
    print("Diagonal certificate checks passed.")
