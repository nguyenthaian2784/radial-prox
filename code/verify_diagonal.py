"""Exact tests of the diagonal cutoff and its tied-axis example for the manuscript."""
from fractions import Fraction as Q
from itertools import combinations
from output_paths import OUTPUT_ROOT
import json
import random

from diagonal_certificate import diagonal_certificate, self_check

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = OUTPUT_ROOT


def decisions(curvature, deficits, alpha, step):
    """Compare the linear scan with enumeration of every possible support."""
    n = len(curvature)
    gains = [max(0, alpha - d) for d in deficits]
    scores = [b * b / h for b, h in zip(gains, curvature)]
    best = max(scores)
    by_size = {size: 0 for size in range(1, n + 1)}
    axis_survives = False
    for i, (h, b) in enumerate(zip(curvature, gains)):
        if b <= 0 or scores[i] == best:
            continue
        off = max((gains[j] for j in range(n) if j != i), default=0)
        if b / h >= step * off:
            by_size[1] += 1
            axis_survives = True
    scaled = [(d / (1 - h * step))**2 for d, h in zip(deficits, curvature)]
    for size in range(2, n + 1):
        for group in combinations(range(n), size):
            if sum(scaled[i] for i in group) <= alpha**2:
                by_size[size] += 1
    # Any tau >= max(alpha, deficits) produces an equivalent positive-sign
    # input through c_i = tau - d_i. The scan accepts signed linear data.
    tau = max(alpha, max(deficits))
    result = diagonal_certificate(curvature, [tau-d for d in deficits],
                                  tau, alpha, step)
    scan_result = result.global_convergence
    assert scan_result == (sum(by_size.values()) == 0)
    if scores.count(best) == 1:
        assert scan_result == (not axis_survives)
    return scan_result


def make_example():
    h = (Q(1), Q(25, 16))
    d = (Q(1, 5), Q(1, 10))
    alpha = Q(3, 5)

    def excess(z):
        return sum((di / (1 - hi * z))**2 for di, hi in zip(d, h)) - alpha**2

    lo, hi = Q(9, 20), Q(1, 2)
    assert excess(lo) < 0 < excess(hi)
    for _ in range(52):
        mid = (lo + hi) / 2
        if excess(mid) <= 0:
            lo = mid
        else:
            hi = mid
    z = float((lo + hi) / 2)
    point = np.array([z * float(di) / (1 - float(hk) * z) for di, hk in zip(d, h)])
    assert abs(np.linalg.norm(point) - z * float(alpha)) < 1e-14

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.1, 3.1), layout="constrained")
    grid = np.linspace(0, .55, 700)
    terms = [(float(di)/(1 - float(hk)*grid))**2 for di, hk in zip(d, h)]
    ax.plot(grid, np.sum(terms, axis=0), color="#004d67", lw=2, label="Pair score")
    ax.axhline(float(alpha)**2, color="#343437", ls="--", label=r"$\alpha^2$")
    ax.axvline(z, color="#a04426", ls=":")
    ax.plot(z, float(alpha)**2, 'o', c="#a04426")
    ax.annotate(fr"$T={z:.4f}$", (z, float(alpha)**2), xytext=(-85, 13), textcoords="offset points")
    ax.set(xlabel=r"PGM step $\lambda$", ylabel="Squared score", title="Two-coordinate fixed-point test",
           xlim=(0,.55), ylim=(0,.72))
    ax.legend(loc="upper left", frameon=False)
    x1, x2 = np.meshgrid(np.linspace(-.025,.45,351), np.linspace(-.025,.4,351))
    f = .5*(x1**2 + 25/16*x2**2) - .8*x1 - .9*x2 + np.abs(x1) + np.abs(x2) - .6*np.hypot(x1,x2)
    bx.contour(x1,x2,f, levels=[-.079,-.075,-.07,-.06,-.05,-.035,-.02,-.01],
               colors="#7a8f95", linewidths=.8)
    bx.scatter([.4,0],[0,.32], c="#004d67", s=40, marker="s", label="Global minimizers",zorder=3)
    bx.scatter(*point, c="#a04426", s=48, marker="o", label="Pair critical point",zorder=3)
    bx.set(xlabel=r"$x_1$",ylabel=r"$x_2$",title="Objective contours and critical points",aspect="equal")
    bx.legend(loc="upper right",fontsize=8,frameon=True)
    for a in (ax,bx):
        a.spines[['top','right']].set_visible(False)
    (ROOT/'figures').mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT/'figures'/'diagonal.pdf', metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    return {'lower':str(lo), 'upper':str(hi),'threshold_approximation':z,
            'critical_point':point.tolist(), 'squared_score_excess_at_9_20':str(excess(Q(9,20))),
            'squared_score_excess_at_1_2':str(excess(Q(1,2)))}


def main():
    self_check()
    seed = 271828
    rng = random.Random(seed)
    tested = 0
    passed = 0
    for n in range(1,9):
        for _ in range(35):
            h = [Q(rng.randrange(2,17),8) for _ in range(n)]
            d = [Q(rng.randrange(1,18),20) for _ in range(n)]
            d[rng.randrange(n)] = Q(1,5)
            step = Q(rng.randrange(1,100),100) / max(h)
            passed += int(decisions(h,d,Q(3,5),step))
            tested += 1
    report = {'seed':seed,'instances':tested,'all_start_passes':passed,
              'tied_diagonal_example':make_example()}
    (ROOT/'results').mkdir(parents=True, exist_ok=True)
    (ROOT/'results'/'diagonal.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
