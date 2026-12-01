"""Reproduce the certified threshold experiments and figures for the manuscript."""
import os
for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

import csv
from fractions import Fraction as Q
from itertools import combinations
import json
from output_paths import OUTPUT_ROOT
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = OUTPUT_ROOT
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
NORM = np.linalg.norm
COLORS = {"navy": "#254f80", "orange": "#bf682e", "green": "#287663",
          "purple": "#76558b", "gray": "#536172"}
PDF_METADATA = {"CreationDate": None, "ModDate": None}


def write_csv(name, rows):
    with (RESULTS / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def objective(x, H, c, tau, alpha, offset=0.):
    return float(.5 * x @ H @ x - c @ x + offset
                 + tau * np.abs(x).sum() - alpha * NORM(x))


def prox(y, step, tau, alpha):
    """One exact-formula selection; coordinate ties use first maximizing index."""
    y = np.asarray(y, dtype=float)
    peak = np.max(np.abs(y))
    threshold = step * tau
    if peak > threshold:
        excess = np.sign(y) * np.maximum(np.abs(y) - threshold, 0.)
        with np.errstate(over="ignore", under="ignore"):
            length = NORM(excess)
        # Squaring a subnormal residual can erase it; scale before normalizing.
        if not np.isfinite(length) or length <= step * alpha / np.finfo(float).max:
            scaled = excess / np.max(np.abs(excess))
            return excess + (step * alpha) * (scaled / NORM(scaled))
        return (1. + step * alpha / length) * excess
    j = int(np.argmax(np.abs(y)))
    z = np.zeros_like(y)
    z[j] = np.copysign(max(0., peak - step * (tau - alpha)), y[j])
    return z


def local_case():
    H = np.eye(2)
    c = np.array([.5, .8])
    offset = .5 * c @ c
    x_local = np.array([.1, 0.])
    x_global = np.array([0., .4])
    x_other = np.array([0., .1])
    steps = np.linspace(.04, .96, 185)
    first_gap = []
    rows = []
    for step in steps:
        new = prox(x_local - step * (x_local - c), step, 1., .6)
        val = objective(new, H, c, 1., .6, offset)
        first_gap.append(val - 73./200.)
        rows.append(dict(step=step, selection="first maximizer", x1=new[0], x2=new[1],
                         global_gap=first_gap[-1]))
    for z, branch in ((x_local, "stationary"), (x_other, "escaping")):
        rows.append(dict(step=.25, selection=branch, x1=z[0], x2=z[1],
                         global_gap=objective(z, H, c, 1., .6, offset) - 73./200.))
    write_csv("local_threshold.csv", rows)
    assert np.isclose(objective(x_local, H, c, 1., .6, offset), 11./25.)
    assert np.isclose(objective(x_global, H, c, 1., .6, offset), 73./200.)
    eta = Q(1, 2**20)
    # y1 - y2 equals 1/10 - (2/5) step for the critical starting point.
    assert Q(1, 10) - Q(2, 5) * (Q(1, 4) - eta) > 0
    assert Q(1, 10) - Q(2, 5) * Q(1, 4) == 0
    assert Q(1, 10) - Q(2, 5) * (Q(1, 4) + eta) < 0

    traces = {}
    for step, chosen in ((.20, "first"), (.25, "stationary"),
                         (.25, "escaping"), (.50, "first")):
        x = x_local.copy()
        gaps = [objective(x, H, c, 1., .6, offset) - 73./200.]
        for k in range(25):
            if k == 0 and chosen == "escaping":
                x = x_other.copy()
            else:
                x = prox(x - step * (x - c), step, 1., .6)
            gaps.append(objective(x, H, c, 1., .6, offset) - 73./200.)
        traces[step, chosen] = gaps
    assert traces[.25, "stationary"][-1] > .07
    assert traces[.25, "escaping"][-1] < 1e-7
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.75), layout="constrained")
    ax = axes[0]
    for mask in (steps < .25, steps > .25):
        ax.plot(steps[mask], np.array(first_gap)[mask], color=COLORS["navy"], lw=1.8)
    ax.axvline(.25, color=COLORS["gray"], lw=.8, ls=":")
    ax.scatter([.25, .25], [.075, .045], s=25, color=[COLORS["navy"], COLORS["orange"]],
               zorder=3)
    ax.annotate("two outputs at equality", (.25, .045), (.34, .061),
                arrowprops={"arrowstyle": "-", "color": COLORS["gray"]}, fontsize=8)
    ax.set(xlabel=r"Step $\lambda$", ylabel=r"$F(x^1)-F_*$")
    ax = axes[1]
    ax.semilogy(traces[.25, "stationary"], color=COLORS["navy"], lw=1.7,
                label=r"$\lambda=1/4$, stationary")
    ax.semilogy(traces[.25, "escaping"], color=COLORS["orange"], lw=1.7,
                label=r"$\lambda=1/4$, escaping")
    ax.semilogy(np.maximum(traces[.50, "first"], 1e-15), color=COLORS["green"],
                lw=1.7, label=r"$\lambda=1/2$")
    ax.set(xlabel="Update", ylabel=r"$F(x^k)-F_*$")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(FIGURES / "threshold.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def published_case():
    """Replicate Example 1 with the journal-printed AFBS coefficients and tie test."""
    A = np.array([[1., 1., 0.], [0., 1., 1.]])
    b = np.full(2, 1.2 - 1. / np.sqrt(2.))
    c = A.T @ b
    H = A.T @ A
    x0 = np.array([.2, 0., .2])
    offset = .5 * b @ b
    rows = []
    for step in (.27, .30):
        for method in ("PGM", "journal AFBS", "pDCA"):
            x = x0.copy()
            previous = x.copy()
            z = x.copy()
            t = t_prev = 1.
            for k in range(1, 4001):
                if method == "pDCA":
                    v = x / NORM(x)
                    y = x - step * (H @ x - c - v)
                    new = np.sign(y) * np.maximum(np.abs(y) - step, 0.)
                else:
                    v = prox(x - step * (H @ x - c), step, 1., 1.)
                    new = v
                    if method == "journal AFBS":
                        momentum = (t_prev - 1.) / t
                        y = x + momentum * ((z - x) + (x - previous))
                        z = prox(y - step * (H @ y - c), step, 1., 1.)
                        if objective(z, H, c, 1., 1., offset) < objective(v, H, c, 1., 1., offset):
                            new = z
                        t_prev, t = t, (1. + np.sqrt(1. + 4. * t * t)) / 2.
                if k == 1:
                    first_move = float(NORM(new - x))
                change = NORM(new - x)
                previous, x = x, new
                # Distance to every exact output agrees here with the selector residual
                # up to roundoff, since the forward image is single-valued at these limits.
                fixed_residual = float(NORM(x - prox(x - step * (H @ x - c), step, 1., 1.)))
                if change <= 1e-12 and (method == "pDCA" or fixed_residual <= 1e-12):
                    break
            else:
                raise RuntimeError("Published example did not meet the stopping tolerance.")
            rows.append(dict(step=step, method=method, updates=k, first_move=first_move,
                             objective=objective(x, H, c, 1., 1., offset),
                             selected_residual_at_step=fixed_residual,
                             x1=x[0], x2=x[1], x3=x[2]))
    write_csv("published_threshold.csv", rows)
    return rows


def cycle_case():
    H = np.array([[1., .5, 0., .5], [.5, 1., .5, 0.],
                  [0., .5, 1., .5], [.5, 0., .5, 1.]])
    c = np.full(4, .6)
    solutions = np.eye(4) / 5.
    F_star = -1./50.
    cutoff = 1. - 2. * np.sqrt(2.) / 3.
    x_pair = cutoff * .6 * np.array([1., 0., 1., 0.]) / np.sqrt(2.)
    x_escape = cutoff * .6 * np.array([1., 0., 0., 0.])
    # Exact comparisons at the rational rates 1/20 and 1/10.
    pair_square = lambda step: 2 * (Q(2, 5) / (1 - step))**2
    assert pair_square(Q(1, 20)) < Q(3, 5)**2 < pair_square(Q(1, 10))
    assert np.isclose(pair_square(Q(str(cutoff))), .36)
    assert np.allclose(x_pair, prox(x_pair - (H @ x_pair - c)/20., .05, 1., .6))
    y_tie = x_pair - cutoff * (H @ x_pair - c)
    assert np.allclose(y_tie[[0, 2]], cutoff)
    assert np.max(np.abs(y_tie[[1, 3]])) < cutoff

    x_dense = np.array([.19, -.08, .13, -.05])
    steps = (.10, .175, .31)
    cases = (
        ("below", x_pair, lambda k: .05, None, False),
        ("endpoint_stationary", x_pair, lambda k: cutoff, x_pair, False),
        ("endpoint_escape", x_pair, lambda k: cutoff, x_escape, False),
        ("above", x_pair, lambda k: .10, None, False),
        ("variable", x_dense, lambda k: steps[k % len(steps)], None, False),
        ("gradient_error", x_dense, lambda k: steps[k % len(steps)], None, True),
    )
    rows, summaries = [], {}
    traces = {}
    for name, initial, schedule, endpoint, errors in cases:
        x = initial.copy()
        traj = [x.copy()]
        squares = 0.
        for k in range(250):
            step = schedule(k)
            err = np.zeros(4)
            if errors:
                err = (.02 / (k + 1)**.75) * np.array([(-1.)**k, -1., 0., 1.])
            squares += float(err @ err)
            y = x - step * (H @ x - c + err)
            if endpoint is not None and (k == 0 or name == "endpoint_stationary"):
                # Evaluate the indicated analytic boundary selection directly.
                x = endpoint.copy()
            else:
                x = prox(y, step, 1., .6)
            traj.append(x.copy())
            rows.append(dict(case=name, k=k+1, step=step, gradient_error=NORM(err),
                             x1=x[0], x2=x[1], x3=x[2], x4=x[3],
                             support=np.count_nonzero(x),
                             global_gap=objective(x, H, c, 1., .6) - F_star,
                             distance_to_global_set=min(NORM(s-x) for s in solutions)))
        traj = np.array(traj)
        axis = int(np.argmax(np.abs(traj[-1])))
        final_dist = min(NORM(s-traj[-1]) for s in solutions)
        identified = next((k for k in range(len(traj))
                           if np.all(traj[k:, axis] > 0.) and
                           np.count_nonzero(np.delete(traj[k:], axis, axis=1)) == 0), None)
        traces[name] = [objective(z, H, c, 1., .6) - F_star for z in traj]
        summaries[name] = dict(identified_at=identified,
                               axis=int(axis+1) if identified is not None else None,
                               final_gap=traces[name][-1], distance_to_global=final_dist,
                               accumulated_squared_error=squares)
        if name in {"below", "endpoint_stationary"}:
            assert np.max(np.abs(traj-x_pair)) < 1e-13
            assert identified is None
        else:
            assert identified is not None
            assert final_dist < (1e-3 if errors else 1e-7)
    write_csv("cycle_paths.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.75), layout="constrained")
    ax = axes[0]
    grid = np.linspace(0., .23, 180)
    ax.plot(grid, 2. * (.4 / (1. - grid))**2, color=COLORS["navy"], lw=1.7,
            label="opposite pair")
    ax.plot(grid, 2. * (.4 / (1. - 1.5 * grid))**2, color=COLORS["purple"], ls="--",
            lw=1.5, label="adjacent pair")
    ax.axhline(.36, color=COLORS["gray"], lw=.9, ls=":", label=r"$\alpha^2$")
    ax.axvline(cutoff, color=COLORS["orange"], lw=1.)
    ax.set(xlabel=r"Lower step $\ell$", ylabel="Squared pair score")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax = axes[1]
    options = (("endpoint_stationary", "endpoint stationary", "navy"),
               ("endpoint_escape", "endpoint escape", "orange"),
               ("above", "constant above", "green"),
               ("variable", "variable", "gray"),
               ("gradient_error", "variable with error", "purple"))
    for key, name, color in options:
        ax.semilogy(np.maximum(traces[key][:121], 1e-16), color=COLORS[color], lw=1.5,
                    label=name)
    ax.set(xlabel="Update", ylabel=r"$F(x^k)-F_*$")
    ax.legend(loc="lower left", fontsize=7.5, frameon=False, ncol=1)
    fig.savefig(FIGURES / "cycle.pdf", metadata=PDF_METADATA)
    plt.close(fig)
    return {"cutoff": cutoff, "global_value": F_star, "nonglobal_value": objective(x_pair, H, c, 1., .6),
            "paths": summaries}


def value_error_case():
    target = np.array([0., .4])
    H = np.eye(2)
    c = np.array([.5, .8])
    rows = []
    for k in range(22):
        eps = 2.**(-k-6)
        x = target + np.array([eps, 0.])
        new = target + np.array([eps / 2., 0.])
        y = x - .5 * (x - c)
        exact = prox(y, .5, 1., .6)
        assert NORM(exact-target) < 1e-14
        # Compute the objective difference by its analytic expression,
        # avoiding cancellation of nearly equal subproblem values.
        t = eps / 2.
        radial_change = t*t / (np.hypot(.4, t) + .4)
        model_excess = (.5-eps)*t + t*t - .6*radial_change
        assert 0. < model_excess <= t
        rows.append(dict(k=k+1, off_axis=t, model_excess=model_excess, value_bound=t,
                         global_gap=objective(new, H, c, 1., .6, .5 * c @ c) - 73./200.))
    write_csv("value_error.csv", rows)
    return rows[-1]


def qsolve(matrix, rhs):
    """Small exact Gaussian solve; matrices here are positive definite."""
    table = [list(row) + [entry] for row, entry in zip(matrix, rhs)]
    n = len(rhs)
    for j in range(n):
        row_j = table[j]
        pivot = row_j[j]
        for p in range(j, n+1):
            row_j[p] /= pivot
        for i in range(j+1, n):
            factor = table[i][j]
            for p in range(j, n+1):
                table[i][p] -= factor * row_j[p]
    solution = [Q(0)] * n
    for i in range(n-1, -1, -1):
        solution[i] = table[i][-1] - sum(table[i][j] * solution[j] for j in range(i+1, n))
    return solution


def score_square(G, d, step, indices):
    matrix = [[int(i == j) - step * G[i][j] for j in indices] for i in indices]
    sol = qsolve(matrix, [d[i] for i in indices])
    return sum(v*v for v in sol)


def member(x, y, step, tau, alpha, tol=2e-9):
    """Approximate consistency away from switches; None denotes an unresolved regime.
    Only rational or algebraic comparisons are used as mathematical certificates.
    """
    peak = np.max(np.abs(y))
    threshold = step * tau
    if abs(peak-threshold) <= tol:
        return None  # the active face is unresolved in floating arithmetic
    if peak > threshold + tol:
        return NORM(x-prox(y, step, tau, alpha)) < tol
    if peak < threshold - tol:
        height = max(0., peak - step * (tau-alpha))
        if height < tol:
            return None
        extrema = np.where(np.abs(np.abs(y)-peak) < tol)[0]
        if len(extrema)>1:
            return None
        return any(NORM(x-np.eye(len(x))[j]*np.copysign(height, y[j])) < tol for j in extrema)
    return None


def resolvent_member(G, d, step, support):
    indices = np.array(support)
    G_sub = G[np.ix_(indices, indices)]
    d_sub = d[indices]
    low = 0.
    high = 1. / np.linalg.eigvalsh(G_sub)[-1]
    identity = np.eye(len(support))
    for _ in range(50):
        mid = (low+high)/2.
        length = NORM(np.linalg.solve(identity-mid*G_sub, d_sub))
        if length < .6:
            low = mid
        else:
            high = mid
    mid = (low+high)/2.
    x = np.zeros(len(d))
    x[indices] = mid * np.linalg.solve(identity-mid*G_sub, d_sub)
    y = x-step*(G @ x-(1.-d))
    return member(x, y, step, 1., .6)


def randomized_certificate_check():
    rng = np.random.default_rng(261126)
    instances = []
    rows = []
    alpha = Q(3, 5)
    for family in ("nonnegative", "mixed"):
        for n in range(2, 8):
            for rep in range(16):
                diagonal = [Q(int(v), 20) for v in rng.integers(18, 27, n)]
                coupling = [Q(int(v), 100) for v in rng.integers(4, 18, n)]
                d = [Q(int(v), 100) for v in rng.integers(21, 54, n)]
                d[int(rng.integers(0, n))] = Q(1, 5)
                G = [[diagonal[i] * int(i == j) + coupling[i]*coupling[j]
                      for j in range(n)] for i in range(n)]
                if family == "mixed":
                    for i, j in combinations(range(n), 2):
                        G[i][j] = G[j][i] = Q(int(rng.integers(-25, 26)), 1000)
                off_diagonal = [sum(abs(G[i][j]) for j in range(n) if i != j)
                                for i in range(n)]
                assert all(G[i][i] > off_diagonal[i] for i in range(n))
                gamma = max(abs(G[i][j]) for i, j in combinations(range(n), 2))
                h = min(G[i][i] for i in range(n))
                assert h-gamma*((alpha/min(d))**2-1) > 0
                step = Q(int(rng.integers(5, 96)), 100) / max(
                    G[i][i]+off_diagonal[i] for i in range(n))
                instances.append(dict(
                    family=family, dimension=n, replicate=rep,
                    H=[[str(entry) for entry in row] for row in G],
                    c=[str(1-slack) for slack in d], tau="1", alpha="3/5",
                    lower=str(step), upper=str(step)))
                G_float = np.array(G, dtype=float)
                d_float = np.array(d, dtype=float)
                total = survivors = survivors_pairs = unresolved = 0
                for size in range(2, n+1):
                    for S in combinations(range(n), size):
                        if sum(d[i]**2 for i in S) >= alpha**2:
                            continue
                        total += 1
                        fixed = score_square(G, d, step, S) <= alpha**2
                        geo = resolvent_member(G_float,d_float,float(step),S)
                        if geo is None:
                            unresolved += 1  # exact rational score above decides
                        else:
                            assert fixed == geo
                        if fixed:
                            survivors += 1
                            survivors_pairs += int(size == 2)
                assert bool(survivors) == bool(survivors_pairs)
                gains = [max(alpha-d_i, 0) for d_i in d]
                scores = [gains[i]**2/G[i][i] for i in range(n)]
                bad_axes = 0
                for i in range(n):
                    if not gains[i]:
                        continue
                    radius = gains[i]/G[i][i]
                    rho = min(1-abs((1-d[j])-G[j][i]*radius) for j in range(n) if i != j)
                    fixed = radius >= step*max(alpha-rho, 0)
                    x = np.eye(n)[i]*float(radius)
                    y = x-float(step)*(G_float @ x-(1.-d_float))
                    geo = member(x,y,float(step),1.,.6)
                    if geo is None:
                        unresolved += 1
                    else:
                        assert fixed == geo
                    bad_axes += int(fixed and scores[i] < max(scores))
                rows.append(dict(family=family, n=n, replicate=rep, step=str(step),
                                 unresolved_float=unresolved, admissible_supports=total, surviving_supports=survivors,
                                 surviving_pairs=survivors_pairs, nonglobal_fixed_axes=bad_axes,
                                 all_start_certified=survivors+bad_axes == 0))
    (ROOT / "instances").mkdir(parents=True, exist_ok=True)
    (ROOT / "instances" / "support_cases.json").write_text(json.dumps(instances, indent=2) + "\n")
    write_csv("random_certificates.csv", rows)
    summary = {"seed": 261126}
    for family in ("nonnegative", "mixed"):
        cohort = [row for row in rows if row["family"] == family]
        summary[family] = dict(instances=len(cohort),
                               supports=sum(row["admissible_supports"] for row in cohort),
                               instances_with_survivor=sum(row["surviving_supports"] > 0 for row in cohort),
                               multisupport_survivors=sum(row["surviving_supports"] for row in cohort),
                               pair_survivors=sum(row["surviving_pairs"] for row in cohort),
                               all_start_certified=sum(row["all_start_certified"] for row in cohort))
    return summary


def large_support_screening():
    """Compare full and bounded support scans on an exact negative coupling fixture."""
    dimension = 8
    gamma = Q(1, 20)
    alpha = Q(3, 5)
    d = [Q(1, 5)] * dimension
    H = [[Q(1) if i == j else -gamma for j in range(dimension)]
         for i in range(dimension)]
    assert Q(1) - gamma * ((alpha / min(d))**2 - 1) == Q(3, 5)
    assert dimension * d[0]**2 < alpha**2

    rows = []
    expected_sizes = [(Q(2, 25), list(range(2, 9))),
                      (Q(1, 2), [2]), (Q(3, 5), [])]
    for step, expected in expected_sizes:
        assert 0 < step < 1 / (1 + gamma)
        surviving_sizes = []
        for size in range(2, dimension + 1):
            factor = 1 - step * (1 - (size - 1) * gamma)
            analytic = size * (d[0] / factor)**2
            for support in combinations(range(dimension), size):
                assert score_square(H, d, step, support) == analytic
            if analytic <= alpha**2:
                surviving_sizes.append(size)
        assert surviving_sizes == expected
        if any(size >= 6 for size in surviving_sizes):
            assert 2 in surviving_sizes
        rows.append({"step": str(step), "surviving_sizes": surviving_sizes,
                     "all_start_certified": not surviving_sizes})
    return rows


def center_only_case():
    H = np.array([[1., .01], [.01, 1.]])
    c = np.array([.8, .78])
    step = .99
    solution = np.array([.4, 0.])
    F_star = -.08
    R_squared = Q(16, 23)
    assert R_squared > (Q(3, 5)/Q(101, 100))**2
    assert R_squared*(Q(1, 99)**2+Q(1, 100)**2) < Q(1, 5)**2
    assert Q(1900, 1981) < Q(99, 100) < 1/Q(101, 100)
    rows = []
    for name, start in (("zero", np.zeros(2)), ("nonglobal_axis", np.array([0., .38])),
                        ("negative_dense", np.array([.12, .18]))):
        initial_value = objective(start, H, c, 1., .6)
        assert initial_value < 0. or name == "zero"
        x = start
        for k in range(8):
            x = prox(x-step*(H @ x-c), step, 1., .6)
            assert x[0] > 0. and x[1] == 0.
            rows.append(dict(start=name, initial_value=initial_value, k=k+1, x1=x[0], x2=x[1],
                             gap=objective(x, H, c, 1., .6)-F_star,
                             distance_to_global=NORM(solution-x)))
        assert NORM(solution-x) < 1e-14
    write_csv("center_test.csv", rows)
    return {row["start"]: row["distance_to_global"] for row in rows if row["k"] == 8}


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    local_case()
    summary = {"python": platform.python_version(), "numpy": np.__version__,
               "matplotlib": matplotlib.__version__, "published": published_case(),
               "cycle": cycle_case(), "value_error": value_error_case(),
               "center_only": center_only_case(),
               "random_certificates": randomized_certificate_check(),
               "large_support_screening": large_support_screening()}
    data = json.dumps(summary, indent=2)
    (RESULTS / "validation_summary.json").write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
