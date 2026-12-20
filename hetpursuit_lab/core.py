"""Exact-rational laboratory for post-clustering heterogeneity pursuit.

Analogue of Mikihito Nishi, "Post-Clustering Heterogeneity Pursuit in
Panel Data: A Projection Approach" (arXiv:2612.28562, submitted
17/12/2026).  Read: abstract + full HTML Sections 1-5 and 7-8 (model
(1), population K-means objective (2), exact/weak group structure
Definitions 1-2, Lemmas 1-3, projection representation (12)-(14),
weight uniqueness Section 4.2, the Section 4.3 example, estimation
(21)-(23), one-step update (25)-(26) and Remark 3, fuzzy c-means
Remark 2, projection identity (28)-(29), information criterion
(48)-(51), CV Algorithm 1, simulation design Section 8).  Not read:
asymptotic theory Section 6, empirical application Section 9 beyond
its setup, Appendix A proofs.  No number from the paper is
reproduced; every number here is from the finite analogue below.

Finite analogue.  Slopes beta_i live in R^p (p=2 unless stated) with
rational coordinates.  K baseline vertices theta*_k; some units sit
exactly on a vertex (groups G_k), others deviate (set P), possibly
inside the convex hull C(theta*) as convex combinations, possibly
outside it (projection error delta_i != 0 in (14)).

Exact layer (Fraction arithmetic throughout):

* Population K-means: enumerate every partition of N units into
  exactly K nonempty groups (restricted-growth strings), weighted
  centroids (11) with unit metrics M_i = E[x_i x_i'], objective (2).
  All global minimizers are returned, so Lemma 1 ties and Lemma 3
  closest-baseline characterizations are checked exactly, as are
  counterexamples where deviating units capture a cluster.
* Projection onto the convex hull: equality-constrained QP solved
  exactly by face enumeration (all supports, rational KKT systems);
  all optimal weights are returned, exposing non-uniqueness when
  p < K-1, plus every sparse representation in Delta_0 (19).
* Oracle moments: individual OLS analogue beta_tilde = beta + noise
  with finite-support rational noise; exact bias/MSE of OLS vs the
  oracle projection (27) by enumeration.
* Feasible estimators by full enumeration of the noise draws for
  small N: individual OLS, K-means estimator theta_hat[k_i],
  weighted-average estimator (22)/(29) projecting onto the estimated
  hull, and the one-step (26) plus further alternating updates
  (Remark 3).  Exact bias/MSE over the discrete noise distribution.
* Information criterion (49)-(51): exact distribution of K_hat over
  the same draws; population Q_J and exact penalty thresholds.
* Fuzzy c-means contrast (Remark 2): closed-form m=2 weights.

Float layer: Monte Carlo at the paper's Section 8 scale (K=3/4
vertices as in the paper, N=30K/60K, T=20/40, M=floor(c_alpha
N^alpha) deviating units with Dirichlet(1) weights), with the
individual-OLS noise approximated as N(0, I/T) and K-means run by
Lloyd's algorithm from several starts on the individual estimates.
This is an analogue of the design, not a reproduction: the paper
generates (x_it, y_it) and minimizes (21) on raw data.
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import lcm, sqrt
import random

# ---------------------------------------------------------------- vectors
# Vectors are tuples of Fraction; matrices tuples of tuples.

def vec(*xs):
    return tuple(F(x) for x in xs)


def vadd(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vsub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vscale(c, a):
    return tuple(c * x for x in a)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def norm2(a):
    return dot(a, a)


def matvec(M, a):
    return tuple(dot(row, a) for row in M)


def quad(M, a):
    """a' M a."""
    return dot(a, matvec(M, a))


def eye(p):
    return tuple(tuple(F(1) if i == j else F(0) for j in range(p))
                 for i in range(p))


def diag(*xs):
    p = len(xs)
    return tuple(tuple(F(xs[i]) if i == j else F(0) for j in range(p))
                 for i in range(p))


def solve(A, b):
    """Exact rational solve of A x = b (square).  Returns None if singular."""
    n = len(A)
    rows = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if rows[r][col] != 0), None)
        if piv is None:
            return None
        rows[col], rows[piv] = rows[piv], rows[col]
        pv = rows[col][col]
        rows[col] = [x / pv for x in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[col])]
    return tuple(rows[i][n] for i in range(n))


def solve_lstsq(A, b):
    """Rational least squares via normal equations; free variables = 0.

    Returns (x, rank_deficient).  Used for the vertex update (26) when
    the weight Gram matrix sum_i w_i w_i' is singular.
    """
    n = len(A[0])
    G = tuple(tuple(sum((A[r][i] * A[r][j] for r in range(len(A))), F(0))
                    for j in range(n)) for i in range(n))
    g = tuple(sum((A[r][i] * b[r] for r in range(len(A))), F(0))
              for i in range(n))
    rows = [list(G[i]) + [g[i]] for i in range(n)]
    piv_cols = []
    r = 0
    for col in range(n):
        piv = next((rr for rr in range(r, n) if rows[rr][col] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][col]
        rows[r] = [x / pv for x in rows[r]]
        for rr in range(n):
            if rr != r and rows[rr][col] != 0:
                f = rows[rr][col]
                rows[rr] = [x - f * y for x, y in zip(rows[rr], rows[r])]
        piv_cols.append(col)
        r += 1
    x = [F(0)] * n
    for i, col in enumerate(piv_cols):
        x[col] = rows[i][n]
    return tuple(x), len(piv_cols) < n


# ---------------------------------------------------------------- partitions

def partitions(n, k):
    """Restricted-growth strings: assignments of n units to exactly k
    nonempty groups, canonical under relabeling.  Count = Stirling S(n,k).
    """
    if k == 1:
        yield (0,) * n
        return
    if n == k:
        yield tuple(range(n))
        return
    # generate via recursion with pruning: need enough units left to
    # open the remaining groups
    assign = [0] * n

    def rec(i, opened):
        if i == n:
            if opened == k:
                yield tuple(assign)
            return
        for g in range(min(opened + 1, k)):
            # prune: even opening a new group at every remaining unit
            # must be able to reach k groups
            new_opened = opened + (1 if g == opened else 0)
            if new_opened + (n - i - 1) < k:
                continue
            assign[i] = g
            yield from rec(i + 1, new_opened)

    yield from rec(0, 0)


def stirling2(n, k):
    if k == 0:
        return int(n == 0)
    s = [0] * (k + 1)
    s[0] = 1
    for i in range(1, n + 1):
        for j in range(min(i, k), 0, -1):
            s[j] = j * s[j] + s[j - 1]
        s[0] = 0
    return s[k]


# ---------------------------------------------------------------- K-means

def group_centroids(points, assign, k, metrics=None):
    """Weighted centroids (11): theta_g = (sum M_i)^-1 sum M_i beta_i."""
    p = len(points[0])
    cents = []
    for g in range(k):
        members = [i for i in range(len(points)) if assign[i] == g]
        if metrics is None:
            s = [F(0)] * p
            for i in members:
                for j in range(p):
                    s[j] += points[i][j]
            cents.append(tuple(x / len(members) for x in s))
        else:
            A = [[F(0)] * p for _ in range(p)]
            b = [F(0)] * p
            for i in members:
                Mi = metrics[i]
                Mb = matvec(Mi, points[i])
                for r in range(p):
                    b[r] += Mb[r]
                    for c in range(p):
                        A[r][c] += Mi[r][c]
            cents.append(solve(tuple(tuple(row) for row in A), tuple(b)))
    return cents


def kmeans_objective(points, assign, k, metrics=None):
    """Population objective (2) times N: sum_i (beta_i-theta)'M_i(beta_i-theta)."""
    cents = group_centroids(points, assign, k, metrics)
    total = F(0)
    for i, pt in enumerate(points):
        d = vsub(pt, cents[assign[i]])
        total += norm2(d) if metrics is None else quad(metrics[i], d)
    return total, cents


def population_kmeans(points, k, metrics=None):
    """All global minimizers of (2) over partitions into exactly k groups.

    Returns (objective_times_N, [(assign, centroids), ...]).
    """
    best = None
    sols = []
    for assign in partitions(len(points), k):
        obj, cents = kmeans_objective(points, assign, k, metrics)
        if best is None or obj < best:
            best, sols = obj, [(assign, cents)]
        elif obj == best:
            sols.append((assign, cents))
    return best, sols


def population_kmeans_int(points, k):
    """All global minimizers of (2) with M_i = I, integer arithmetic.

    Same return as population_kmeans.  Use for larger N where the
    Fraction enumeration is slow; verified identical in tests.
    """
    L = 1
    for pt in points:
        for x in pt:
            L = lcm(L, x.denominator)
    pts = [tuple(int(x * L) for x in pt) for pt in points]
    n = len(pts)
    p = len(pts[0])
    ss_total = sum(sum(x * x for x in pt) for pt in pts)
    best_num, best_lcm, sols = None, 1, []
    for assign, groups, counts, mults, Lc in _partition_structs(n, k):
        sums = []
        score = 0
        for g in range(k):
            sm = [0] * p
            for i in groups[g]:
                pt = pts[i]
                for j in range(p):
                    sm[j] += pt[j]
            sums.append(sm)
            score += mults[g] * sum(x * x for x in sm)
        if best_num is None or score * best_lcm > best_num * Lc:
            best_num, best_lcm = score, Lc
            sols = [(assign, sums, counts)]
        elif score * best_lcm == best_num * Lc:
            sols.append((assign, sums, counts))
    obj = (F(ss_total) - F(best_num, best_lcm)) / (L * L)
    out = []
    for assign, sums, counts in sols:
        cents = [tuple(F(sums[g][j], L * counts[g]) for j in range(p))
                 for g in range(k)]
        out.append((assign, cents))
    return obj, out


def closest_baseline(beta, vertices, metric=None):
    """argmin_k (beta-theta_k)' M (beta-theta_k); returns (k, [distances])."""
    ds = []
    for th in vertices:
        d = vsub(beta, th)
        ds.append(norm2(d) if metric is None else quad(metric, d))
    return min(range(len(vertices)), key=lambda k: ds[k]), ds


# ---------------------------------------------------------------- projection

def _face_qp(point, verts, metric):
    """min ||point - V w||_M^2 s.t. sum w = 1 (no sign constraint).

    Returns (w, objective) or None if the KKT system is singular
    (affinely dependent face).
    """
    m = len(verts)
    p = len(point)
    # Gram G_ab = v_a' M v_b ; c_a = v_a' M point
    Mv = [matvec(metric, v) for v in verts]
    G = [[dot(verts[a], Mv[b]) for b in range(m)] for a in range(m)]
    c = [dot(point, Mv[a]) for a in range(m)]
    # KKT [G 1; 1' 0] [w; lam] = [c; 1]
    A = [tuple(G[a] + [F(1)]) for a in range(m)]
    A.append(tuple([F(1)] * m + [F(0)]))
    sol = solve(tuple(A), tuple(c + [F(1)]))
    if sol is None:
        return None
    w = sol[:m]
    proj = [F(0)] * p
    for a in range(m):
        for j in range(p):
            proj[j] += w[a] * verts[a][j]
    d = vsub(point, tuple(proj))
    return w, quad(metric, d), tuple(proj)


def _project_triangle(point, vertices):
    """Fast exact projection onto a triangle (K=3, p=2, metric I):
    barycentric coordinates; if outside, segment projections.
    Returns same dict as project_hull, or None if vertices collinear."""
    (x0, y0), (x1, y1), (x2, y2) = vertices
    px, py = point
    d1x, d1y = x1 - x0, y1 - y0
    d2x, d2y = x2 - x0, y2 - y0
    det = d1x * d2y - d1y * d2x
    if det == 0:
        return None
    rx, ry = px - x0, py - y0
    w1 = (rx * d2y - ry * d2x) / det
    w2 = (d1x * ry - d1y * rx) / det
    w0 = 1 - w1 - w2
    if w0 >= 0 and w1 >= 0 and w2 >= 0:
        return {"proj": (px, py), "obj": F(0),
                "weights": [(w0, w1, w2)]}
    best = None
    opt = []
    proj = None
    verts = vertices
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ax, ay = verts[a]
        bx, by = verts[b]
        dx, dy = bx - ax, by - ay
        t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
        if t < 0:
            t = F(0)
        elif t > 1:
            t = F(1)
        qx, qy = ax + t * dx, ay + t * dy
        obj = (px - qx) ** 2 + (py - qy) ** 2
        w = [F(0)] * 3
        w[a] = 1 - t
        w[b] = t
        w = tuple(w)
        if best is None or obj < best:
            best, proj, opt = obj, (qx, qy), [w]
        elif obj == best and w not in opt:
            opt.append(w)
    return {"proj": proj, "obj": best, "weights": opt}


def project_hull(point, vertices, metric=None):
    """Exact projection of point onto C(vertices) under metric M.

    Face enumeration over all supports (fast barycentric path for a
    triangle under the identity metric, verified against face
    enumeration in tests).  Returns dict with the unique projected
    point, objective ||point-proj||_M^2, and the list of ALL optimal
    weights (more than one iff weights are not unique).
    """
    p = len(point)
    if metric is None:
        metric = eye(p)
    K = len(vertices)
    if K == 3 and p == 2 and metric == eye(2):
        fast = _project_triangle(point, vertices)
        if fast is not None:
            return fast
    best = None
    opt_weights = []
    proj = None
    for size in range(1, K + 1):
        for support in combinations(range(K), size):
            verts = [vertices[s] for s in support]
            res = _face_qp(point, verts, metric)
            if res is None:
                continue
            w_face, obj, pr = res
            if any(x < 0 for x in w_face):
                continue
            w = [F(0)] * K
            for s, x in zip(support, w_face):
                w[s] = x
            w = tuple(w)
            if best is None or obj < best:
                best, proj, opt_weights = obj, pr, [w]
            elif obj == best and w not in opt_weights:
                opt_weights.append(w)
    return {"proj": proj, "obj": best, "weights": opt_weights}


def sparse_representations(point, vertices):
    """All w in Delta_0 (19) with V w = point exactly (support <= p+1),
    for the p < K-1 case.  Each representation as a full weight tuple."""
    p = len(point)
    K = len(vertices)
    out = []
    for size in range(1, min(p + 1, K) + 1):
        for support in combinations(range(K), size):
            # solve [V_S; 1'] w = [point; 1] in least-squares-exact sense:
            # use normal equations and verify exactness
            A = []
            for j in range(p):
                A.append(tuple(vertices[s][j] for s in support))
            A.append(tuple(F(1) for _ in support))
            b = tuple(point) + (F(1),)
            w_face, deficient = solve_lstsq(tuple(A), b)
            if deficient:
                continue
            if any(x < 0 for x in w_face):
                continue
            # verify
            recon = [F(0)] * p
            for s, x in zip(support, w_face):
                for j in range(p):
                    recon[j] += x * vertices[s][j]
            if tuple(recon) != tuple(point) or sum(w_face) != 1:
                continue
            w = [F(0)] * K
            for s, x in zip(support, w_face):
                w[s] = x
            if tuple(w) not in out:
                out.append(tuple(w))
    return out


def affinely_independent(vertices):
    """True iff columns are affinely independent (Section 4.2)."""
    K = len(vertices)
    if K == 1:
        return True
    diffs = [vsub(vertices[k], vertices[0]) for k in range(1, K)]
    # rank of diffs as rows
    rows = [list(d) for d in diffs]
    rank = 0
    p = len(vertices[0])
    for col in range(p):
        piv = next((r for r in range(rank, len(rows)) if rows[r][col] != 0),
                   None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        pv = rows[rank][col]
        rows[rank] = [x / pv for x in rows[rank]]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[rank])]
        rank += 1
    return rank == K - 1


def cancellation(beta, w, vertices):
    """Decomposition (20): per coordinate, positive and negative parts."""
    p = len(beta)
    pos, neg = [], []
    for j in range(p):
        pos.append(sum((w[k] * vertices[k][j] for k in range(len(w))
                        if vertices[k][j] > 0), F(0)))
        neg.append(sum((-w[k] * vertices[k][j] for k in range(len(w))
                        if vertices[k][j] < 0), F(0)))
    return tuple(pos), tuple(neg)


# ---------------------------------------------------------------- noise

def axis_noise(a):
    """4-point noise {(+-a,0),(0,+-a)} each prob 1/4 (p=2)."""
    a = F(a)
    return [(vec(a, 0), F(1, 4)), (vec(-a, 0), F(1, 4)),
            (vec(0, a), F(1, 4)), (vec(0, -a), F(1, 4))]


def grid_noise(a):
    """9-point noise: each coordinate in {-a,0,a} with probs (1/4,1/2,1/4),
    independent across coordinates.  Var per coordinate = a^2/2."""
    a = F(a)
    one = [(-a, F(1, 4)), (F(0), F(1, 2)), (a, F(1, 4))]
    return [(vec(x, y), px * py) for x, px in one for y, py in one]


def oracle_moments(beta, vertices, noise):
    """Exact bias/MSE of individual OLS and oracle projection (27)."""
    p = len(beta)
    out = {}
    for name in ("ols", "proj"):
        bias = [F(0)] * p
        mse = F(0)
        for e, prob in noise:
            tilde = vadd(beta, e)
            est = tilde if name == "ols" else project_hull(tilde, vertices)["proj"]
            d = vsub(est, beta)
            for j in range(p):
                bias[j] += prob * d[j]
            mse += prob * norm2(d)
        out[name] = {"bias": tuple(bias), "mse": mse}
    return out


# ---------------------------------------------------------------- feasible

def _scaled_ints(betas, noise):
    """Common-denominator integer representation for fast K-means."""
    L = 1
    for b in betas:
        for x in b:
            L = lcm(L, x.denominator)
    for e, _ in noise:
        for x in e:
            L = lcm(L, x.denominator)
    beta_int = [tuple(int(x * L) for x in b) for b in betas]
    noise_int = [tuple(int(x * L) for x in e) for e, _ in noise]
    return L, beta_int, noise_int


_PART_CACHE = {}


def _partition_structs(n, k):
    """Precomputed (assign, groups, counts, multipliers, lcm_counts)."""
    if (n, k) not in _PART_CACHE:
        structs = []
        for assign in partitions(n, k):
            groups = tuple(tuple(i for i in range(n) if assign[i] == g)
                           for g in range(k))
            counts = tuple(len(g) for g in groups)
            L = 1
            for c in counts:
                L = lcm(L, c)
            mults = tuple(L // c for c in counts)
            structs.append((assign, groups, counts, mults, L))
        _PART_CACHE[(n, k)] = structs
    return _PART_CACHE[(n, k)]


def _kmeans_int(points_int, k, part_list=None):
    """Global K-means on integer points via precomputed partitions.
    Integer arithmetic only: minimizing ss - sum_g ||S_g||^2/n_g is
    equivalent to maximizing sum_g ||S_g||^2 * (lcm/n_g) / lcm, compared
    across partitions by cross-multiplication.
    Returns (objective_times_N as Fraction in scaled units,
    assign, (sums, counts))."""
    n = len(points_int)
    p = len(points_int[0])
    ss_total = sum(sum(x * x for x in pt) for pt in points_int)
    best_num = None  # maximize best_num / best_lcm
    best_lcm = 1
    best_assign = None
    best_groups = None
    for assign, groups, counts, mults, L in _partition_structs(n, k):
        sums = []
        score = 0
        for g in range(k):
            s = [0] * p
            for i in groups[g]:
                pt = points_int[i]
                for j in range(p):
                    s[j] += pt[j]
            sums.append(s)
            score += mults[g] * sum(x * x for x in s)
        if best_num is None or score * best_lcm > best_num * L:
            best_num, best_lcm = score, L
            best_assign = assign
            best_groups = (sums, list(counts))
    obj = F(ss_total) - F(best_num, best_lcm)
    return obj, best_assign, best_groups


def update_vertices(tildes, weights, K):
    """Vertex update (26) in the tilde analogue: minimize
    sum_i ||tilde_i - Theta w_i||^2 over Theta (p x K).
    Returns (vertices, rank_deficient)."""
    p = len(tildes[0])
    # Gram G = sum_i w_i w_i' once; solve G Theta' = sum_i w_i tilde_i'
    G = tuple(tuple(sum((w[a] * w[b] for w in weights), F(0))
                    for b in range(K)) for a in range(K))
    cols = []
    deficient = False
    for j in range(p):
        g = tuple(sum((weights[i][a] * tildes[i][j]
                       for i in range(len(tildes))), F(0))
                  for a in range(K))
        x = solve(G, g)
        if x is None:
            deficient = True
            A = tuple(tuple(w) for w in weights)
            x, _ = solve_lstsq(A, tuple(t[j] for t in tildes))
        cols.append(x)
    vertices = [tuple(cols[j][k] for j in range(p)) for k in range(K)]
    return vertices, deficient


def feasible_exact(betas, vertices_true, K, noise, n_updates=5,
                   true_weights=None):
    """Exact bias/MSE of feasible estimators by enumerating all noise draws.

    Estimators: ols, kmeans, wa (22), wa1..wa{n_updates} alternating
    updates (26)+reprojection, oracle (projection on true hull).
    MSE/bias averaged over units and draws.  Per-draw estimators are
    exact Fractions and the draw enumeration is complete; the moment
    accumulators are float (exact rational accumulation explodes:
    updated-weight denominators reach ~40 digits), so returned
    moments are float sums over the exact enumeration.  wa and wa1
    are exact per draw; wa2 and beyond continue the alternating
    iteration in float, because exact rational denominators explode
    doubly-exponentially across updates (~40 digits after one update
    in the benchmark scenario).
    Also: vertex error (best label matching), assignment accuracy vs
    closest true baseline, weight MSE when true_weights given,
    singular-update count, number of draws with tied K-means minima
    is not tracked (first canonical minimizer used).
    """
    n = len(betas)
    p = len(betas[0])
    L, beta_int, noise_int = _scaled_ints(betas, noise)
    names = ["ols", "kmeans", "wa"] + [f"wa{r}" for r in range(1, n_updates + 1)] \
        + ["oracle"]
    bias_sum = {nm: [0.0] * p for nm in names}
    mse_sum = {nm: 0.0 for nm in names}
    mse_unit = {nm: [0.0] * n for nm in names}
    vertex_err = 0.0
    assign_correct = 0.0
    weight_mse = 0.0
    singular = 0
    closest_true = [closest_baseline(b, vertices_true)[0] for b in betas]
    oracle_cache = {}
    # uniform noise probabilities: accumulate unweighted, divide at end
    uniform = len({prob for _, prob in noise}) == 1
    n_draws = len(noise) ** n
    total_prob = F(0)
    perms = list(permutations(range(K)))
    for draw in product(range(len(noise)), repeat=n):
        if uniform:
            prob = F(1, n_draws)
        else:
            prob = F(1)
            for idx in draw:
                prob *= noise[idx][1]
        total_prob += prob
        tildes = [(betas[i][0] + noise[draw[i]][0][0],
                   betas[i][1] + noise[draw[i]][0][1]) if p == 2
                  else vadd(betas[i], noise[draw[i]][0]) for i in range(n)]
        points_int = [tuple(beta_int[i][j] + noise_int[draw[i]][j]
                            for j in range(p)) for i in range(n)]
        _, assign, (sums, counts) = _kmeans_int(points_int, K)
        theta_hat = [tuple(F(sums[g][j], L * counts[g]) for j in range(p))
                     for g in range(K)]
        # label matching estimated -> true vertices (inline squared dist)
        err_mat = [[(theta_hat[g][0] - vertices_true[h][0]) ** 2
                    + (theta_hat[g][1] - vertices_true[h][1]) ** 2
                    for h in range(K)] for g in range(K)] if p == 2 else None
        best_perm, best_err = None, None
        for perm in perms:
            if err_mat is not None:
                err = sum(err_mat[g][perm[g]] for g in range(K))
            else:
                err = sum((norm2(vsub(theta_hat[g], vertices_true[perm[g]]))
                           for g in range(K)), F(0))
            if best_err is None or err < best_err:
                best_err, best_perm = err, perm
        vertex_err += float(prob) * float(best_err) / K
        for i in range(n):
            if best_perm[assign[i]] == closest_true[i]:
                assign_correct += float(prob) / n
        oracle_est = []
        for t in tildes:
            if t not in oracle_cache:
                oracle_cache[t] = project_hull(t, vertices_true)["proj"]
            oracle_est.append(oracle_cache[t])
        ests = {"ols": tildes,
                "kmeans": [theta_hat[assign[i]] for i in range(n)],
                "oracle": oracle_est}
        # weighted average + alternating updates
        theta_cur = theta_hat
        weights = None
        theta_float = None
        for r in range(0, n_updates + 1):
            if r >= 2 and p == 2:
                # float continuation of the alternating iteration
                if theta_float is None:
                    theta_float = [(float(th[0]), float(th[1]))
                                   for th in theta_cur]
                tildes_f = [(float(t[0]), float(t[1])) for t in tildes]
                w_f = [_proj_float(t, theta_float) for t in tildes_f]
                est = [tuple(sum(w_f[i][k] * theta_float[k][j]
                                  for k in range(K)) for j in range(2))
                       for i in range(n)]
                ests[f"wa{r}"] = est
                if r < n_updates:
                    A = [[sum(w_f[i][a] * w_f[i][b] for i in range(n))
                          for b in range(K)] for a in range(K)]
                    cols = []
                    for j in range(2):
                        rhs = [sum(w_f[i][a] * tildes_f[i][j]
                                   for i in range(n)) for a in range(K)]
                        sol = _solve_float([row[:] for row in A], rhs)
                        if sol is None:
                            singular += 1
                            sol = [theta_float[k][j] for k in range(K)]
                        cols.append(sol)
                    theta_float = [(cols[0][k], cols[1][k])
                                   for k in range(K)]
                continue
            weights = [project_hull(tildes[i], theta_cur)["weights"][0]
                       for i in range(n)]
            if p == 2:
                est = []
                for i in range(n):
                    w = weights[i]
                    ex = F(0)
                    ey = F(0)
                    for k in range(K):
                        if w[k]:
                            ex += w[k] * theta_cur[k][0]
                            ey += w[k] * theta_cur[k][1]
                    est.append((ex, ey))
            else:
                est = [tuple(sum((weights[i][k] * theta_cur[k][j]
                                  for k in range(K)), F(0)) for j in range(p))
                       for i in range(n)]
            ests["wa" if r == 0 else f"wa{r}"] = est
            if r == 0 and true_weights is not None:
                for i in range(n):
                    w_perm = [F(0)] * K
                    for g in range(K):
                        w_perm[best_perm[g]] = weights[i][g]
                    weight_mse += float(prob) * float(sum(
                        (w_perm[k] - true_weights[i][k]) ** 2
                        for k in range(K))) / n
            if r < n_updates:
                theta_cur, deficient = update_vertices(tildes, weights, K)
                if deficient:
                    singular += 1
        for nm in names:
            est = ests[nm]
            bs = bias_sum[nm]
            mu = mse_unit[nm]
            for i in range(n):
                if p == 2:
                    dx = float(est[i][0] - betas[i][0])
                    dy = float(est[i][1] - betas[i][1])
                    bs[0] += float(prob) * dx / n
                    bs[1] += float(prob) * dy / n
                    q = float(prob) * (dx * dx + dy * dy)
                else:
                    d = vsub(est[i], betas[i])
                    for j in range(p):
                        bs[j] += float(prob) * float(d[j]) / n
                    q = float(prob) * float(norm2(d))
                mse_sum[nm] += q / n
                mu[i] += q
    assert total_prob == 1
    return {
        "names": names,
        "bias": {nm: tuple(bias_sum[nm]) for nm in names},
        "mse": mse_sum,
        "mse_unit": mse_unit,
        "vertex_err": vertex_err,
        "assign_acc": assign_correct,
        "weight_mse": weight_mse if true_weights is not None else None,
        "singular_updates": singular,
        "n_draws": len(noise) ** n,
    }


def ic_exact(betas, K_true, noise, K_max=4, c_values=(F(1, 2), F(1), F(2)),
             T_values=(20, 40)):
    """Exact distribution of K_hat from criterion (49)-(51).

    Q_J = (1/N) min partition objective on individual estimates
    (analogue of (48) with M_i = I).  lambda = c * Q_{K_max} / sqrt(T)
    (float, as in (51)); penalty p*J*lambda.  Returns
    {(c,T): {J: probability}} with exact Fraction probabilities, plus
    population Q_J (no noise) as Fractions.
    """
    n = len(betas)
    p = len(betas[0])
    L, beta_int, noise_int = _scaled_ints(betas, noise)
    part_lists = {J: list(partitions(n, J)) for J in range(1, K_max + 1)}
    # population Q_J
    pop_q = {}
    for J in range(1, K_max + 1):
        obj, _, _ = _kmeans_int(beta_int, J, part_lists[J])
        pop_q[J] = obj / (L * L * n)
    dist = {(c, T): {J: F(0) for J in range(1, K_max + 1)}
            for c in c_values for T in T_values}
    for draw in product(range(len(noise)), repeat=n):
        prob = F(1)
        for idx in draw:
            prob *= noise[idx][1]
        points_int = [tuple(beta_int[i][j] + noise_int[draw[i]][j]
                            for j in range(p)) for i in range(n)]
        q = {}
        for J in range(1, K_max + 1):
            obj, _, _ = _kmeans_int(points_int, J, part_lists[J])
            q[J] = float(obj) / (L * L * n)
        for c in c_values:
            for T in T_values:
                lam = float(c) * q[K_max] / sqrt(T)
                khat = min(range(1, K_max + 1),
                           key=lambda J: q[J] + p * J * lam)
                dist[(c, T)][khat] += prob
    return {"pop_q": pop_q, "dist": dist}


def fuzzy_weights(tilde, vertices, c0=F(0)):
    """Fuzzy c-means m=2 minimizer (Remark 2): w_k prop.to 1/d_k with
    d_k = ||tilde - theta_k||^2 + c0 (c0 = residual-variance constant
    in F_{2,i}).  Exact Fractions."""
    ds = [norm2(vsub(tilde, th)) + c0 for th in vertices]
    zeros = [k for k, d in enumerate(ds) if d == 0]
    if zeros:  # c0=0 and tilde exactly on vertex/vertices: limit weight
        return tuple(F(1, len(zeros)) if k in zeros else F(0)
                     for k in range(len(vertices)))
    inv = [F(1) / d for d in ds]
    s = sum(inv, F(0))
    return tuple(x / s for x in inv)


# ---------------------------------------------------------------- MC float

def _proj_float(point, verts):
    """Float projection onto convex hull of verts (p=2, K<=4) by face
    enumeration with float linear solves."""
    K = len(verts)
    if K == 3:
        (x0, y0), (x1, y1), (x2, y2) = verts
        px, py = point
        d1x, d1y = x1 - x0, y1 - y0
        d2x, d2y = x2 - x0, y2 - y0
        det = d1x * d2y - d1y * d2x
        if abs(det) > 1e-14:
            rx, ry = px - x0, py - y0
            w1 = (rx * d2y - ry * d2x) / det
            w2 = (d1x * ry - d1y * rx) / det
            w0 = 1.0 - w1 - w2
            if w0 >= 0 and w1 >= 0 and w2 >= 0:
                return [w0, w1, w2]
            best = None
            best_w = None
            for a, b in ((0, 1), (1, 2), (2, 0)):
                ax, ay = verts[a]
                bx, by = verts[b]
                dx, dy = bx - ax, by - ay
                t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
                t = max(0.0, min(1.0, t))
                qx, qy = ax + t * dx, ay + t * dy
                obj = (px - qx) ** 2 + (py - qy) ** 2
                if best is None or obj < best:
                    w = [0.0, 0.0, 0.0]
                    w[a] = 1.0 - t
                    w[b] = t
                    best, best_w = obj, w
            return best_w
    best = None
    best_w = None
    for size in range(1, K + 1):
        for support in combinations(range(K), size):
            m = size
            # KKT system size m+1
            A = [[sum(verts[support[a]][j] * verts[support[b]][j]
                      for j in range(2)) for b in range(m)] + [1.0]
                 for a in range(m)]
            A.append([1.0] * m + [0.0])
            b = [sum(point[j] * verts[s][j] for j in range(2))
                 for s in support] + [1.0]
            sol = _solve_float(A, b)
            if sol is None:
                continue
            w_face = sol[:m]
            if any(x < -1e-12 for x in w_face):
                continue
            w = [0.0] * K
            for s, x in zip(support, w_face):
                w[s] = max(x, 0.0)
            sw = sum(w)
            w = [x / sw for x in w]
            proj = [sum(w[k] * verts[k][j] for k in range(K)) for j in range(2)]
            obj = (point[0] - proj[0]) ** 2 + (point[1] - proj[1]) ** 2
            if best is None or obj < best:
                best, best_w = obj, w
    return best_w


def _solve_float(A, b):
    n = len(A)
    rows = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[piv][col]) < 1e-14:
            return None
        rows[col], rows[piv] = rows[piv], rows[col]
        pv = rows[col][col]
        rows[col] = [x / pv for x in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[col])]
    return [rows[i][n] for i in range(n)]


def _lloyd(points, K, rng, starts=5):
    """K-means by Lloyd from several starts; returns (centroids, assign)."""
    n = len(points)
    best = None
    for _ in range(starts):
        cents = [list(points[i]) for i in rng.sample(range(n), K)]
        assign = [0] * n
        for _ in range(100):
            changed = False
            for i, pt in enumerate(points):
                g = min(range(K), key=lambda k: (pt[0] - cents[k][0]) ** 2
                        + (pt[1] - cents[k][1]) ** 2)
                if g != assign[i]:
                    assign[i] = g
                    changed = True
            new = [[0.0, 0.0] for _ in range(K)]
            cnt = [0] * K
            for i, pt in enumerate(points):
                cnt[assign[i]] += 1
                new[assign[i]][0] += pt[0]
                new[assign[i]][1] += pt[1]
            for k in range(K):
                if cnt[k]:
                    cents[k] = [new[k][0] / cnt[k], new[k][1] / cnt[k]]
            if not changed:
                break
        obj = sum((pt[0] - cents[assign[i]][0]) ** 2
                  + (pt[1] - cents[assign[i]][1]) ** 2
                  for i, pt in enumerate(points))
        if best is None or obj < best[0]:
            best = (obj, [tuple(c) for c in cents], list(assign))
    return best[1], best[2]


def mc_paper_scale(K=3, N=None, T=20, alpha=0.5, reps=60, seed=20261221,
                   delta_out=0.0):
    """Monte Carlo analogue of the Section 8 design.

    Vertices as in the paper; N=30K by default; M=floor(c_alpha N^alpha)
    units get Dirichlet(1) weights (beta = Theta w, delta=0), plus an
    optional outward shift delta_out along (1,1)/sqrt(2) for deviating
    units (projection error).  Individual estimates tilde = beta +
    N(0, I/T).  Estimators: ols, kmeans, wa, wa1.  Returns mean bias
    of coordinate 1 and mean RMSE across reps (paper's measures).
    """
    verts = [(2.0, 3.0), (0.0, -2.0), (3.0, 0.0), (1.0, -3.0)][:K]
    if N is None:
        N = 30 * K
    c_alpha = 0.6 if alpha == 0.8 else 0.8 if alpha == 0.7 else 1.0
    M = int(c_alpha * N ** alpha)
    rng = random.Random(seed)
    names = ["ols", "kmeans", "wa", "wa1"]
    bias_acc = {nm: 0.0 for nm in names}
    rmse_acc = {nm: 0.0 for nm in names}
    sd = 1.0 / sqrt(T)
    for _ in range(reps):
        betas = []
        for i in range(N):
            betas.append(list(verts[i // (N // K)]))
        for i in rng.sample(range(N), M):
            w = [rng.expovariate(1.0) for _ in range(K)]
            sw = sum(w)
            w = [x / sw for x in w]
            betas[i] = [sum(w[k] * verts[k][j] for k in range(K))
                        + delta_out / sqrt(2) for j in range(2)]
        tildes = [(b[0] + rng.gauss(0, sd), b[1] + rng.gauss(0, sd))
                  for b in betas]
        cents, assign = _lloyd(tildes, K, rng)
        ests = {"ols": tildes,
                "kmeans": [cents[assign[i]] for i in range(N)]}
        theta_cur = cents
        for r, nm in enumerate(["wa", "wa1"]):
            weights = [_proj_float(t, theta_cur) for t in tildes]
            ests[nm] = [tuple(sum(weights[i][k] * theta_cur[k][j]
                                  for k in range(K)) for j in range(2))
                        for i in range(N)]
            if r == 0:
                # one-step update (26), float normal equations per coord
                A = [[sum(weights[i][a] * weights[i][b] for i in range(N))
                      for b in range(K)] for a in range(K)]
                cols = []
                for j in range(2):
                    rhs = [sum(weights[i][a] * tildes[i][j]
                               for i in range(N)) for a in range(K)]
                    cols.append(_solve_float([row[:] for row in A], rhs))
                theta_cur = [tuple(cols[j][k] for j in range(2))
                             for k in range(K)]
        for nm in names:
            bias_acc[nm] += sum(ests[nm][i][0] - betas[i][0]
                                for i in range(N)) / N
            rmse_acc[nm] += sqrt(sum((ests[nm][i][0] - betas[i][0]) ** 2
                                     + (ests[nm][i][1] - betas[i][1]) ** 2
                                     for i in range(N)) / N)
    return {"K": K, "N": N, "T": T, "alpha": alpha, "M": M, "reps": reps,
            "bias1": {nm: bias_acc[nm] / reps for nm in names},
            "rmse": {nm: rmse_acc[nm] / reps for nm in names}}


def cv_choice_mc(K=3, N=90, T=20, alpha=0.5, delta_out=0.0, reps=60,
                 seed=20261221):
    """Split-sample analogue of CV Algorithm 1: two independent halves
    tilde_a, tilde_b (noise var 2/T each).  Fit WA on half a, compare
    prediction error on half b against OLS from half a; choose WA if
    CV < 0.  Returns choice frequency and true RMSE of chosen vs each.
    """
    verts = [(2.0, 3.0), (0.0, -2.0), (3.0, 0.0), (1.0, -3.0)][:K]
    c_alpha = 0.6 if alpha == 0.8 else 0.8 if alpha == 0.7 else 1.0
    M = int(c_alpha * N ** alpha)
    rng = random.Random(seed)
    sd = sqrt(2.0 / T)
    choose_wa = 0
    rmse = {"wa": 0.0, "ols": 0.0, "chosen": 0.0, "oracle_choice": 0.0}
    for _ in range(reps):
        betas = [list(verts[i // (N // K)]) for i in range(N)]
        for i in rng.sample(range(N), M):
            w = [rng.expovariate(1.0) for _ in range(K)]
            sw = sum(w)
            w = [x / sw for x in w]
            betas[i] = [sum(w[k] * verts[k][j] for k in range(K))
                        + delta_out / sqrt(2) for j in range(2)]
        ta = [(b[0] + rng.gauss(0, sd), b[1] + rng.gauss(0, sd)) for b in betas]
        tb = [(b[0] + rng.gauss(0, sd), b[1] + rng.gauss(0, sd)) for b in betas]
        cents, _ = _lloyd(ta, K, rng)
        wa = []
        for t in ta:
            w = _proj_float(t, cents)
            wa.append(tuple(sum(w[k] * cents[k][j] for k in range(K))
                            for j in range(2)))
        cv = sum((tb[i][0] - wa[i][0]) ** 2 + (tb[i][1] - wa[i][1]) ** 2
                 - (tb[i][0] - ta[i][0]) ** 2 - (tb[i][1] - ta[i][1]) ** 2
                 for i in range(N)) / N
        def true_rmse(est):
            return sqrt(sum((est[i][0] - betas[i][0]) ** 2
                            + (est[i][1] - betas[i][1]) ** 2
                            for i in range(N)) / N)
        r_wa, r_ols = true_rmse(wa), true_rmse(ta)
        rmse["wa"] += r_wa
        rmse["ols"] += r_ols
        if cv < 0:
            choose_wa += 1
            rmse["chosen"] += r_wa
        else:
            rmse["chosen"] += r_ols
        rmse["oracle_choice"] += min(r_wa, r_ols)
    return {"choose_wa_freq": choose_wa / reps,
            "rmse": {k: v / reps for k, v in rmse.items()},
            "M": M, "reps": reps}


def mc_ic(K=3, N=None, T=20, alpha=0.5, c_values=(0.5, 1.0, 2.0, 4.0),
          reps=100, seed=20261221, K_max=5):
    """Monte Carlo distribution of K_hat from criterion (49)-(51) at
    Section 8 scale.  Q_J from Lloyd K-means on individual estimates,
    lambda = c * Q_{K_max} / sqrt(T), penalty p*J*lambda (p=2)."""
    verts = [(2.0, 3.0), (0.0, -2.0), (3.0, 0.0), (1.0, -3.0)][:K]
    if N is None:
        N = 30 * K
    c_alpha = 0.6 if alpha == 0.8 else 0.8 if alpha == 0.7 else 1.0
    M = int(c_alpha * N ** alpha)
    rng = random.Random(seed)
    sd = 1.0 / sqrt(T)
    dist = {c: {J: 0 for J in range(1, K_max + 1)} for c in c_values}
    for _ in range(reps):
        betas = [list(verts[i // (N // K)]) for i in range(N)]
        for i in rng.sample(range(N), M):
            w = [rng.expovariate(1.0) for _ in range(K)]
            sw = sum(w)
            w = [x / sw for x in w]
            betas[i] = [sum(w[k] * verts[k][j] for k in range(K))
                        for j in range(2)]
        tildes = [(b[0] + rng.gauss(0, sd), b[1] + rng.gauss(0, sd))
                  for b in betas]
        q = {}
        for J in range(1, K_max + 1):
            cents, assign = _lloyd(tildes, J, rng, starts=3)
            q[J] = sum((tildes[i][0] - cents[assign[i]][0]) ** 2
                       + (tildes[i][1] - cents[assign[i]][1]) ** 2
                       for i in range(N)) / N
        for c in c_values:
            lam = c * q[K_max] / sqrt(T)
            khat = min(range(1, K_max + 1), key=lambda J: q[J] + 2 * J * lam)
            dist[c][khat] += 1
    return {"K": K, "N": N, "T": T, "alpha": alpha, "M": M, "reps": reps,
            "dist": {c: {J: cnt / reps for J, cnt in d.items() if cnt}
                     for c, d in dist.items()}}
