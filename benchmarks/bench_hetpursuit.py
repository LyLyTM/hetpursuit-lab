"""Benchmarks for hetpursuit-lab: 15 tables.

Exact tables use Fraction arithmetic (population K-means by partition
enumeration, hull projection by face enumeration, oracle moments by
noise enumeration).  Feasible-estimator tables enumerate every noise
draw (wa/wa1 exact per draw, wa2+ float continuation, float moment
accumulators).  MC tables use the Section 8 design analogue with a
fixed seed.  Run:
    python3 benchmarks/bench_hetpursuit.py
"""
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hetpursuit_lab import (
    vec, vsub, norm2, diag, population_kmeans_int, closest_baseline,
    project_hull, sparse_representations, affinely_independent,
    cancellation, axis_noise, oracle_moments, feasible_exact,
    ic_exact, fuzzy_weights, mc_paper_scale, cv_choice_mc, mc_ic,
)

V = [vec(2, 3), vec(0, -2), vec(3, 0)]
V4 = V + [vec(1, -3)]
CENT = vec(F(5, 3), F(1, 3))


def fmt_pt(pt):
    return "(" + ", ".join(f"{float(x):.3f}" for x in pt) + ")"


def main():
    t0 = time.time()

    print("== 1. Lemma 1 exact: one deviant, K=2, tie cases ==")
    mid = vec(1, F(1, 2))
    for n1, n2 in [(3, 3), (4, 2), (2, 4), (5, 5)]:
        betas = [V[0]] * n1 + [V[1]] * n2 + [mid]
        obj, sols = population_kmeans_int(betas, 2)
        print(f"  N1={n1} N2={n2} equidistant deviant: obj={obj} "
              f"({float(obj):.4f}) minima={len(sols)} "
              f"centroids={[fmt_pt(c) for c in sols[0][1]]}")
    betas = [V[0]] * 3 + [V[1]] * 3 + [vec(1, 1)]
    obj, sols = population_kmeans_int(betas, 2)
    print(f"  deviant (1,1) closer to theta1: obj={float(obj):.4f} "
          f"centroids={[fmt_pt(c) for c in sols[0][1]]} "
          f"(formula (3*theta1+beta)/4)")

    print("== 2. Population K-means: centroid deviants (Lemma 3) ==")
    for m in range(0, 5):
        betas = [V[0]] * 3 + [V[1]] * 3 + [V[2]] * 3 + [CENT] * m
        obj, sols = population_kmeans_int(betas, 3)
        assign, cents = sols[0]
        # centroid bias of the group absorbing deviants (closest V[2])
        g = assign[6]
        bias = norm2(vsub(cents[g], V[2]))
        print(f"  M={m} N={len(betas)} obj/N={float(obj)/len(betas):.4f} "
              f"minima={len(sols)} sizes={[assign.count(x) for x in range(3)]} "
              f"absorbing-centroid bias2={float(bias):.4f}")

    print("== 3. Capture: one far deviant steals a cluster ==")
    for d in [F(1, 2), F(1), F(3, 2), F(2), F(5, 2), F(3), F(4), F(5)]:
        dev = vec(3 + d, d)
        betas = [V[0]] * 3 + [V[1]] * 3 + [V[2]] * 3 + [dev]
        obj, sols = population_kmeans_int(betas, 3)
        assign, cents = sols[0]
        sizes = sorted(assign.count(x) for x in range(3))
        k_close, _ = closest_baseline(dev, V)
        print(f"  deviant (3+{float(d)},{float(d)}) closest=theta{k_close+1} "
              f"sizes={sizes} obj={float(obj):.3f} "
              f"{'CAPTURE' if sizes == [1, 3, 6] else ''}")

    print("== 4. Oracle projection moments by position (exact) ==")
    positions = [("vertex", V[0]), ("edge-mid", vec(F(5, 2), F(3, 2))),
                 ("centroid", CENT), ("near-vertex", vec(F(9, 5), F(13, 5)))]
    for name, beta in positions:
        cells = []
        for a in [F(1, 4), F(1, 2), F(1), F(2)]:
            m = oracle_moments(beta, V, axis_noise(a))
            ratio = float(m["proj"]["mse"] / m["ols"]["mse"])
            bias = float(norm2(m["proj"]["bias"])) ** 0.5
            cells.append(f"a={float(a)}: ratio={ratio:.3f} |bias|={bias:.3f}")
        print(f"  {name:<12s} " + "  ".join(cells))

    print("== 5. Outside hull: projection error delta vs noise ==")
    for d in [F(1, 4), F(1, 2), F(1), F(2)]:
        beta = vec(3 + d, d)
        delta2 = project_hull(beta, V)["obj"]
        cells = []
        for a in [F(1, 4), F(1, 2), F(1), F(2)]:
            m = oracle_moments(beta, V, axis_noise(a))
            cells.append(f"a={float(a)}: proj/ols="
                         f"{float(m['proj']['mse']/m['ols']['mse']):.2f}")
        print(f"  d={float(d)} delta2={float(delta2):.3f}  " + "  ".join(cells))

    print("== 6. Section 4.3 example + cancellation (20) ==")
    verts = [vec(-1, 0), vec(2, 0), vec(0, F(1, 2))]
    pr = project_hull(vec(0, 0), verts)
    k, ds = closest_baseline(vec(0, 0), verts)
    pos, neg = cancellation(vec(0, 0), pr["weights"][0], verts)
    print(f"  weights={[str(x) for x in pr['weights'][0]]} closest=theta{k+1} "
          f"(weight 0) dist2={[str(x) for x in ds]}")
    print(f"  coord1: positive part={pos[0]} negative part={neg[0]} net=0 "
          f"(cancellation, vs theta3 unit: both parts 0)")

    print("== 7. p<K-1: weight non-uniqueness, K=4 (Section 4.2) ==")
    print(f"  affinely independent: K=3 {affinely_independent(V)}, "
          f"K=4 {affinely_independent(V4)}")
    for pt in [vec(F(3, 2), F(-1, 2)), vec(1, 0), vec(F(3, 2), 0), vec(2, 0)]:
        reps = sparse_representations(pt, V4)
        pr = project_hull(pt, V4)
        wrange = []
        for k in range(4):
            lo = min(float(w[k]) for w in reps)
            hi = max(float(w[k]) for w in reps)
            wrange.append(f"w{k+1}:[{lo:.3f},{hi:.3f}]")
        print(f"  beta={fmt_pt(pt)} sparse reps={len(reps)} "
              f"optimal weights={len(pr['weights'])} proj={fmt_pt(pr['proj'])} "
              + " ".join(wrange))

    print("== 8. Feasible estimators, exact enumeration N=6, a sweep ==")
    betas = [V[0], V[0], V[1], V[1], V[2], CENT]
    tw = [vec(1, 0, 0), vec(1, 0, 0), vec(0, 1, 0), vec(0, 1, 0),
          vec(0, 0, 1), vec(F(1, 3), F(1, 3), F(1, 3))]
    for a in [F(1, 4), F(1, 2)]:
        r = feasible_exact(betas, V, 3, axis_noise(a), n_updates=5,
                           true_weights=tw)
        print(f"  a={float(a)} draws={r['n_draws']} vertex_err="
              f"{r['vertex_err']:.4f} assign_acc={r['assign_acc']:.4f} "
              f"weight_mse={r['weight_mse']:.4f}")
        print("    MSE  " + " ".join(f"{nm}={r['mse'][nm]:.4f}"
                                      for nm in r["names"]))
        print("    bias1 " + " ".join(f"{nm}={r['bias'][nm][0]:+.4f}"
                                       for nm in r["names"]))

    print("== 9. Feasible: exact groups vs outside deviant (a=1/2) ==")
    for name, betas in [("exact 2/2/2", [V[0], V[0], V[1], V[1], V[2], V[2]]),
                        ("outside (5,2)", [V[0], V[0], V[1], V[1], V[2],
                                           vec(5, 2)])]:
        r = feasible_exact(betas, V, 3, axis_noise(F(1, 2)), n_updates=5)
        print(f"  {name}: vertex_err={r['vertex_err']:.3f} "
              f"assign_acc={r['assign_acc']:.3f}")
        print("    MSE  " + " ".join(f"{nm}={r['mse'][nm]:.4f}"
                                      for nm in r["names"]))
        print("    bias1 " + " ".join(f"{nm}={r['bias'][nm][0]:+.4f}"
                                       for nm in r["names"]))

    print("== 10. Information criterion (49)-(51): exact N=6 ==")
    betas = [V[0], V[0], V[1], V[1], V[2], CENT]
    r = ic_exact(betas, 3, axis_noise(F(1, 2)),
                 c_values=(F(1, 2), F(2), F(5), F(10), F(20)),
                 T_values=(20,))
    print("  population Q_J: " + " ".join(
        f"Q{J}={float(q):.4f}" for J, q in sorted(r["pop_q"].items())))
    for (c, T), d in sorted(r["dist"].items(), key=lambda kv: float(kv[0][0])):
        print(f"  c={float(c):>5} T={T}: " + " ".join(
            f"P(Khat={J})={float(p):.3f}" for J, p in sorted(d.items()) if p))

    print("== 11. IC at Section 8 scale (MC, reps=100) ==")
    for alpha in (0.1, 0.5, 0.8):
        r = mc_ic(K=3, T=20, alpha=alpha, reps=100)
        line = "  ".join(
            f"c={c}: " + ",".join(f"{J}:{p:.2f}" for J, p in d.items())
            for c, d in r["dist"].items())
        print(f"  alpha={alpha} M={r['M']}  {line}")

    print("== 12. Fuzzy c-means vs WA weights (Remark 2) ==")
    for name, tilde in [("centroid", CENT), ("vertex", V[0]),
                        ("edge-mid", vec(F(5, 2), F(3, 2)))]:
        w_wa = project_hull(tilde, V)["weights"][0]
        cells = []
        for c0 in [F(0), F(1), F(5)]:
            w_fz = fuzzy_weights(tilde, V, c0)
            cells.append(f"c0={c0}:[" + ",".join(f"{float(x):.3f}"
                                                 for x in w_fz) + "]")
        print(f"  {name:<9s} WA=[" + ",".join(f"{float(x):.3f}" for x in w_wa)
              + "] fuzzy " + " ".join(cells))

    print("== 13. Metric heterogeneity: closest baseline flips ==")
    beta = vec(1, F(1, 2))
    for m in [F(1, 10), F(1, 4), F(1), F(4)]:
        k, ds = closest_baseline(beta, V, diag(1, m))
        print(f"  M=diag(1,{float(m)}) closest=theta{k+1} "
              f"dist2={[round(float(d), 3) for d in ds]}")
    pr_iso = project_hull(vec(5, 1), V)
    pr_aniso = project_hull(vec(5, 1), V, diag(1, 4))
    print(f"  projection of (5,1): iso={fmt_pt(pr_iso['proj'])} "
          f"M=diag(1,4)={fmt_pt(pr_aniso['proj'])}")

    print("== 14. MC Section 8 analogue: K=3, alpha sweep (reps=100) ==")
    for T in (20, 40):
        for alpha in (0.1, 0.3, 0.5, 0.7, 0.8):
            r = mc_paper_scale(K=3, T=T, alpha=alpha, reps=100)
            print(f"  T={T} alpha={alpha} M={r['M']:>2} "
                  f"bias1 wa={r['bias1']['wa']:+.3f} wa1={r['bias1']['wa1']:+.3f} "
                  f"RMSE ols={r['rmse']['ols']:.3f} km={r['rmse']['kmeans']:.3f} "
                  f"wa={r['rmse']['wa']:.3f} wa1={r['rmse']['wa1']:.3f}")

    print("== 15. MC K=4 + CV choice WA vs OLS (Algorithm 1 analogue) ==")
    for alpha in (0.1, 0.5, 0.8):
        r = mc_paper_scale(K=4, T=20, alpha=alpha, reps=100)
        print(f"  K=4 alpha={alpha} M={r['M']:>2} "
              f"bias1 wa={r['bias1']['wa']:+.3f} wa1={r['bias1']['wa1']:+.3f} "
              f"RMSE ols={r['rmse']['ols']:.3f} km={r['rmse']['kmeans']:.3f} "
              f"wa={r['rmse']['wa']:.3f} wa1={r['rmse']['wa1']:.3f}")
    for delta in (0.0, 0.5, 1.0, 2.0):
        cv = cv_choice_mc(delta_out=delta, reps=100)
        print(f"  CV delta_out={delta}: choose WA {cv['choose_wa_freq']:.2f} "
              f"RMSE wa={cv['rmse']['wa']:.3f} ols={cv['rmse']['ols']:.3f} "
              f"chosen={cv['rmse']['chosen']:.3f} "
              f"oracle-choice={cv['rmse']['oracle_choice']:.3f}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
