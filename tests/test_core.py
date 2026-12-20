"""Tests for hetpursuit-lab.  Exact identities are checked as Fractions;
float-accumulated enumeration moments with tight tolerances."""
import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hetpursuit_lab import (
    vec, vadd, vsub, norm2, quad, diag, partitions, stirling2,
    group_centroids, kmeans_objective, population_kmeans,
    population_kmeans_int, closest_baseline, project_hull,
    sparse_representations, affinely_independent, cancellation,
    axis_noise, grid_noise, oracle_moments, update_vertices,
    feasible_exact, ic_exact, fuzzy_weights,
    mc_paper_scale, cv_choice_mc, mc_ic,
)

V = [vec(2, 3), vec(0, -2), vec(3, 0)]          # paper Section 8, K=3
V4 = V + [vec(1, -3)]                            # paper Section 8, K=4
CENT = vec(F(5, 3), F(1, 3))


class TestPartitions(unittest.TestCase):
    def test_counts_are_stirling(self):
        for n, k in [(5, 2), (6, 3), (7, 3), (8, 4), (6, 1), (6, 6)]:
            self.assertEqual(len(list(partitions(n, k))), stirling2(n, k))

    def test_canonical(self):
        for assign in partitions(7, 3):
            seen = []
            for g in assign:
                if g not in seen:
                    seen.append(g)
            self.assertEqual(seen, [0, 1, 2])


class TestPopulationKmeans(unittest.TestCase):
    def test_exact_groups_recovered(self):
        betas = [V[0]] * 3 + [V[1]] * 2 + [V[2]] * 4
        obj, sols = population_kmeans_int(betas, 3)
        self.assertEqual(obj, F(0))
        self.assertEqual(len(sols), 1)
        self.assertEqual(sorted(sols[0][1]), sorted(V))

    def test_lemma1_centroid_formula(self):
        # one deviant, K=2: centroid of its group is the weighted average
        th1, th2, dev = V[0], V[1], vec(1, 1)
        betas = [th1] * 3 + [th2] * 3 + [dev]
        obj, sols = population_kmeans_int(betas, 2)
        self.assertEqual(len(sols), 1)
        assign, cents = sols[0]
        # deviant closer to th1 (dist2 5 vs 10): joins group of th1
        self.assertEqual(assign[-1], assign[0])
        expect = vec((3 * th1[0] + dev[0]) / 4, (3 * th1[1] + dev[1]) / 4)
        self.assertIn(expect, cents)
        self.assertIn(th2, cents)

    def test_lemma1_tie_two_minima(self):
        # deviant equidistant, N1 = N2: exactly two global minima
        mid = vec(1, F(1, 2))
        betas = [V[0]] * 3 + [V[1]] * 3 + [mid]
        obj, sols = population_kmeans_int(betas, 2)
        self.assertEqual(len(sols), 2)
        self.assertEqual(obj, F(87, 16))

    def test_lemma1_tie_unequal_unique(self):
        mid = vec(1, F(1, 2))
        betas = [V[0]] * 4 + [V[1]] * 2 + [mid]
        obj, sols = population_kmeans_int(betas, 2)
        self.assertEqual(len(sols), 1)
        # deviant joins the SMALLER group (centroid moves more, lower obj)
        assign, cents = sols[0]
        self.assertEqual(assign[-1], assign[4])

    def test_closest_baseline_partition_centroid_deviants(self):
        # Lemma 3 characterization: centroid deviants join closest baseline
        for m in (1, 2, 3):
            betas = [V[0]] * 3 + [V[1]] * 3 + [V[2]] * 3 + [CENT] * m
            obj, sols = population_kmeans_int(betas, 3)
            assign, cents = sols[0]
            self.assertEqual(assign[-1], assign[6])  # closest is V[2]
            self.assertEqual(len(set(assign[:9])), 3)

    def test_far_deviant_captures_cluster(self):
        betas = [V[0]] * 3 + [V[1]] * 3 + [V[2]] * 3 + [vec(8, 8)]
        obj, sols = population_kmeans_int(betas, 3)
        assign, cents = sols[0]
        sizes = sorted(assign.count(g) for g in range(3))
        self.assertEqual(sizes, [1, 3, 6])  # deviant alone, two baselines merge

    def test_int_matches_fraction_enumeration(self):
        betas = [V[0], V[0], V[1], V[2], CENT, vec(1, 1)]
        o1, s1 = population_kmeans(betas, 3)
        o2, s2 = population_kmeans_int(betas, 3)
        self.assertEqual(o1, o2)
        self.assertEqual(len(s1), len(s2))

    def test_weighted_centroid_11(self):
        pts = [vec(0, 0), vec(2, 0)]
        cents = group_centroids(pts, (0, 0), 1, [diag(9, 1), diag(1, 1)])
        self.assertEqual(cents[0], vec(F(1, 5), 0))
        cents = group_centroids(pts, (0, 0), 1)
        self.assertEqual(cents[0], vec(1, 0))

    def test_metric_flips_closest_baseline(self):
        beta = vec(1, F(1, 2))
        k_iso, _ = closest_baseline(beta, V)
        k_aniso, ds = closest_baseline(beta, V, diag(1, F(1, 10)))
        self.assertEqual(k_iso, 2)
        self.assertIn(k_aniso, (0, 1))
        self.assertEqual(ds[0], ds[1])  # tie under anisotropic metric


class TestProjection(unittest.TestCase):
    def test_inside_hull_identity(self):
        pr = project_hull(CENT, V)
        self.assertEqual(pr["proj"], CENT)
        self.assertEqual(pr["obj"], F(0))
        self.assertEqual(pr["weights"], [(F(1, 3),) * 3])

    def test_section43_example(self):
        # paper Section 4.3: closest type has zero weight; cancellation
        verts = [vec(-1, 0), vec(2, 0), vec(0, F(1, 2))]
        beta = vec(0, 0)
        pr = project_hull(beta, verts)
        self.assertEqual(pr["weights"], [(F(2, 3), F(1, 3), F(0))])
        k, ds = closest_baseline(beta, verts)
        self.assertEqual(k, 2)
        self.assertEqual(ds, [F(1), F(4), F(1, 4)])
        pos, neg = cancellation(beta, pr["weights"][0], verts)
        self.assertEqual(pos[0], F(2, 3))
        self.assertEqual(neg[0], F(2, 3))

    def test_projection_kkt_and_nonexpansive(self):
        # for beta in hull: ||proj(beta+e)-beta|| <= ||e|| every draw
        for beta in [V[0], CENT, vec(F(5, 2), F(3, 2))]:
            for e, _ in grid_noise(F(1, 2)):
                pr = project_hull(vadd(beta, e), V)
                self.assertLessEqual(norm2(vsub(pr["proj"], beta)), norm2(e))
                w = pr["weights"][0]
                self.assertEqual(sum(w), F(1))
                self.assertTrue(all(x >= 0 for x in w))

    def test_outside_hull_delta(self):
        pr = project_hull(vec(5, 2), V)
        self.assertGreater(pr["obj"], 0)
        # projection lies on hull: reprojecting is identity
        pr2 = project_hull(pr["proj"], V)
        self.assertEqual(pr2["obj"], F(0))
        self.assertEqual(pr2["proj"], pr["proj"])

    def test_affine_independence(self):
        self.assertTrue(affinely_independent(V))
        self.assertFalse(affinely_independent(V4))

    def test_sparse_representations_k4(self):
        c4 = vec(F(3, 2), F(-1, 2))
        reps = sparse_representations(c4, V4)
        self.assertEqual(len(reps), 2)
        for w in reps:
            recon = vec(sum(w[k] * V4[k][0] for k in range(4)),
                        sum(w[k] * V4[k][1] for k in range(4)))
            self.assertEqual(recon, c4)
            self.assertTrue(any(x == 0 for x in w))
        # projected slope unique although weights are not
        pr = project_hull(c4, V4)
        self.assertEqual(pr["proj"], c4)
        self.assertEqual(len(pr["weights"]), 2)

    def test_metric_projection(self):
        pr = project_hull(vec(5, 1), V, diag(1, 4))
        pr_iso = project_hull(vec(5, 1), V)
        self.assertNotEqual(pr["proj"], pr_iso["proj"])


class TestOracleMoments(unittest.TestCase):
    def test_ols_unbiased_mse(self):
        m = oracle_moments(CENT, V, axis_noise(F(1, 2)))
        self.assertEqual(m["ols"]["bias"], (F(0), F(0)))
        self.assertEqual(m["ols"]["mse"], F(1, 4))

    def test_interior_projection_is_identity_small_noise(self):
        m = oracle_moments(CENT, V, axis_noise(F(1, 4)))
        self.assertEqual(m["proj"]["mse"], m["ols"]["mse"])
        self.assertEqual(m["proj"]["bias"], (F(0), F(0)))

    def test_vertex_projection_wins_with_bias(self):
        m = oracle_moments(V[0], V, axis_noise(F(1, 2)))
        self.assertLess(m["proj"]["mse"], m["ols"]["mse"] / 3)
        self.assertGreater(norm2(m["proj"]["bias"]), 0)

    def test_outside_projection_loses(self):
        m = oracle_moments(vec(5, 2), V, axis_noise(F(1, 2)))
        self.assertGreater(m["proj"]["mse"], 4 * m["ols"]["mse"])


class TestFeasible(unittest.TestCase):
    NOISE2 = [(vec(F(1, 2), 0), F(1, 2)), (vec(F(-1, 2), 0), F(1, 2))]

    def test_bias_identity_kmeans_equals_ols(self):
        # mean of assigned centroids = mean of individual estimates,
        # so average bias of K-means estimator equals OLS bias exactly
        betas = [V[0], V[0], V[1], V[1], V[2], CENT]
        r = feasible_exact(betas, V, 3, self.NOISE2, n_updates=1)
        for j in range(2):
            self.assertAlmostEqual(r["bias"]["kmeans"][j],
                                   r["bias"]["ols"][j], places=12)
            self.assertAlmostEqual(r["bias"]["ols"][j], 0.0, places=12)

    def test_update_reduces_objective(self):
        # one alternating step cannot increase sum_i ||tilde_i - Theta w_i||^2
        tildes = [vec(2, 3), vec(0, -2), vec(3, 0), vec(F(5, 3), F(1, 3))]
        weights = [project_hull(t, V)["weights"][0] for t in tildes]
        theta1, deficient = update_vertices(tildes, weights, 3)
        self.assertFalse(deficient)

        def obj(theta, ws):
            return sum(norm2(vsub(tildes[i],
                                  vec(sum(ws[i][k] * theta[k][0]
                                          for k in range(3)),
                                      sum(ws[i][k] * theta[k][1]
                                          for k in range(3)))))
                       for i in range(len(tildes)))
        self.assertLessEqual(obj(theta1, weights), obj(V, weights))
        w1 = [project_hull(t, theta1)["weights"][0] for t in tildes]
        self.assertLessEqual(obj(theta1, w1), obj(theta1, weights))

    def test_exact_groups_kmeans_beats_wa(self):
        betas = [V[0], V[0], V[1], V[1], V[2], V[2]]
        r = feasible_exact(betas, V, 3, self.NOISE2, n_updates=1)
        self.assertLess(r["mse"]["kmeans"], r["mse"]["wa"])
        self.assertLess(r["mse"]["wa"], r["mse"]["ols"])


class TestICAndFuzzy(unittest.TestCase):
    def test_population_q_monotone_and_zero_at_k(self):
        betas = [V[0], V[0], V[1], V[1], V[2], V[2]]
        r = ic_exact(betas, 3, [(vec(F(1, 2), 0), F(1, 2)),
                                (vec(F(-1, 2), 0), F(1, 2))],
                     c_values=(F(1),), T_values=(20,))
        q = r["pop_q"]
        self.assertGreater(q[1], q[2])
        self.assertGreater(q[2], q[3])
        self.assertEqual(q[3], F(0))
        self.assertEqual(q[4], F(0))
        total = sum(r["dist"][(F(1), 20)].values())
        self.assertEqual(total, F(1))

    def test_fuzzy_differs_from_wa(self):
        w_wa = project_hull(CENT, V)["weights"][0]
        w_fz = fuzzy_weights(CENT, V, F(1))
        self.assertEqual(w_wa, (F(1, 3),) * 3)
        self.assertNotEqual(w_fz, w_wa)
        self.assertEqual(sum(w_fz), F(1))
        # at a vertex WA is exact, fuzzy still spreads weight
        self.assertEqual(project_hull(V[0], V)["weights"][0],
                         (F(1), F(0), F(0)))
        self.assertLess(fuzzy_weights(V[0], V, F(1))[0], 1)
        # c0=0 limit at a vertex is the unit weight
        self.assertEqual(fuzzy_weights(V[0], V, F(0)), (F(1), F(0), F(0)))


class TestMC(unittest.TestCase):
    def test_mc_qualitative_pattern(self):
        small = mc_paper_scale(K=3, T=20, alpha=0.1, reps=40)
        large = mc_paper_scale(K=3, T=20, alpha=0.8, reps=40)
        # K-means best near exact groups, collapses with many deviants
        self.assertLess(small["rmse"]["kmeans"], small["rmse"]["ols"])
        self.assertGreater(large["rmse"]["kmeans"], large["rmse"]["ols"])
        # updated WA smallest RMSE at large alpha, bias cut vs WA
        self.assertLess(large["rmse"]["wa1"], large["rmse"]["ols"])
        self.assertLess(abs(large["bias1"]["wa1"]), abs(large["bias1"]["wa"]))

    def test_cv_and_ic_shapes(self):
        cv = cv_choice_mc(delta_out=0.0, reps=20)
        self.assertGreaterEqual(cv["choose_wa_freq"], 0.9)
        ic = mc_ic(alpha=0.1, reps=20)
        for c, d in ic["dist"].items():
            self.assertAlmostEqual(sum(d.values()), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
