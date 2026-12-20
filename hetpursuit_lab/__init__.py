"""hetpursuit-lab: exact post-clustering heterogeneity pursuit."""
from .core import (  # noqa: F401
    vec, vadd, vsub, vscale, dot, norm2, matvec, quad, eye, diag,
    solve, solve_lstsq, partitions, stirling2,
    group_centroids, kmeans_objective, population_kmeans,
    population_kmeans_int, closest_baseline, project_hull,
    sparse_representations, affinely_independent, cancellation,
    axis_noise, grid_noise, oracle_moments, update_vertices,
    feasible_exact, ic_exact, fuzzy_weights,
    mc_paper_scale, cv_choice_mc, mc_ic,
)

__version__ = "0.1.0"
