"""
robust_covariance.py — robust covariance estimators for (possibly corrupted) feature vectors.

  sample_covariance(X)                      nonrobust baseline
  gmom_covariance(X, epsilon, rng)          geometric median-of-means of block covariances (Minsker 2015)
  filter_covariance(X, epsilon, rng, ...)   filter for relative-error covariance estimation, following the outer
                                            loop of Cheng, Diakonikolas, Ge, Woodruff, "Faster algorithms for
                                            high-dimensional robust covariance estimation", COLT 2019

The filter targets the relative error ||Sigma^{-1/2} Sigma_hat Sigma^{-1/2} - I||. Its guarantee assumes Gaussian
inliers and about D^2 / epsilon^2 samples; below that, and for non-Gaussian data, it is a heuristic.

Implementation notes (filter_covariance)
  * Mean removal: pairwise differences (x_i - x_j) / sqrt(2) of a random pairing are zero-mean with covariance Sigma.
    This halves the sample and turns an epsilon fraction of outliers into at most a 2 epsilon fraction of bad pairs.
  * Outer loop (CDGW): whiten with the current estimate, y = Sigma_hat^{-1/2} z, estimate E[y y^T] robustly with
    the inner filter, map back, repeat. Each round improves the relative accuracy of the whitening.
  * Inner filter: robust mean of vec(y y^T) in D^2 dimensions. For Gaussian y with second moment M,
    Cov(vec(y y^T)) acts on symmetric V as 2 M V M. The filter finds the top eigenpair (lam, V) of
    A[V] = sum_i w_i (y_i^T V y_i - <M, V>) (y_i y_i^T - M) - 2 M V M
    by Lanczos (scipy eigsh) on the implicit D^2 x D^2 operator: one matvec costs O(N D^2), the matrix is never
    formed. If lam is above a threshold, points are scored by s_i = (y_i^T V y_i - <M, V>)^2 and the weights in the top
    tail are reduced multiplicatively (w_i <- w_i (1 - s_i / s_max)), as in the 1-D filter step of Dong, Hopkins, Li 2019.
  * The quantum-entropy (MMW) scores of the fast CDGW algorithm would need exponentials of D^2 x D^2 matrices; this
    implementation uses the top eigenvector only (a spectral filter), which is slower in theory but feasible here.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


# ── helpers ─────────────────────────────────────────────────────────────────

def sample_covariance(X):
    """Sample covariance (1/N normalization)."""
    Xc = X - X.mean(0)
    return Xc.T @ Xc / len(X)


def sym_power(S, p, rel_floor=1e-12):
    """S^p for symmetric PSD S; eigenvalues are floored at rel_floor * max eigenvalue."""
    ev, V = np.linalg.eigh((S + S.T) / 2)
    ev = np.maximum(ev, rel_floor * ev.max())
    return (V * ev**p) @ V.T


def relative_error(Sigma_hat, Sigma, ord=2):
    """||Sigma^{-1/2} Sigma_hat Sigma^{-1/2} - I|| (spectral norm by default, ord='fro' for Frobenius)."""
    R = sym_power(Sigma, -0.5)
    return float(np.linalg.norm(R @ Sigma_hat @ R - np.eye(len(Sigma)), ord))


def pair_differences(X, rng):
    """(x_i - x_j) / sqrt(2) over a random pairing: zero mean, covariance Sigma, N // 2 rows."""
    perm = rng.permutation(len(X))
    m = len(X) // 2
    return (X[perm[:m]] - X[perm[m:2 * m]]) / np.sqrt(2)


# ── geometric median-of-means ───────────────────────────────────────────────

def _geometric_median_gram(H, max_iter=500, tol=1e-10):
    # Weiszfeld iteration for the geometric median of points P_1..P_k given their Gram matrix; returns the weights.
    lam = np.full(len(H), 1.0 / len(H))
    for _ in range(max_iter):
        H_lam = H @ lam
        dist = np.sqrt(np.maximum(np.diag(H) - 2 * H_lam + lam @ H_lam, 0))
        w = 1.0 / np.maximum(dist, 1e-12)
        lam_new = w / w.sum()
        step = lam_new - lam
        lam = lam_new
        if np.sqrt(max(step @ H @ step, 0)) <= tol * max(1.0, np.sqrt(max(lam @ H @ lam, 0))):
            break
    return lam


def gmom_covariance(X, epsilon, rng):
    """Geometric median (Frobenius) of k = 2 floor(eps N) + 1 block covariances; same estimator as robust_rff_itgd."""
    n = len(X)
    n_bad = int(np.floor(epsilon * n))
    k = int(min(2 * n_bad + 1, n // 2)) if n_bad > 0 else 1
    if k == 1:
        return sample_covariance(X)
    blocks = np.array_split(rng.permutation(n), k)
    P = np.zeros((k, n))
    for b, B in enumerate(blocks):
        P[b, B] = 1.0 / len(B)
    G = X @ X.T
    cross = P @ (G @ P.T) ** 2
    H = P @ G**2 @ P.T - cross - cross.T + (P @ G @ P.T) ** 2
    lam_b = _geometric_median_gram(H)
    means = P @ X
    Sigma = (X * (lam_b @ P)[:, None]).T @ X - (means * lam_b[:, None]).T @ means
    ev, V = np.linalg.eigh((Sigma + Sigma.T) / 2)
    return (V * np.maximum(ev, 0)) @ V.T


# ── filter (CDGW-style outer loop, spectral inner filter) ───────────────────

def _top_fourth_moment_direction(Y, W, M, rng, tol=1e-3):
    """Top eigenpair of A[V] = sum_i W_i (y_i^T V y_i - <M,V>) y_i y_i^T - 2 M V M on symmetric D x D matrices."""
    N, D = Y.shape

    def matvec(v):
        V = v.reshape(D, D)
        V = (V + V.T) / 2
        c = np.einsum("ij,ij->i", Y @ V, Y) - np.sum(M * V)
        out = (Y * (W * c)[:, None]).T @ Y - 2 * M @ V @ M
        return ((out + out.T) / 2).ravel()

    op = LinearOperator((D * D, D * D), matvec=matvec, dtype=float)
    v0 = rng.normal(size=(D, D)); v0 = ((v0 + v0.T) / 2).ravel()
    lam, vec = eigsh(op, k=1, which="LA", tol=tol, v0=v0, maxiter=500)
    V = vec[:, 0].reshape(D, D)
    return float(lam[0]), (V + V.T) / 2


def _inner_filter(Y, w, eps_p, tau, max_rounds, max_removed, rng, info):
    """Downweight points until the top deviation of the weighted fourth moment from its Gaussian value is <= tau."""
    for _ in range(max_rounds):
        W = w / w.sum()
        M = (Y * W[:, None]).T @ Y
        lam, V = _top_fourth_moment_direction(Y, W, M, rng)
        scale = 2 * np.linalg.norm(M, 2) ** 2          # ||2 M (x) M||, the Gaussian reference in this geometry
        info["lam"].append(lam / scale)
        if lam <= tau * scale:
            info["stop"] = "threshold"
            break
        if 1 - w.mean() >= max_removed:
            info["stop"] = "removal cap"
            break
        s = (np.einsum("ij,ij->i", Y @ V, Y) - np.sum(M * V)) ** 2
        # tail of the score distribution holding 2 eps_p of the remaining weight
        order = np.argsort(-s)
        tail = order[: np.searchsorted(np.cumsum(W[order]), min(2 * eps_p, 0.5), side="right") + 1]
        w[tail] *= 1 - s[tail] / s[tail].max()
        info["rounds"] += 1
    else:
        info["stop"] = "max rounds"
    return w


_CLEAN_LAMBDA = {}


def clean_reference_lambda(D, N, reps=2, seed=12345):
    """
    Top eigenvalue of the fourth-moment deviation (relative to ||2 M (x) M||) for N clean N(0, I_D) samples:
    the level the filter statistic reaches from sampling noise alone. Simulated once per (D, N) and cached.
    """
    key = (D, N)
    if key not in _CLEAN_LAMBDA:
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(reps):
            Y = rng.normal(size=(N, D))
            Y = Y @ sym_power(Y.T @ Y / N, -0.5)   # whitened by its own second moment, as the filter's data is
            W = np.full(N, 1.0 / N)
            M = (Y * W[:, None]).T @ Y
            lam, _ = _top_fourth_moment_direction(Y, W, M, rng)
            vals.append(lam / (2 * np.linalg.norm(M, 2) ** 2))
        _CLEAN_LAMBDA[key] = float(np.mean(vals))
    return _CLEAN_LAMBDA[key]


def filter_covariance(X, epsilon, rng, n_outer=10, c_eps=1.0, max_rounds=60, return_info=False):
    """
    Robust covariance with relative-error target (CDGW-style outer loop, spectral filter inside).

    Parameters
    ----------
    X        : (N, D) samples, an epsilon fraction possibly corrupted
    epsilon  : corruption fraction of X
    rng      : numpy Generator (pairing, Lanczos start vectors)
    n_outer  : maximum number of whiten-and-refilter rounds; stops early once a round removes nothing
    c_eps    : threshold constant. The inner filter stops once the top eigenvalue of the fourth-moment deviation,
               relative to ||2 M (x) M||, is below tau = 1.05 lam_clean(D, N_pairs) + c_eps * eps_p log(1/eps_p), where
               lam_clean is the value that clean Gaussian samples of the same size reach from sampling noise alone
               (simulated, see clean_reference_lambda).
    max_rounds : filter rounds per outer iteration

    Returns
    -------
    Sigma_hat (D, D), and with return_info=True a dict with per-round eigenvalues, rounds, stop reasons and
    the weight removed.
    """
    Z = pair_differences(X, rng)
    N, D = Z.shape
    eps_p = min(2 * epsilon, 0.45)                    # outlier fraction among the pairs
    tau = 1.05 * clean_reference_lambda(D, N) + c_eps * (eps_p * np.log(1 / eps_p) if eps_p > 0 else 0.0)
    max_removed = min(3 * eps_p, 0.5) if eps_p > 0 else 0.05
    Sigma = Z.T @ Z / N                               # start: sample covariance of the differences
    w = np.ones(N)
    info = {"lam": [], "rounds": 0, "stops": [], "tau": tau}
    for _ in range(n_outer):
        R, S_half = sym_power(Sigma, -0.5), sym_power(Sigma, 0.5)
        Y = Z @ R
        round_info = {"lam": info["lam"], "rounds": 0}
        w = _inner_filter(Y, w, eps_p, tau, max_rounds, max_removed, rng, round_info)
        info["rounds"] += round_info["rounds"]
        info["stops"].append(round_info["stop"])
        W = w / w.sum()
        Sigma = S_half @ ((Y * W[:, None]).T @ Y) @ S_half
        Sigma = (Sigma + Sigma.T) / 2
        if round_info["rounds"] == 0:                # nothing filtered under the current whitening: converged
            break
    info["removed"] = float(1 - w.mean())
    return (Sigma, info) if return_info else Sigma
