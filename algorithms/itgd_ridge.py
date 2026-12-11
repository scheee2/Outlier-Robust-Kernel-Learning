"""
itgd_ridge.py — ITGD with covariate filtering for linear and ridge regression.

One function covers three cases:

  itgd_ridge(X, y, Sigma, eps)                         linear regression: whiten with Sigma^{-1/2}
                                                      (same algorithm as itgd_scaled.itgd_linear)
  itgd_ridge(X, y, Sigma, eps, lam=lam)               explicit ridge: minimize the trimmed, filter-weighted
                                                      squared loss + (lam/2) ||beta||^2, whitening with
                                                      S = Sigma + lam I
  itgd_ridge(X, y, Sigma, eps, lam_w=lam * eta * T)   implicit ridge (the robust_rff_itgd pipeline): no penalty,
                                                      whiten with Sigma + lam_w I and stop after T steps

Why S = Sigma + lam I for explicit ridge: with beta = S^{-1/2} w the population objective
(1/2) E(x^T beta - y)^2 + (lam/2) ||beta||^2 has Hessian S^{-1/2} (Sigma + lam I) S^{-1/2} = I in w, so gradient
descent with eta = 1 is perfectly conditioned however ill-conditioned Sigma is. The penalty gradient in w is
lam * S^{-1} w.

Covariate filtering (Dong, Hopkins, Li 2019) assumes the whitened clean covariance is I. With S = Sigma + lam I the
whitened clean covariance is S^{-1/2} Sigma S^{-1/2}, with eigenvalues mu_j / (mu_j + lam) <= 1, so the filter's
reference is off by up to 1 in the small directions. Its stopping rule ||Cov - I|| < C eps then needs C eps > 1, or the filter runs all its epochs.
"""

import numpy as np
from algorithms.covariate_filtering import covariate_filtering


def _sym_power(S, p):
    ev, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.maximum(ev, 1e-300) ** p) @ V.T


def itgd_ridge(X, y, Sigma, epsilon, lam=0.0, lam_w=None, eta=1.0, T=100, use_filter=True, C=20,
               eps_floor=0.005, track=None, filter_ref=False, filter_tol=0.0, filter_approx=None, rng=None, trim_eps=None):
    """
    Parameters
    ----------
    X, y     : (n, d), (n,)  training data, an epsilon fraction possibly corrupted
    Sigma    : (d, d)        covariance (second moment) of the clean covariates, assumed known
    epsilon  : float         corruption fraction (floored at eps_floor; covariate filtering fails at eps = 0)
    lam      : float         explicit ridge penalty (lam/2) ||beta||^2 (0 = none)
    lam_w    : float or None whitening floor; S = Sigma + lam_w I. Default lam_w = lam.
    eta, T   : step size and number of iterations
    use_filter : run covariate filtering on the whitened data (False: all weights 1, trimming only)
    C        : covariate filtering constant
    track    : optional function beta -> float, evaluated after every iteration
    filter_ref : if True, covariate filtering compares the whitened covariance with S^{-1/2} Sigma S^{-1/2}
                 (the clean whitened covariance under ridge whitening) instead of I; if a (d, d) array Sigma_ref,
                 it compares with S^{-1/2} Sigma_ref S^{-1/2} (a reference covariance different from the whitening one)
    filter_tol : extra stopping tolerance for covariate filtering (see covariate_filtering's `tol`)
    filter_approx : approximate MMW scores in covariate filtering (None = covariate_filtering.APPROX_DEFAULT)
    rng      : random generator for the approximate scores' sketch
    trim_eps : fraction trimmed in each GD step (default: the floored epsilon used by the filter)

    Returns
    -------
    beta  : (d,)  coefficients in original coordinates
    info  : dict  'omega' (filter weights, mean 1), 'trace' (track values), 'kept' (final trimmed index set)
    """
    n, d = X.shape
    eps = max(epsilon, eps_floor)
    lam_w = lam if lam_w is None else lam_w
    S = Sigma + lam_w * np.eye(d)
    R = _sym_power(S, -0.5)                  # S^{-1/2}
    S_inv = R @ R
    Xw = X @ R
    if isinstance(filter_ref, np.ndarray):
        ref = R @ filter_ref @ R
    else:
        ref = R @ Sigma @ R if filter_ref else None
    omega = (np.asarray(covariate_filtering(Xw, eps, C=C, ref=ref, tol=filter_tol,
                                                     approx=filter_approx, rng=rng)).ravel() * n
             if use_filter else np.ones(n))

    w = np.zeros(d)
    k = int(np.ceil(n * (1 - (eps if trim_eps is None else trim_eps))))
    trace = []
    for _ in range(T):
        resid = Xw @ w - y
        S_idx = np.argsort(resid**2)[:k]
        grad = Xw[S_idx].T @ (omega[S_idx] * resid[S_idx]) / k + lam * (S_inv @ w)
        w -= eta * grad
        if track is not None:
            trace.append(track(R @ w))
    return R @ w, {"omega": omega, "trace": trace, "kept": S_idx}
