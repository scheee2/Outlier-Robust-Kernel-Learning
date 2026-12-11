"""
covariate_filtering.py

Implements the Covariate Filtering Algorithm described in https://arxiv.org/pdf/1906.11366

Author: Eric Scheer
"""

import numpy as np
import scipy.linalg
from matplotlib import pyplot as plt

def weighted_mean(X, w):
    """
    Calculates a weighted mean of the data in X
    
    Parameters
    ----------
    X : n x d ndarray
        data matrix in row form
    w : n ndarray
        weight vector of length n where 0 <= w_i <= 1 for each weight

    Returns
    -------
    weighted_mean: n ndarray
        weighted mean of the rows of X
    """

    return (X.T @ w) / np.sum(w)

def weighted_covariance(X, w):
    """
    Calculates a weighted covariance matrix for the data in X
    
    Parameters
    ----------
    X : n x d ndarray
        data matrix in row form
    w : n ndarray
        weight vector of length n where 0 <= w_i <= 1 for each weight
    
    Returns
    -------
    weighted_cov: d x d ndarray
        weighted covariance matrix 
    """

    mu = weighted_mean(X, w)
    X_centered = X - mu

    return ((X_centered.T * w) @ X_centered) / np.sum(w)

def mmw_update(d, feedback, alpha):
    """
    Applys the MMW update rule described in https://arxiv.org/pdf/1906.11366
    
    Parameters
    ----------
    d : int
        number of data features
    feedback : list[d x d ndarray]
        List of d x d feedback matrices
    alpha : float
        mmw parameter
    """

    # Scaled sum of feedback matrices
    F_sum = alpha * np.sum(feedback, axis=0)
    if len(feedback) == 0:
        return np.eye(d) / d

    U = scipy.linalg.expm(F_sum)
    return U / np.linalg.trace(U)

def filter_1d(w, tau, b):
    """
    Implementation of algorithm 8 (1DFilter) described in https://arxiv.org/pdf/1906.11366

    Parameters
    ----------
    w : m ndarray
        Weight vector of length m
    tau : m ndarray
        Nonnegative vector QUE scores tau_1... tau_m
    b : float
        Multiplicative threshold parameter.
    """
    
    if w.size == 0:
        return w
    tau_max = np.max(tau)
    sigma = np.sum(w * tau)
    if tau_max <= 0 or sigma <= 0:
        # every selected point already has weight 0 (or score 0): nothing to downweight
        return w
    with np.errstate(over='ignore', divide='ignore'):
        ratio = tau_max / (np.e * b * sigma)
    if not np.isfinite(ratio):
        # remaining weights have underflowed to ~0: nothing left to downweight
        return w
    t_max = max(int(min(ratio, 1e4)), 1)

    # Create vector of F_t values
    geometric_scalars = (1 - (tau / tau_max))

    # TODO: Change to binary search
    F_t = 0
    w_t = w.copy()
    for t in range(t_max):
        F_t = np.sum(w_t * tau)

        if F_t <= b * sigma:
            break

        w_t *= geometric_scalars

    return w_t

# Module-level default for `approx` in covariate_filtering. Notebooks can flip it once
# (covariate_filtering.APPROX_DEFAULT = True) to switch every caller, including itgd_scaled.itgd_linear,
# to the approximate scores without changing their call sites.
APPROX_DEFAULT = False


def _op_norm_sym(M, approx=False, rng=None, k=8, iters=60, rtol=1e-4):
    """
    Spectral norm of a symmetric matrix (largest |eigenvalue|).
    approx=False: exact, from eigvalsh (O(d^3), about 3x cheaper than the SVD behind np.linalg.norm(ord=2)).
    approx=True : block power (subspace) iteration with k vectors, O(iters k d^2); stops once the estimate
                  changes by less than rtol. Lanczos (eigsh) was tried first but converges slowly here because
                  the top eigenvalues of Cov - ref are clustered.
    """
    d = M.shape[0]
    if not approx or d <= 4 * k:
        ev = np.linalg.eigvalsh(M)
        return float(max(abs(ev[0]), abs(ev[-1])))
    rng = np.random.default_rng(0) if rng is None else rng
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    est = 0.0
    for _ in range(iters):
        Q, _ = np.linalg.qr(M @ Q)
        ev = np.linalg.eigvalsh(Q.T @ M @ Q)              # Rayleigh-Ritz on the current subspace
        new_est = float(max(abs(ev[0]), abs(ev[-1])))
        if abs(new_est - est) <= rtol * max(new_est, 1e-300):
            return new_est
        est = new_est
    return est


def approx_mmw_scores(Xc, A, ref, r, rng, radius, tol=1e-10, max_terms=500):
    """
    Approximate quantum-entropy (MMW) scores, in the spirit of Algorithm 5 of https://arxiv.org/pdf/1906.11366.

    With U = exp(A) / tr exp(A) (A symmetric), returns
        tau_i ~= x_i^T U x_i  for the rows x_i of Xc,   and   tr(ref U),
    without forming exp(A):
      * exp(A) = exp(A/2)^T exp(A/2), so x^T exp(A) x = ||exp(A/2) x||^2;
      * Johnson-Lindenstrauss: ||exp(A/2) x||^2 ~= ||G exp(A/2) x||^2 / r for a Gaussian G (r x d);
      * G exp(A/2) is computed by a truncated Taylor series, one (r x d)(d x d) product per term;
      * tr exp(A) ~= ||G exp(A/2)||_F^2 / r with the same sketch.
    `radius` is an upper bound on ||A||_op; it only sets how many Taylor terms are needed.

    Cost: O(K r d^2 + n r d) for K Taylor terms (K ~ e * radius / 2), versus O(d^3) for expm plus O(n d^2) for exact
    scores. JL relative error is ~ sqrt(8 / r) per score.
    """
    d = A.shape[0]
    G = rng.standard_normal((r, d))
    B = 0.5 * A
    term = G.copy()
    Y = G.copy()
    for k in range(1, max_terms + 1):
        term = (term @ B) / k
        Y += term
        if k > radius and np.linalg.norm(term) <= tol * np.linalg.norm(Y):
            break
    tr_exp = np.sum(Y * Y) / r                        # ~ tr exp(A)
    tau = np.sum((Xc @ Y.T) ** 2, axis=1) / r / tr_exp
    tr_refU = (np.sum(Y * Y) if ref is None else np.sum((Y @ ref) * Y)) / r / tr_exp
    return tau, tr_refU


def covariate_filtering(X, epsilon, C=20, max_epochs=100, ref=None, tol=0.0, approx=None, jl_dim=None, rng=None):
    """
    Implementation of algorithm 4 described in https://arxiv.org/pdf/1906.11366
    
    Parameters
    ----------
    X : n x d ndarray
        data matrix with (1 - epsilon) * n points sampled from a subgaussian distribution.
    epsilon : float
        Corruption fraction 0 < epsilon < 0.5
    C : float
        Sufficiently large universal constant. Default 20: with the theory-style 500 the stopping rule
        ||Cov - I|| < C * epsilon is >= 25 for epsilon >= 0.05 and the filter never fires in practice
        (see experiments/itgd_linear_ridge_check.ipynb).
    max_epochs : int
        Maximum number of outer epochs.
    ref : d x d ndarray or None
        Covariance the clean data is expected to have. Default None = identity (the paper's setting: data
        whitened by the true covariance). With ridge whitening by (Sigma + lam I)^{-1/2} the clean whitened
        covariance is (Sigma + lam I)^{-1/2} Sigma (Sigma + lam I)^{-1/2}, which should be passed here.
    tol : float
        Extra stopping tolerance: stop once ||Cov - ref|| < max(C * epsilon, tol). Use it to cover the clean
        sampling fluctuation of the weighted covariance (about 2 sqrt(d_eff / n) + d_eff / n), which the
        epsilon-only rule ignores; without it the filter can drive every weight to 0 when C * epsilon is
        below the sampling noise.
    approx : bool or None
        True: approximate MMW scores (JL sketch + truncated Taylor series, see approx_mmw_scores) instead of
        forming U = exp(.) / tr exp(.) with expm. None: use the module default APPROX_DEFAULT.
    jl_dim : int or None
        Sketch dimension r for approx=True. Default ceil(8 log n), capped at d.
    rng : np.random.Generator or None
        Randomness for the sketch (approx=True only).
    
    Returns
    -------
    omega : n ndarray
    """

    n, d = X.shape
    approx = APPROX_DEFAULT if approx is None else approx
    if approx:
        rng = np.random.default_rng() if rng is None else rng
        r = jl_dim if jl_dim is not None else int(min(d, np.ceil(8 * np.log(max(n, 2)))))
    w = np.ones(n) / n
    I_ref = np.eye(d) if ref is None else np.asarray(ref)

    for s in range(max_epochs):
        cov = weighted_covariance(X, w)
        lam = _op_norm_sym(cov - I_ref, approx)

        # Breaking Condition
        if lam < max(C * epsilon, tol):
            return w
        
        alpha = 1 / (1.1 * lam)

        # Sum of the MMW gain matrices F_1 + ... + F_{t-1} (kept as one running matrix) and a bound on its norm
        F_sum = np.zeros((d, d))
        F_norm_sum = 0.0
        cov_t = cov

        for t in range(int(np.log(d)) + 2):
            lam_t = _op_norm_sym(cov_t - I_ref, approx)

            # Terminate Epoch
            if lam_t <= 0.5 * lam:
                break

            mu_t = weighted_mean(X, w)
            X_centered_t = X - mu_t
            if approx:
                # tau_t,i ~= (x_i - mu_t)^T U_t (x_i - mu_t) and q_t = <cov_t - ref, U_t> = sum_i w_i tau_i / sum w - tr(ref U_t)
                tau_t, tr_refU = approx_mmw_scores(X_centered_t, alpha * F_sum, None if ref is None else I_ref,
                                                   r, rng, radius=alpha * F_norm_sum)
                q_t = np.sum(w * tau_t) / np.sum(w) - tr_refU
            else:
                U_t = mmw_update(d, [F_sum] if t > 0 else [], alpha)
                q_t = np.einsum('ij,ij->', cov_t - I_ref, U_t)    # <cov_t - I, U_t> (Frobenius)
                tau_t = None

            if q_t > lam / 5:
                if tau_t is None:
                    # For i = 0 ... n, tau_t,i = (x_i - mu_t)^T U_t (x_i - mu_t)
                    tau_t = np.einsum('ij,jk,ik->i', X_centered_t, U_t, X_centered_t)

                # sort tau scores in descending order and pick the first m sorted weights such that
                # sum(w_i + ... + w_m) >= 2 * epsilon
                desc_idx = np.argsort(tau_t)[::-1]
                desc_idx = desc_idx[w[desc_idx] > 0]          # points already at weight 0 cannot be filtered further
                m = np.searchsorted(np.cumsum(w[desc_idx]), 2 * epsilon, side='right')
                m = max(m, 1)                                  # at least the top-scoring point (m = 0 used to raise)

                update_idx = desc_idx[:m]
                w[update_idx] = filter_1d(w[update_idx], tau_t[update_idx], 0.25)

            cov_t = weighted_covariance(X, w)                  # reused as next step's cov_t
            F_t = cov_t - I_ref
            F_sum += F_t
            F_norm_sum += _op_norm_sym(F_t, approx)

    return w
