"""
robust_rff_itgd.py - parallel version of the experiments in robust_rff_itgd.ipynb (sample split + ITGD on random
Fourier features, Gaussian kernel, Hermite f*). The setup (f*, RFF map, attacks, covariance estimators, CV lambda,
run_trial) is copied from the notebook and runs on import, deterministically given SEED.

One job = one (attack, epsilon, trial) draw with its own seeded rng, so results do not depend on job order and an
interrupted run resumes where it stopped: each job writes results/robust_rff_itgd/sweep/<attack>_eps<eps>_t<trial>.csv.
After the sweep the per-job files are concatenated into results/robust_rff_itgd/robust_rff_itgd_all.csv, and the
setup diagnostics the notebook plots (f* spectrum, CV curve, RFF covariance spectrum, 1-D slices of the hypotheses)
are written next to it. robust_rff_itgd.ipynb only reads these files and plots.

Usage:  python robust_rff_itgd.py [--n-jobs N] [--rerun] [--only ATTACK] [--eps E ...] [--trials T]
                                  [--skip-diagnostics] [--diagnostics-only] [--n N] [--D D] [--eps-eff]
  --n N       sample size (default 2000)
  --D D       number of random features (default ceil(sqrt(n) log n))
  --eps-eff   give ITGD epsilon_eff = max(epsilon_B, sqrt(D / n_B)), so the filter does not chase sampling noise
Runs with non-default --n / --D / --eps-eff write to results/robust_rff_itgd_n<n>_D<D>[_epseff]/.
The settings reach the worker processes through the environment variables RFF_N, RFF_D, RFF_EPS_EFF, RFF_C_LAM.
"""
import os, sys, time, json, argparse
from itertools import combinations_with_replacement
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # repo root
import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge

if __name__ == "__main__":
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--n-jobs", type=int, default=-1)
    _ap.add_argument("--rerun", action="store_true", help="recompute draws whose CSV already exists")
    _ap.add_argument("--only", default=None, help="run a single attack")
    _ap.add_argument("--eps", type=float, nargs="*", default=None, help="subset of epsilon values")
    _ap.add_argument("--trials", type=int, default=None)
    _ap.add_argument("--skip-diagnostics", action="store_true")
    _ap.add_argument("--diagnostics-only", action="store_true")
    _ap.add_argument("--n", type=int, default=None, help="sample size (default 2000)")
    _ap.add_argument("--D", type=int, default=None, help="random features (default ceil(sqrt(n) log n))")
    _ap.add_argument("--eps-eff", action="store_true", help="ITGD gets max(eps_B, sqrt(D / n_B))")
    ARGS = _ap.parse_args()
    if ARGS.n is not None:
        os.environ["RFF_N"] = str(ARGS.n)
    if ARGS.D is not None:
        os.environ["RFF_D"] = str(ARGS.D)
    if ARGS.eps_eff:
        os.environ["RFF_EPS_EFF"] = "1"

SEED = 0
rng = np.random.default_rng(SEED)

# =====================================================================================================================
# Setup (copied from robust_rff_itgd.ipynb, sections 1-3)
# =====================================================================================================================
d, noise = 10, 0.3                # input dim, noise std
sigma = 2.0 * np.sqrt(d / 5)      # kernel width ~ sqrt(d): typical ||x - x'||^2 = 2d, so k(x, x') ~ e^{-5/4} for every d
r_source = 1.0                    # source exponent r in f* = T^r g
MAX_MODES = 5000                  # cap on the number of eigenfunctions kept (sets the degree truncation q)


def gaussian_kernel(X1, X2, sigma):
    sq = np.sum(X1**2, 1)[:, None] - 2 * X1 @ X2.T + np.sum(X2**2, 1)[None, :]
    return np.exp(-np.maximum(sq, 0) / (2 * sigma**2))


def sample_x(n, rng):
    return rng.normal(size=(n, d))


# --- closed-form eigensystem of T in one coordinate (Rasmussen & Williams 2006, Sec. 4.3.1) ---
a_h, b_h = 1 / 4, 1 / (2 * sigma**2)      # a^{-1} = 4 Var(X_j), b^{-1} = 2 sigma^2
c_h = np.sqrt(a_h**2 + 2 * a_h * b_h)
B_h = b_h / (a_h + b_h + c_h)             # eigenvalue ratio per unit of polynomial degree
lam0_h = np.sqrt(2 * a_h / (a_h + b_h + c_h))   # 1-D eigenvalues mu_k = lam0_h * B_h^k


def hermite_functions(x, q):
    # e_0..e_q at x (any shape), orthonormal in L^2(N(0,1)):
    # e_k(x) = sqrt(2 sqrt(c)) e^{-(c-a) x^2} psi_k(sqrt(2c) x), psi_k = H_k / sqrt(2^k k!) via its stable recurrence
    u = np.sqrt(2 * c_h) * x
    psi = np.empty((q + 1,) + np.shape(x))
    psi[0] = 1.0
    if q >= 1:
        psi[1] = np.sqrt(2.0) * u
    for k in range(1, q):
        psi[k + 1] = np.sqrt(2.0 / (k + 1)) * u * psi[k] - np.sqrt(k / (k + 1)) * psi[k - 1]
    return np.sqrt(2 * np.sqrt(c_h)) * np.exp(-(c_h - a_h) * x**2) * psi


# --- d-dim eigenfunctions e_alpha(x) = prod_j e_{alpha_j}(x_j), eigenvalue mu_alpha = lam0^d B^|alpha| ---
q_deg = max(k for k in range(11) if comb(k + d, d) <= MAX_MODES)
alphas = np.array([np.bincount(np.array(t, dtype=int), minlength=d)
                   for k in range(q_deg + 1) for t in combinations_with_replacement(range(d), k)])
degree = alphas.sum(1)
mu_modes = lam0_h**d * B_h**degree        # already non-increasing (modes are listed by degree)


def eigenfunctions(X):
    # (len(X), n_modes) matrix of e_alpha(x_i)
    H = hermite_functions(X, q_deg)       # (q+1, len(X), d)
    P = np.ones((len(X), len(alphas)))
    for j in range(d):
        P *= H[alphas[:, j], :, j].T
    return P


# --- f* = T^r g with g white noise on the non-constant modes, rescaled to ||f*||_{L^2(P_X)} = 1 ---
g_modes = rng.normal(size=len(alphas)) / np.sqrt(len(alphas) - 1)
g_modes[degree == 0] = 0.0                # constant mode left out (see text)
f_scale = np.sqrt(np.sum((mu_modes**r_source * g_modes) ** 2))
f_coef = mu_modes**r_source * g_modes / f_scale   # <f*, e_alpha>
R_source = np.linalg.norm(g_modes) / f_scale      # ||g||_{L^2(P_X)} after the rescaling


def f_star(X, rows=2000):
    return np.concatenate([eigenfunctions(X[s:s + rows]) @ f_coef for s in range(0, len(X), rows)])


def sample_xy(n, rng):
    X = sample_x(n, rng)
    return X, f_star(X) + noise * rng.normal(size=n)


X_eval = sample_x(20000, rng)     # Monte-Carlo proxy for P_X
f_eval = f_star(X_eval)


def l2_dist(p, q):
    # ||p - q||_{L^2(P_X)} estimated on X_eval
    return float(np.sqrt(np.mean((p - q) ** 2)))


# truncation check: Mercer's k(x, x') = sum_alpha mu_alpha e_alpha(x) e_alpha(x') on 500 random pairs
E1, E2 = eigenfunctions(X_eval[:500]), eigenfunctions(X_eval[500:1000])
mercer_err = np.max(np.abs(np.sum(E1 * mu_modes * E2, 1) - np.diag(gaussian_kernel(X_eval[:500], X_eval[500:1000], sigma))))
deg_share = np.bincount(degree, weights=f_coef**2)
if __name__ == "__main__":
    print(f"B = {B_h:.4f} per degree,  {len(alphas)} eigenfunctions up to total degree q = {q_deg},  "
          f"Mercer truncation error = {mercer_err:.1e}")
    print("share of ||f*||^2 by degree 0..q:", np.round(deg_share, 4))
    print(f"||f*||_L2 = 1 (exact), Monte Carlo on X_eval = {np.sqrt(np.mean(f_eval**2)):.3f},  R = ||g|| = {R_source:.3g},  "
          f"sup|f*| on X_eval = {np.max(np.abs(f_eval)):.3f},  noise std = {noise}")


def sample_rff(d, D, sigma, rng):
    # Draw the random feature map parameters (omega_j, b_j) for the Gaussian kernel of width sigma.
    Omega = rng.normal(0.0, 1.0 / sigma, size=(D, d))
    b = rng.uniform(0.0, 2 * np.pi, size=D)
    return Omega, b


def rff(X, Omega, b):
    # Feature matrix Phi with rows phi(x_i) = sqrt(2/D) cos(Omega x_i + b), Omega = [omega_1 ... omega_D]^T.
    return np.sqrt(2.0 / Omega.shape[0]) * np.cos(X @ Omega.T + b)


ATTACKS = ["lowvar"]                 # full set: ["label_flip", "tail", "gross", "lowvar"]


def corrupt_inputs(X, y, epsilon, attack, rng, y_bound, feat=None):
    # Strong contamination of complete pairs (x, y) in input space; features are computed afterwards.
    # feat = (Omega, b, mu, u_min) is used only by the white-box `lowvar` attack.
    n, d = X.shape
    n_bad = int(np.floor(epsilon * n))
    Xc, yc = X.copy(), y.copy()
    if n_bad == 0:
        return Xc, yc, np.zeros(0, dtype=int)
    idx = rng.choice(n, n_bad, replace=False)
    u = rng.normal(size=(n_bad, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)   # random unit directions
    if attack == "label_flip":
        yc[idx] = -y[idx]
    elif attack == "cluster":
        f_X = f_star(X)                               # omniscient adversary: knows f*
        j = np.argmax(np.abs(f_X))
        Xc[idx] = X[j] + 0.05 * rng.normal(size=(n_bad, d))
        yc[idx] = -np.sign(f_X[j]) * y_bound
    elif attack == "tail":
        Xc[idx] = 3 * np.sqrt(d) * u
        yc[idx] = y_bound
    elif attack == "gross":
        Xc[idx] = 100 * np.sqrt(d) * u
        yc[idx] = 100 * y_bound
    elif attack == "lowvar":
        # White-box: knows the feature map, the clean feature mean mu and the lowest-variance eigenvector u_min of
        # Sigma. Candidate inputs are drawn at 3x the clean scale (norm ~ 3 sqrt(d), the radius of `tail`); the n_bad whose
        # features stick out furthest along +u_min are kept, and their labels are shifted by y_bound so the fit is pulled
        # along u_min. (Drawing candidates from P_X itself only inflates the variance along u_min about 3x.)
        Omega, b, mu, u_min = feat
        cand = 3 * sample_x(20 * n, rng)
        s = (rff(cand, Omega, b) - mu) @ u_min
        top = np.argsort(-s)[:n_bad]
        Xc[idx] = cand[top]
        yc[idx] = f_star(cand[top]) + y_bound
    else:
        raise ValueError(attack)
    return Xc, yc, idx


def geometric_median_gram(H, max_iter=500, tol=1e-10):
    # Weiszfeld iteration for the geometric median of points P_1..P_k, given only their Gram matrix H[b, c] = <P_b, P_c>.
    # The iterate stays a convex combination g = sum_b lam_b P_b, so every distance is a quadratic form in H.
    # Returns the weights lam.
    lam = np.full(len(H), 1.0 / len(H))
    for _ in range(max_iter):
        H_lam = H @ lam
        dist = np.sqrt(np.maximum(np.diag(H) - 2 * H_lam + lam @ H_lam, 0))   # ||P_b - g||
        w = 1.0 / np.maximum(dist, 1e-12)
        lam_new = w / w.sum()
        step = lam_new - lam
        lam = lam_new
        if np.sqrt(max(step @ H @ step, 0)) <= tol * max(1.0, np.sqrt(max(lam @ H @ lam, 0))):
            break
    return lam


def covariance(Phi, epsilon, method, phi_bound, rng):
    # Estimate the feature mean mu = E[phi] and the centered covariance Sigma = Cov(phi) from (possibly corrupted)
    # feature rows Phi. Returns (mu, Sigma).
    #   empirical : sample mean and covariance (nonrobust)
    #   bound     : drop ||phi|| > phi_bound (clean RFFs satisfy it deterministically), then sample mean / covariance
    #   gmom      : bound filter, then geometric median-of-means of the block covariances over k = 2 floor(eps n) + 1 blocks
    def sample_moments(Phi):
        mu = Phi.mean(0)
        return mu, (Phi - mu).T @ (Phi - mu) / len(Phi)
    if method == "empirical":
        return sample_moments(Phi)
    n_total = len(Phi)
    Phi = Phi[np.sum(Phi**2, axis=1) <= phi_bound**2 * (1 + 1e-9)]
    if method == "bound":
        return sample_moments(Phi)
    if method == "gmom":
        n, D = Phi.shape
        n_bad = int(np.floor(epsilon * n_total))
        k = int(min(2 * n_bad + 1, n // 2)) if n_bad > 0 else 1
        blocks = np.array_split(rng.permutation(n), k)
        # Block covariances C_b = M_b - m_b m_b^T (M_b = Phi_b^T Phi_b / |b|, m_b = block mean) are never formed. With
        # G = Phi Phi^T and P[b, i] = 1/|b| for i in block b, their Frobenius Gram matrix is
        #   <C_b, C_c> = <M_b, M_c> - m_c^T M_b m_c - m_b^T M_c m_b + (m_b^T m_c)^2,
        #   <M_b, M_c> = [P G^2 P^T]_bc (elementwise square),  m_c^T M_b m_c = [P (G P^T)^2]_bc,  m_b^T m_c = [P G P^T]_bc.
        # Memory O(n^2 + kn) instead of O(k D^2).
        P = np.zeros((k, n))
        for b, B in enumerate(blocks):
            P[b, B] = 1.0 / len(B)
        G = Phi @ Phi.T
        cross = P @ (G @ P.T) ** 2                 # [b, c] = m_c^T M_b m_c
        H = P @ G**2 @ P.T - cross - cross.T + (P @ G @ P.T) ** 2
        lam_b = geometric_median_gram(H)           # Sigma_tilde = sum_b lam_b C_b
        means = P @ Phi                            # block means m_b
        mu = lam_b @ means
        Sigma = (Phi * (lam_b @ P)[:, None]).T @ Phi - (means * lam_b[:, None]).T @ means
        ev, V = np.linalg.eigh((Sigma + Sigma.T) / 2)
        return mu, (V * np.maximum(ev, 0)) @ V.T  # clip round-off negatives
    raise ValueError(method)


def ridge(Phi, y, lam):
    n, D = Phi.shape
    return np.linalg.solve(Phi.T @ Phi / n + lam * np.eye(D), Phi.T @ y / n)


phi_bound = np.sqrt(2.0)
y_bound = np.max(np.abs(f_eval)) + 3 * noise


n = int(os.environ.get("RFF_N", 2000))   # sample size (default 2000; --n)
C_GRID = np.logspace(-3, 1, 25)    # candidate constants c in lambda = c / sqrt(n)
N_FOLDS = 5


def cv_lambda_constant(X, y, c_grid, n_folds, rng):
    # K-fold CV for exact KRR with lambda = c / sqrt(n_fit), n_fit = training-fold size, so c transfers to the full n.
    # One eigendecomposition per fold serves the whole grid: alpha = U diag(1 / (mu + n_fit lambda)) U^T y.
    folds = np.array_split(rng.permutation(len(X)), n_folds)
    mse = np.zeros((n_folds, len(c_grid)))
    for f, val in enumerate(folds):
        fit = np.setdiff1d(np.arange(len(X)), val)
        mu, U = np.linalg.eigh(gaussian_kernel(X[fit], X[fit], sigma))
        Uy = U.T @ y[fit]
        K_val = gaussian_kernel(X[val], X[fit], sigma)
        for j, c in enumerate(c_grid):
            alpha = U @ (Uy / (mu + len(fit) * c / np.sqrt(len(fit))))
            mse[f, j] = np.mean((K_val @ alpha - y[val]) ** 2)
    return mse.mean(0), mse.std(0) / np.sqrt(n_folds)


X_cv, y_cv = sample_xy(n, rng)     # independent clean sample, used only to choose c
if "RFF_C_LAM" in os.environ:      # worker processes: reuse the main process's CV choice (CV is O(n^3))
    C_LAM, cv_mse, cv_se = float(os.environ["RFF_C_LAM"]), None, None
    _ = rng.permutation(len(X_cv))  # keep the random stream as if CV had run
else:
    cv_mse, cv_se = cv_lambda_constant(X_cv, y_cv, C_GRID, N_FOLDS, rng)
    C_LAM = C_GRID[np.argmin(cv_mse)]
    os.environ["RFF_C_LAM"] = repr(float(C_LAM))
lam = C_LAM / np.sqrt(n)           # ridge parameter, lambda = c / sqrt(n)


D = int(os.environ.get("RFF_D", 0)) or int(np.ceil(np.sqrt(n) * np.log(n)))   # random features, D ~ sqrt(n) log n (--D)
EPS_EFF = os.environ.get("RFF_EPS_EFF") == "1"   # --eps-eff: ITGD gets max(eps_B, sqrt(D / n_B))
COV_METHOD = "gmom"                # robust Sigma on half A: "gmom" or "bound"
ETA, T_ITGD = 1.0, 50              # ITGD step size and number of iterations
LAM_W = 0.0                        # whitening floor: 0 = standard whitening with Sigma_tilde^{-1/2} (was lam * ETA * T_ITGD)
EPS_ITGD_MIN = 0.005               # epsilon floor passed to ITGD (see note above)


def itgd_epsilon(epsilon):
    # corruption level assumed by ITGD on half B: split slack + floor (see note above); with --eps-eff also at least
    # sqrt(D / n_B), the size of the sampling fluctuation of the whitened covariance, so the filter does not chase noise
    eps_B = max(epsilon + 3 * np.sqrt(epsilon / n), EPS_ITGD_MIN)
    return min(max(eps_B, np.sqrt(D / (n - n // 2))), 0.49) if EPS_EFF else eps_B


def itgd_linear_w(X_train, y_train, Sigma, epsilon, eta=0.1, T=500, tol=1e-8):
    # algorithms.itgd_scaled.itgd_linear (identity activation), copied so that it also returns the covariate-filter
    # weights omega for the diagnostics. Same computation, same result.
    from algorithms.covariate_filtering import covariate_filtering
    import scipy.linalg as la
    n_, d_ = X_train.shape
    W = la.fractional_matrix_power(Sigma, -0.5).real
    Xw = X_train @ W
    omega = np.asarray(covariate_filtering(Xw, epsilon)).ravel() * n_
    w = np.zeros(d_)
    k = int(np.ceil(n_ * (1 - epsilon)))
    for _ in range(T):
        r = (Xw @ w - y_train) ** 2
        S = np.argsort(r)[:k]
        grad = Xw[S].T @ (omega[S] * (Xw[S] @ w - y_train[S])) / k
        w -= eta * grad
        if np.linalg.norm(grad) < tol:
            break
    return W @ w, omega


def fit_itgd(Phi_B, y_B, mu, Sigma_tilde, epsilon):
    # ITGD on centered features phi - mu, whitened with Sigma_tilde + lambda_w I (lambda_w = LAM_W, 0 by default); the response is centered by its median
    # and the intercept is refit afterwards as a trimmed mean of the residuals (see "Centering" above).
    # Returns (beta, beta0) with f(x) = phi(x)^T beta + beta0.
    eps_B = itgd_epsilon(epsilon)
    Phi_c = Phi_B - mu
    y0 = np.median(y_B)
    Sigma_w = Sigma_tilde + LAM_W * np.eye(len(Sigma_tilde))   # whitening matrix passed to ITGD
    beta, omega = itgd_linear_w(Phi_c, y_B - y0, Sigma_w, eps_B, eta=ETA, T=T_ITGD)
    r = y_B - Phi_c @ beta
    keep = np.argsort(np.abs(r - np.median(r)))[: int(np.ceil(len(r) * (1 - eps_B)))]
    FILTER_W[0] = omega                       # diagnostics: filter weights of the last fit (see run_trial)
    return beta, r[keep].mean() - mu @ beta


FILTER_W = [None]


def predict_krr(model, Xq, rows=2000):
    # chunked KernelRidge.predict: the full (len(Xq), n) kernel matrix does not fit in memory for large n
    return np.concatenate([model.predict(Xq[s:s + rows]) for s in range(0, len(Xq), rows)])


def run_trial(epsilon, attack, rng, trial=0, return_predictor=False):
    # --- clean sample, feature map, population moments (Monte Carlo on X_eval) ---
    X, y = sample_xy(n, rng)
    Omega, b = sample_rff(d, D, sigma, rng)
    Phi_eval = rff(X_eval, Omega, b)
    mu_pop = Phi_eval.mean(0)
    Sigma_pop = (Phi_eval - mu_pop).T @ (Phi_eval - mu_pop) / len(Phi_eval)   # centered population covariance
    u_min = np.linalg.eigh(Sigma_pop)[1][:, 0]                                 # lowest-variance direction (lowvar attack)

    # --- adversary replaces an epsilon fraction of (x, y) pairs in input space, then all points are featurized ---
    Xo, yo, bad = corrupt_inputs(X, y, epsilon, attack, rng, y_bound, feat=(Omega, b, mu_pop, u_min))
    Phi, Phi_o = rff(X, Omega, b), rff(Xo, Omega, b)
    is_bad = np.zeros(n, dtype=bool); is_bad[bad] = True

    # --- sample split: A -> robust mean / covariance, B -> ITGD regression ---
    perm = rng.permutation(n)
    A, B = perm[: n // 2], perm[n // 2:]
    mu_rob, Sigma_rob = covariance(Phi_o[A], epsilon, COV_METHOD, phi_bound, rng)
    mu_emp, Sigma_emp = covariance(Phi_o[A], epsilon, "empirical", phi_bound, rng)

    krr = KernelRidge(alpha=n * lam, kernel="rbf", gamma=1 / (2 * sigma**2)).fit(X, y)
    krr_bad = KernelRidge(alpha=n * lam, kernel="rbf", gamma=1 / (2 * sigma**2)).fit(Xo, yo)  # contaminated sample
    fits = {   # name -> (beta, beta0), f(x) = phi(x)^T beta + beta0
        "oracle clean RFF":   (ridge(Phi, y, lam), 0.0),
        "nonrobust RFF":      (ridge(Phi_o, yo, lam), 0.0),
    }
    filt = {}  # ITGD variant -> covariate-filter weights on half B
    for name, (mu_, S_) in [("ITGD (robust Σ)", (mu_rob, Sigma_rob)), ("ITGD (empirical Σ)", (mu_emp, Sigma_emp)),
                            ("ITGD (oracle Σ)", (mu_pop, Sigma_pop))]:
        fits[name] = fit_itgd(Phi_o[B], yo[B], mu_, S_, epsilon)
        filt[name] = FILTER_W[0]

    def predict(Xq):
        # every hypothesis evaluated at the query points Xq
        Phi_q = rff(Xq, Omega, b)
        return {"clean KRR": predict_krr(krr, Xq), "corrupted KRR": predict_krr(krr_bad, Xq),
                **{name: Phi_q @ beta + beta0 for name, (beta, beta0) in fits.items()}}

    preds = {"clean KRR": predict_krr(krr, X_eval), "corrupted KRR": predict_krr(krr_bad, X_eval)}
    preds.update({name: Phi_eval @ beta + beta0 for name, (beta, beta0) in fits.items()})

    # per ITGD variant: fraction of the half-B outliers in the final trimmed set, and the covariate-filter state
    k = int(np.ceil(len(B) * (1 - itgd_epsilon(epsilon))))
    n_bad_B = is_bad[B].sum()
    diag = {}
    for name, omega in filt.items():
        beta_, beta0_ = fits[name]
        kept = np.argsort((Phi_o[B] @ beta_ + beta0_ - yo[B]) ** 2)[:k]
        diag[name] = dict(
            outliers_kept=is_bad[B][kept].sum() / n_bad_B if n_bad_B else np.nan,
            filter_mass=float(omega.mean()),                            # mean weight; ~1 = untouched, ~0 = collapsed
            filter_frac_kept=float(np.mean(omega > 0.5)),               # points with weight > 1/2
            filter_mass_clean=float(omega[~is_bad[B]].mean()),
            filter_mass_bad=float(omega[is_bad[B]].mean()) if n_bad_B else np.nan)

    f_std = np.std(f_eval)                                   # std(f*) under P_X, estimated on X_eval
    naive_err = l2_dist(preds["corrupted KRR"], f_eval)       # naive KRR = exact KRR on the corrupted sample
    rows = []
    for name, p in preds.items():
        Sigma_used = {"ITGD (robust Σ)": Sigma_rob, "ITGD (empirical Σ)": Sigma_emp}.get(name)
        rows.append(dict(trial=trial, epsilon=epsilon, attack=attack, hypothesis=name,
                         dist_to_krr=l2_dist(p, preds["clean KRR"]),     # ||f_hat - f_KRR||_{L2(P_X)}
                         dist_to_fstar=l2_dist(p, f_eval),              # ||f_hat - f*||_{L2(P_X)}
                         rel_std=l2_dist(p, f_eval) / f_std,            # ||f_hat - f*|| / std(f*)
                         rel_naive=l2_dist(p, f_eval) / naive_err,      # ||f_hat - f*|| / ||f_naive - f*||
                         op_err=np.linalg.norm(Sigma_used - Sigma_pop, 2) if Sigma_used is not None else np.nan,
                         n=n, D=D, eps_itgd=itgd_epsilon(epsilon) if name in diag else np.nan,
                         **diag.get(name, dict(outliers_kept=np.nan, filter_mass=np.nan, filter_frac_kept=np.nan,
                                               filter_mass_clean=np.nan, filter_mass_bad=np.nan))))
    return (rows, predict) if return_predictor else rows


# =====================================================================================================================
# Parallel driver
# =====================================================================================================================
EPS_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]
N_TRIALS = 5
_DEFAULT = (n == 2000 and "RFF_D" not in os.environ and not EPS_EFF)
OUT = os.path.join(HERE, "results", "robust_rff_itgd" if _DEFAULT else f"robust_rff_itgd_n{n}_D{D}{'_epseff' if EPS_EFF else ''}")
SWEEP = os.path.join(OUT, "sweep")
ALL_CSV = os.path.join(OUT, "robust_rff_itgd_all.csv")


def job_rng(attack, eps, trial):
    # independent stream per draw, so a draw is reproducible on its own and the order of the pool does not matter
    return np.random.default_rng([SEED, 1, sum(map(ord, attack)), int(round(eps * 10000)), trial])


def job(attack, eps, trial, rerun=False):
    path = os.path.join(SWEEP, f"{attack}_eps{eps:g}_t{trial}.csv")
    if os.path.exists(path) and not rerun:
        return path, 0.0
    t0 = time.time()
    pd.DataFrame(run_trial(eps, attack, job_rng(attack, eps, trial), trial)).to_csv(path, index=False)
    return path, time.time() - t0


def load_sweep():
    import glob
    files = sorted(glob.glob(os.path.join(SWEEP, "*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def line_slice(eps, X_line):
    # one draw (rng SEED + 1, as in the notebook) at contamination eps; every hypothesis evaluated on X_line
    _, predict = run_trial(eps, LINE_ATTACK, np.random.default_rng(SEED + 1), return_predictor=True)
    return eps, predict(X_line)


def diagnostics(n_jobs=-1):
    # Everything the notebook plots besides the epsilon sweep. Same random streams as the notebook.
    from joblib import Parallel, delayed, parallel_config
    u = rng.normal(size=d); u /= np.linalg.norm(u)          # random line of section 5 (drawn before anything else)
    ts = np.linspace(-3, 3, 200)
    X_line = ts[:, None] * u[None, :]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        line_jobs = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(line_slice)(eps, X_line) for eps in LINE_EPS)
        line_out = dict(line_jobs)
    # --- setup summary ---
    setup = dict(SEED=SEED, n=n, d=d, D=D, sigma=sigma, noise=noise, r_source=r_source, MAX_MODES=MAX_MODES,
                 q_deg=int(q_deg), n_modes=len(alphas), B_h=B_h, mercer_err=float(mercer_err), R_source=float(R_source),
                 f_eval_mc_norm=float(np.sqrt(np.mean(f_eval**2))), f_eval_sup=float(np.max(np.abs(f_eval))),
                 f_std=float(np.std(f_eval)), y_bound=float(y_bound), C_LAM=float(C_LAM), lam=float(lam),
                 N_FOLDS=N_FOLDS, COV_METHOD=COV_METHOD, ETA=ETA, T_ITGD=T_ITGD, LAM_W=float(LAM_W), EPS_EFF=EPS_EFF,
                 EPS_ITGD_MIN=EPS_ITGD_MIN, ATTACKS=ATTACKS, EPS_GRID=EPS_GRID, N_TRIALS=N_TRIALS,
                 deg_share=[float(s) for s in deg_share])

    # --- 1a. spectrum of T and energy of f* (notebook section 1a) ---
    nz = f_coef != 0
    mu_sorted, coef2 = mu_modes[nz], f_coef[nz] ** 2
    envelope = mu_sorted ** (2 * r_source) / ((len(alphas) - 1) * f_scale**2)
    pd.DataFrame(dict(j=np.arange(1, len(mu_sorted) + 1), mu=mu_sorted, coef2=coef2, envelope=envelope)).to_csv(
        os.path.join(OUT, "f_spectrum.csv"), index=False)

    # --- 2a. CV curve and oracle error ---
    mu_k, U = np.linalg.eigh(gaussian_kernel(X_cv, X_cv, sigma))
    Uy = U.T @ y_cv
    K_ev = gaussian_kernel(X_eval[:5000], X_cv, sigma)
    oracle = np.array([np.mean((K_ev @ (U @ (Uy / (mu_k + n * c / np.sqrt(n)))) - f_eval[:5000]) ** 2)
                       for c in C_GRID]) + noise**2
    pd.DataFrame(dict(c=C_GRID, cv_mse=cv_mse, cv_se=cv_se, oracle=oracle)).to_csv(os.path.join(OUT, "cv.csv"), index=False)

    # --- 3. clean RFF covariance spectrum and relative error per eigendirection ---
    rng_spec = np.random.default_rng(SEED + 1)
    Omega_spec, b_spec = sample_rff(d, D, sigma, rng_spec)
    N_SPEC = 200_000
    Phi_spec = rff(sample_x(N_SPEC, rng_spec), Omega_spec, b_spec)
    mu_spec = Phi_spec.mean(0)
    Sigma_rff = np.cov(Phi_spec, rowvar=False)
    ev_rff, U_rff = np.linalg.eigh(Sigma_rff)
    ev_rff, U_rff = ev_rff[::-1], U_rff[:, ::-1]
    X_s, y_s = sample_xy(n, rng_spec)
    spec = dict(j=np.arange(1, D + 1), eigenvalue=ev_rff)
    op_rel = {}
    for label, attack, eps, method in [("clean, sample covariance", "label_flip", 0.0, "empirical"),
                                       ("lowvar, sample covariance", "lowvar", EPS_SPEC, "empirical"),
                                       ("lowvar, robust covariance", "lowvar", EPS_SPEC, "gmom")]:
        Xo, _, _ = corrupt_inputs(X_s, y_s, eps, attack, rng_spec, y_bound, feat=(Omega_spec, b_spec, mu_spec, U_rff[:, -1]))
        A = rng_spec.permutation(n)[: n // 2]
        _, Sigma_hat = covariance(rff(Xo[A], Omega_spec, b_spec), eps, method, phi_bound, rng_spec)
        op_rel[label] = float(np.linalg.norm(Sigma_hat - Sigma_rff, 2) / ev_rff[0])
        spec["rel: " + label] = np.einsum("ij,ik,kj->j", U_rff, Sigma_hat, U_rff) / ev_rff
    pd.DataFrame(spec).to_csv(os.path.join(OUT, "rff_spectrum.csv"), index=False)
    setup.update(EPS_SPEC=EPS_SPEC, N_SPEC=N_SPEC, op_rel=op_rel)

    # --- 5. hypotheses along a random line (attack LINE_ATTACK, one draw per epsilon) ---
    line = []
    for eps in LINE_EPS:
        preds = {"f_star": f_star(X_line), **line_out[eps]}
        line += [dict(epsilon=eps, t=t, **{k: float(v[i]) for k, v in preds.items()}) for i, t in enumerate(ts)]
    pd.DataFrame(line).to_csv(os.path.join(OUT, "hypotheses_line.csv"), index=False)
    setup.update(LINE_ATTACK=LINE_ATTACK, LINE_EPS=LINE_EPS)

    with open(os.path.join(OUT, "setup.json"), "w") as f:
        json.dump(setup, f, indent=1, ensure_ascii=False)


EPS_SPEC = 0.1                    # contamination level of the spectrum figure
LINE_ATTACK, LINE_EPS = "lowvar", [0.0, 0.1, 0.2]


if __name__ == "__main__":
    from joblib import Parallel, delayed, parallel_config
    args = ARGS
    if args.trials is None:
        args.trials = N_TRIALS
    os.makedirs(SWEEP, exist_ok=True)
    print(f"n={n}, D={D}, lambda={lam:.4g} (c={C_LAM:.4g}), robust Sigma: {COV_METHOD}, LAM_W={LAM_W:g}, "
          f"eps_eff={EPS_EFF} -> {OUT}", flush=True)
    t0 = time.time()
    if not args.diagnostics_only:
        attacks = [args.only] if args.only else ATTACKS
        eps_list = args.eps if args.eps is not None else EPS_GRID
        jobs = [(a, e, t) for a in attacks for e in eps_list for t in range(args.trials)]
        jobs.sort(key=lambda j: j[1])    # epsilon = 0 first: ITGD's covariate filter is slowest there (~90 s per draw)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            for path, sec in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                    delayed(job)(a, e, t, args.rerun) for a, e, t in jobs):
                print(f"[{time.time() - t0:7.1f}s] {os.path.basename(path)}  ({sec:.1f}s)", flush=True)
        df = load_sweep()
        df.to_csv(ALL_CSV, index=False)
        print(f"sweep: {len(jobs)} draws, {len(df)} rows -> {ALL_CSV}", flush=True)
    if not args.skip_diagnostics:
        diagnostics(args.n_jobs)
        print(f"diagnostics written to {OUT}", flush=True)
    print(f"done in {time.time() - t0:.1f}s")
