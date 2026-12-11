"""
rff_setup.py - shared setup for the robust RFF experiments, extracted from robust_rff_band_attack.ipynb
(Sections 1-3): Gaussian-kernel eigensystem, target f* with a source condition, RFF map, adversaries
(including the band attacks), covariance estimators, cross-validated lambda, and draw().

Importing this module runs the setup (deterministic given SEED), about 10-30 s. Generated from the
notebook; edit the notebook cells and regenerate rather than editing by hand.
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
from itertools import combinations_with_replacement
from math import comb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.kernel_ridge import KernelRidge
from algorithms.itgd_scaled import itgd_linear
from algorithms.itgd_ridge import itgd_ridge
import pickle, time

SEED = 0
rng = np.random.default_rng(SEED)

# Fixed hypothesis -> (color, marker, linestyle). Colors follow random_features_test.ipynb;
# marker + linestyle give every series a second, non-color encoding.
STYLE = {
    "clean KRR":                   ("#4a3aa7", "s", "-"),
    "corrupted KRR":               ("#7f4f24", "X", "-."),
    "oracle clean RFF":            ("#2a78d6", "o", "--"),
    "nonrobust RFF":               ("#eb6834", "v", "-"),
    "current pipeline (GMoM Σ)":   ("#898781", "h", ":"),
    "current pipeline (sample Σ)": ("#52514e", "H", "--"),
    "decoupled, ratio 1":          ("#b5179e", "*", "-."),
    "decoupled, ratio 10":         ("#eda100", "^", "-"),
    "decoupled, ratio 50":         ("#008300", "D", "-"),
    "decoupled, ratio 200":        ("#00a2a8", "d", "-"),
    "decoupled, ratio 50, oracle Σ": ("#e87ba4", "P", "--"),
}
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6,
    "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
})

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


#ATTACKS = ["label_flip", "cluster", "tail", "gross", "lowvar"]
ATTACKS = ["label_flip", "lowvar"]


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

n = 2000                           # sample size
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
cv_mse, cv_se = cv_lambda_constant(X_cv, y_cv, C_GRID, N_FOLDS, rng)
C_LAM = C_GRID[np.argmin(cv_mse)]
lam = C_LAM / np.sqrt(n)           # ridge parameter, lambda = c / sqrt(n)

# oracle check: ||f_lambda - f*||^2 + s^2 for KRR on the whole CV sample (first 5000 points of X_eval)
mu, U = np.linalg.eigh(gaussian_kernel(X_cv, X_cv, sigma))
Uy = U.T @ y_cv
K_ev = gaussian_kernel(X_eval[:5000], X_cv, sigma)
oracle = np.array([np.mean((K_ev @ (U @ (Uy / (mu + n * c / np.sqrt(n)))) - f_eval[:5000]) ** 2) for c in C_GRID]) + noise**2

fig, ax = plt.subplots(figsize=(7.5, 4))
color = STYLE["clean KRR"][0]
ax.plot(C_GRID, cv_mse, "o-", color=color, ms=4, label=f"{N_FOLDS}-fold CV MSE")
ax.fill_between(C_GRID, cv_mse - cv_se, cv_mse + cv_se, color=color, alpha=0.15, lw=0)
ax.plot(C_GRID, oracle, "--", color="#0b0b0b", lw=1.2, label=r"oracle $\|\widehat f_\lambda-f_\star\|^2_{L^2(P_X)}+s^2$")
ax.axhline(noise**2, color="#898781", ls=":", lw=1.2, label=r"noise floor $s^2$")
ax.axvline(C_LAM, color=color, ls=":", lw=1.2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$c$  ($\lambda=c/\sqrt{n}$)"); ax.set_ylabel("mean squared error")
ax.set_title(fr"CV choice: $c$ = {C_LAM:.3g}, $\lambda$ = {lam:.3g}  (oracle best $c$ = {C_GRID[np.argmin(oracle)]:.3g})")
ax.legend(fontsize=8); plt.tight_layout(); plt.close("all")
print(f"c = {C_LAM:.4g},  lambda = c/sqrt(n) = {lam:.4g}")


D = int(np.ceil(np.sqrt(n) * np.log(n)))   # number of random features, D ~ sqrt(n) log n
n_A = n // 2
RATIO_ATTACK = 50                 # the adversary aims at the band of the current pipeline (lambda_w = 50 lambda_KRR)
RATIOS = [1, 10, 50, 200]
C_FILTER = 20
ETA, T_ITGD = 1.0, 50             # current pipeline
LAM_W = lam * ETA * T_ITGD        # = 50 lambda_KRR
EPS_ITGD_MIN = 0.005
ATTACKS = ["band10", "band5"]   # band attack with residual cap 10 * noise and 5 * noise
_corrupt_inputs_base = corrupt_inputs


def corrupt_inputs(X, y, epsilon, attack, rng, y_bound, feat=None):
    # feat = (Omega, b, mu, u_min, v) ; v is used only by the band attack
    if not attack.startswith("band"):
        return _corrupt_inputs_base(X, y, epsilon, attack, rng, y_bound, feat=feat[:4])
    Omega, b, mu, _, v = feat
    resid_cap = float(attack[4:])                          # band10 -> 10
    n_, d_ = X.shape
    n_bad = int(np.floor(epsilon * n_))
    Xc, yc = X.copy(), y.copy()
    if n_bad == 0:
        return Xc, yc, np.zeros(0, dtype=int)
    idx = rng.choice(n_, n_bad, replace=False)
    cand = sample_x(20 * n_, rng)                          # in-distribution candidates
    s = (rff(cand, Omega, b) - mu) @ v
    top = np.argsort(-s)[:n_bad]
    shift = resid_cap * noise / s[top].max()               # Delta: extra residual Delta * s_i <= resid_cap * noise
    Xc[idx] = cand[top]
    yc[idx] = f_star(cand[top]) + noise * rng.normal(size=n_bad) + shift * s[top]
    return Xc, yc, idx


def itgd_epsilon(epsilon):
    return max(epsilon + 3 * np.sqrt(epsilon / n), EPS_ITGD_MIN)


def intercept(Phi_c, y_B, beta, mu, eps_B):
    r = y_B - Phi_c @ beta
    keep = np.argsort(np.abs(r - np.median(r)))[: int(np.ceil(len(r) * (1 - eps_B)))]
    return r[keep].mean() - mu @ beta


def fit_current(Phi_B, y_B, mu, Sigma_tilde, epsilon):
    # robust_rff_itgd.ipynb's fit_itgd, unchanged (early stopping, lambda_w = 50 lambda_KRR)
    eps_B = itgd_epsilon(epsilon)
    Phi_c = Phi_B - mu
    beta, _ = itgd_linear(Phi_c, y_B - np.median(y_B), Sigma_tilde + LAM_W * np.eye(len(Sigma_tilde)), eps_B, eta=ETA, T=T_ITGD)
    return (beta, intercept(Phi_c, y_B, beta, mu, eps_B)), None


def fit_decoupled(Phi_B, y_B, mu, Sigma_hat, epsilon, ratio):
    eps_B = itgd_epsilon(epsilon)
    Phi_c = Phi_B - mu
    lam_w = ratio * lam
    ev = np.clip(np.linalg.eigvalsh(Sigma_hat), 0, None)
    d_eff = np.sum(ev / (ev + lam_w))
    tol = 2 * np.sqrt(d_eff / len(y_B)) + d_eff / len(y_B)
    beta, info = itgd_ridge(Phi_c, y_B - np.median(y_B), Sigma_hat, eps_B, lam=lam, lam_w=lam_w, eta=1.0,
                            T=30 + 5 * ratio, C=C_FILTER, filter_ref=True, filter_tol=tol)
    return (beta, intercept(Phi_c, y_B, beta, mu, eps_B)), info


def draw(epsilon, attack, rng):
    X, y = sample_xy(n, rng)
    Omega, b = sample_rff(d, D, sigma, rng)
    Phi_eval = rff(X_eval, Omega, b)
    mu_pop = Phi_eval.mean(0)
    Sigma_pop = (Phi_eval - mu_pop).T @ (Phi_eval - mu_pop) / len(Phi_eval)
    ev, U = np.linalg.eigh(Sigma_pop)                       # increasing
    in_band = (ev >= lam) & (ev <= RATIO_ATTACK * lam)
    v = U[:, np.flatnonzero(in_band)[-1]]                   # top of the band
    lam_v = ev[np.flatnonzero(in_band)[-1]]
    Xo, yo, bad = corrupt_inputs(X, y, epsilon, attack, rng, y_bound, feat=(Omega, b, mu_pop, U[:, 0], v))
    is_bad = np.zeros(n, dtype=bool); is_bad[bad] = True
    perm = rng.permutation(n)
    return dict(X=X, y=y, Xo=Xo, yo=yo, is_bad=is_bad, Omega=Omega, b=b, Phi=rff(X, Omega, b), Phi_o=rff(Xo, Omega, b),
                Phi_eval=Phi_eval, mu_pop=mu_pop, Sigma_pop=Sigma_pop, ev=ev, U=U, v=v, lam_v=lam_v,
                A=perm[:n_A], B=perm[n_A:])


