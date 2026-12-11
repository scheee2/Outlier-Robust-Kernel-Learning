"""
agnostic_eval.py - attack-agnostic evaluation of the decoupled robust RFF pipeline (phase 1 of the plan
"Attack-agnostic evaluation plan for robust RFF regression"). The corruption fraction epsilon is known and swept.

Pipeline under test (5-fold overlapping cross-fitting): for k = 1..5, Sigma_hat on fold k, decoupled fit on the
other four folds (whiten with Sigma_hat + lambda_w I, covariate filter against the ridge-whitened Sigma_hat, trimmed
GD with penalty lambda_reg), average the 5 fits. Constants are set by rules that use only epsilon, n, D, B and data:

  lambda_w  = max(kappa (eps B + delta_s), lambda_reg),  B = sup ||phi||^2 = 2,
              delta_s = sqrt(2 B ||Sigma_hat|| log(2D) / m) + B log(2D) / (3 m)   (matrix Bernstein, m = |fold|)
  lambda_reg  robust CV: c in CV_C, lambda = c / sqrt(n); Sigma_hat on fold 1, regression set split 80/20, score =
              trimmed validation MSE dropping the top eps + 3 sqrt(eps / m_val) fraction of residuals
  C = 2 with the sampling tolerance t(m_R) + t(m_Sigma), t(m) = 2 sqrt(d_eff / m) + d_eff / m (regression set and
              the fold that estimates the reference both fluctuate);  trimming eps_R = eps + 3 sqrt(eps / m_R)
  T = min(30 + 5 lambda_w / lambda_reg, T_MAX)
kappa in KAPPAS is the only free constant. "current" = the pipeline used so far (lambda_w = 50 lambda_KRR, lambda_reg =
clean-CV lambda_KRR, C = 20) for comparison.

Attacks. Tuning set (kappa is chosen on these): label_flip, gross, lowvar, band5. Held-out set (reported, never used
for the choice): tail, cluster, band10, band-spread, random-shift.
  band5 / band10   in-distribution inputs with the largest score s = (phi - mu)^T v, labels f* + xi + Delta s with
                   Delta s <= cap * noise; v = top eigenvector of Sigma_pop in [lambda_KRR, lambda_w], re-aimed at
                   each configuration's lambda_w (the attacker knows the rule; it uses ||Sigma_pop|| and lambda_KRR)
  band-spread      same with the outliers split evenly over the top 10 band directions, cap 10
  random-shift     same along one random unit direction in feature space (not aimed), cap 10
Band attacks therefore give one corrupted sample per configuration; the other attacks give one sample shared by all.

One job = one (D, attack, epsilon, trial). epsilon = 0 is attack-free and runs once per (D, trial) as attack "none".
Each job writes results/agnostic/D<D>_<attack>_eps<eps>_t<trial>.csv, so an interrupted run resumes.
robust_rff_agnostic.ipynb loads the CSVs and plots.

Usage:  python agnostic_eval.py [--n-jobs N] [--rerun] [--D 340 1360] [--eps ...] [--trials T] [--attacks ...]
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rff_setup as rs
from rff_setup import np, pd, KernelRidge, ridge, l2_dist
import algorithms.covariate_filtering as cfm

cfm.APPROX_DEFAULT = True
B_PHI = 2.0                         # sup ||phi(x)||^2 for RFF
KAPPAS = [0.1, 0.3, 1.0]
CONFIGS = [f"kappa={k:g}" for k in KAPPAS] + ["current"]
TUNING = ["label_flip", "gross", "lowvar", "band5"]
HELDOUT = ["tail", "cluster", "band10", "band-spread", "random-shift"]
ATTACKS = TUNING + HELDOUT
BAND_ATTACKS = ["band5", "band10", "band-spread"]          # re-aimed per configuration
D_GRID = [340, 1360]
EPS_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]
N_TRIALS = 5
K_FOLDS = 5
CV_C = np.logspace(-2.5, 0, 6)
C_FILT = 2
C_CURRENT, RATIO_CURRENT = 20, 50
T_MAX = 2000
N_SPREAD = 10
EPS_MIN = 0.005
OUT = os.path.join(HERE, "results", "agnostic")


# ----------------------------------------------------------------------------------------------------- constant rules
def eps_for(epsilon, m):
    return max(epsilon + 3 * np.sqrt(epsilon / m), EPS_MIN)


def delta_s(S_norm, m, D):
    L = np.log(2 * D)
    return np.sqrt(2 * B_PHI * S_norm * L / m) + B_PHI * L / (3 * m)


def lam_w_rule(cfg, epsilon, S_norm, m, D, lam_reg):
    if cfg == "current":
        return RATIO_CURRENT * rs.lam
    kappa = float(cfg.split("=")[1])
    return max(kappa * (epsilon * B_PHI + delta_s(S_norm, m, D)), lam_reg)


# ----------------------------------------------------------------------------------------------------- decoupled fit
def sample_moments(Phi):
    mu = Phi.mean(0)
    return mu, (Phi - mu).T @ (Phi - mu) / len(Phi)


def prep(Phi_R, mu, Sigma_w, lam_w, eps_R, C, rng, m_sigma=None):
    # whitening + covariate filter for one regression set; independent of lambda_reg, so CV reuses it.
    # Filter tolerance: clean sampling fluctuation t(m) = 2 sqrt(d_eff / m) + d_eff / m of the regression set's whitened
    # covariance, plus t(m_sigma) for the reference Sigma_w itself (estimated from m_sigma points; None = ignore, as in
    # the current pipeline)
    m = len(Phi_R)
    ev, V = np.linalg.eigh((Sigma_w + Sigma_w.T) / 2)
    ev = np.clip(ev, 0, None)
    s = ev + lam_w
    R = (V / np.sqrt(s)) @ V.T                                  # (Sigma_w + lambda_w I)^{-1/2}
    Phi_c = Phi_R - mu
    Xw = Phi_c @ R
    ref = (V * (ev / s)) @ V.T                                  # R Sigma_w R
    d_eff = np.sum(ev / s)
    t = lambda mm: 2 * np.sqrt(d_eff / mm) + d_eff / mm
    tol = t(m) + (t(m_sigma) if m_sigma else 0.0)
    omega = np.asarray(cfm.covariate_filtering(Xw, max(eps_R, EPS_MIN), C=C, ref=ref, tol=tol, approx=True,
                                               rng=rng)).ravel() * m
    return dict(Phi_c=Phi_c, Xw=Xw, R=R, V=V, s=s, omega=omega, mu=mu, eps_R=eps_R, lam_w=lam_w)


def gd(P, y_R, lam_reg):
    # trimmed GD in whitened coordinates with penalty lambda_reg (itgd_ridge's loop), plus the trimmed intercept
    Xw, omega, V, s = P["Xw"], P["omega"], P["V"], P["s"]
    m = len(y_R)
    trim = min(P["eps_R"], 0.45)
    k = int(np.ceil(m * (1 - trim)))
    yc = y_R - np.median(y_R)
    T = int(min(30 + 5 * P["lam_w"] / lam_reg, T_MAX))
    w = np.zeros(Xw.shape[1])
    for _ in range(T):
        r = Xw @ w - yc
        S = np.argpartition(r**2, k - 1)[:k]
        w -= Xw[S].T @ (omega[S] * r[S]) / k + lam_reg * (V @ ((V.T @ w) / s))
    beta = P["R"] @ w
    r = y_R - P["Phi_c"] @ beta
    keep = np.argsort(np.abs(r - np.median(r)))[:k]
    return beta, r[keep].mean() - P["mu"] @ beta, S


def robust_cv(cfg, Phi, y, folds, epsilon, D, rng):
    # returns (c, lambda_reg, cv scores)
    if cfg == "current":
        return np.nan, rs.lam, None
    mu0, S0 = sample_moments(Phi[folds[0]])
    S_norm = np.linalg.eigvalsh(S0)[-1]
    rest = np.concatenate(folds[1:])
    cut = int(0.8 * len(rest))
    tr, va = rest[:cut], rest[cut:]                              # folds come from a random permutation
    eps_tr, eps_va = eps_for(epsilon, len(tr)), eps_for(epsilon, len(va))
    cache, scores = {}, []
    for c in CV_C:
        lam_reg = c / np.sqrt(rs.n)
        lw = lam_w_rule(cfg, epsilon, S_norm, len(folds[0]), D, lam_reg)
        key = round(lw, 12)
        if key not in cache:
            cache[key] = prep(Phi[tr], mu0, S0, lw, eps_tr, C_FILT, rng, m_sigma=len(folds[0]))
        b_, b0_, _ = gd(cache[key], y[tr], lam_reg)
        r2 = np.sort((Phi[va] @ b_ + b0_ - y[va]) ** 2)
        scores.append(r2[: int(np.ceil(len(va) * (1 - min(eps_va, 0.45))))].mean())
    j = int(np.argmin(scores))
    return CV_C[j], CV_C[j] / np.sqrt(rs.n), scores


def fit_5fold(cfg, Phi, y, folds, epsilon, D, lam_reg, rng, is_bad):
    C = C_CURRENT if cfg == "current" else C_FILT
    bs, b0s, lws, kept_bad, w_bad, w_clean = [], [], [], [], [], []
    for k in range(K_FOLDS):
        rest = np.concatenate([folds[j] for j in range(K_FOLDS) if j != k])
        mu_k, S_k = sample_moments(Phi[folds[k]])
        lw = lam_w_rule(cfg, epsilon, np.linalg.eigvalsh(S_k)[-1], len(folds[k]), D, lam_reg)
        P = prep(Phi[rest], mu_k, S_k, lw, eps_for(epsilon, len(rest)), C, rng,
                 m_sigma=None if cfg == "current" else len(folds[k]))
        b_, b0_, S = gd(P, y[rest], lam_reg)
        bs.append(b_); b0s.append(b0_); lws.append(lw)
        bad_r = is_bad[rest]
        if bad_r.any():
            kept_bad.append(bad_r[S].sum() / bad_r.sum())
            w_bad.append(P["omega"][bad_r].mean())
        w_clean.append(P["omega"][~bad_r].mean())
    info = dict(lam_w=np.mean(lws), outliers_kept=np.mean(kept_bad) if kept_bad else np.nan,
                w_bad=np.mean(w_bad) if w_bad else np.nan, w_clean=np.mean(w_clean))
    return np.mean(bs, 0), float(np.mean(b0s)), info


# ----------------------------------------------------------------------------------------------------- attacks
def band_dirs(cfg, eps, ev, U, D, n_dirs=1):
    # the attacker's version of the band [lambda_KRR, lambda_w] for this configuration (knows the rule and epsilon)
    lw = lam_w_rule(cfg, eps, ev[-1], rs.n // K_FOLDS, D, rs.lam)
    idx = np.flatnonzero((ev >= rs.lam) & (ev <= lw))
    if len(idx) < n_dirs:                                        # band (nearly) empty: smallest eigenvalues above lambda_KRR
        idx = np.flatnonzero(ev >= rs.lam)[:n_dirs]
    return U[:, idx[-n_dirs:][::-1]], lw


def scores_chunked(cand, Omega, b, mu, Vdirs, rows=5000):
    return np.concatenate([(rs.rff(cand[i:i + rows], Omega, b) - mu) @ Vdirs for i in range(0, len(cand), rows)])


def shift_attack(X, y, idx, cand, s_cand, groups, cap, rng):
    # replace X[idx] by candidates: group j takes the top-scoring unused candidates along direction j
    Xc, yc = X.copy(), y.copy()
    used = np.zeros(len(cand), dtype=bool)
    for j, pos in enumerate(groups):
        if len(pos) == 0:
            continue
        s = np.where(used, -np.inf, s_cand[:, j])
        top = np.argsort(-s)[:len(pos)]
        used[top] = True
        shift = cap * rs.noise / s[top].max()
        Xc[idx[pos]] = cand[top]
        yc[idx[pos]] = rs.f_star(cand[top]) + rs.noise * rng.normal(size=len(pos)) + shift * s[top]
    return Xc, yc


# ----------------------------------------------------------------------------------------------------- one draw
def run_draw(D, attack, eps, trial):
    rs.D = D
    a_id = (["none"] + ATTACKS).index(attack)
    rng = np.random.default_rng([rs.SEED, 31, D, int(1000 * eps), trial])      # clean data + RFF: paired over attacks
    rng_a = np.random.default_rng([rs.SEED, 32, D, int(1000 * eps), trial, a_id])
    n = rs.n
    X, y = rs.sample_xy(n, rng)
    Omega, b = rs.sample_rff(rs.d, D, rs.sigma, rng)
    folds = np.array_split(rng.permutation(n), K_FOLDS)
    Phi_eval = rs.rff(rs.X_eval, Omega, b)
    mu_pop = Phi_eval.mean(0)
    Sigma_pop = (Phi_eval - mu_pop).T @ (Phi_eval - mu_pop) / len(Phi_eval)
    ev, U = np.linalg.eigh(Sigma_pop)
    Phi = rs.rff(X, Omega, b)
    n_bad = int(np.floor(eps * n))

    # corrupted samples: {cfg: (Xo, yo, is_bad, aim)}
    data = {}
    if attack == "none" or n_bad == 0:
        shared = (X, y, np.zeros(n, dtype=bool), np.nan)
        data = {c: shared for c in CONFIGS}
    elif attack in BAND_ATTACKS or attack == "random-shift":
        idx = rng_a.choice(n, n_bad, replace=False)
        is_bad = np.zeros(n, dtype=bool); is_bad[idx] = True
        cand = rs.sample_x(20 * n, rng_a)
        if attack == "random-shift":
            u = rng_a.normal(size=D); u /= np.linalg.norm(u)
            Xo, yo = shift_attack(X, y, idx, cand, scores_chunked(cand, Omega, b, mu_pop, u[:, None]),
                                  [np.arange(n_bad)], 10.0, rng_a)
            data = {c: (Xo, yo, is_bad, np.nan) for c in CONFIGS}
        else:
            nd = N_SPREAD if attack == "band-spread" else 1
            cap = 10.0 if attack != "band5" else 5.0
            dirs = {c: band_dirs(c, eps, ev, U, D, nd) for c in CONFIGS}
            Vall = np.concatenate([dirs[c][0] for c in CONFIGS], axis=1)
            s_all = scores_chunked(cand, Omega, b, mu_pop, Vall)
            groups = np.array_split(np.arange(n_bad), nd)
            for i, c in enumerate(CONFIGS):
                Xo, yo = shift_attack(X, y, idx, cand, s_all[:, i * nd:(i + 1) * nd], groups, cap,
                                      np.random.default_rng([rs.SEED, 33, D, int(1000 * eps), trial, a_id]))
                data[c] = (Xo, yo, is_bad, dirs[c][1])
    else:
        feat = (Omega, b, mu_pop, U[:, 0], U[:, -1])
        Xo, yo, bad = rs.corrupt_inputs(X, y, eps, attack, rng_a, rs.y_bound, feat=feat)
        is_bad = np.zeros(n, dtype=bool); is_bad[bad] = True
        data = {c: (Xo, yo, is_bad, np.nan) for c in CONFIGS}

    f_std = np.std(rs.f_eval)
    kr = lambda Xf, yf: KernelRidge(alpha=n * rs.lam, kernel="rbf", gamma=1 / (2 * rs.sigma**2)).fit(Xf, yf).predict(rs.X_eval)
    p_clean_krr = kr(X, y)
    p_oracle = Phi_eval @ ridge(Phi, y, rs.lam)
    base_cache, rows = {}, []
    for cfg in CONFIGS:
        Xo, yo, is_bad, aim = data[cfg]
        key = id(Xo)
        if key not in base_cache:
            Phi_o = rs.rff(Xo, Omega, b)
            base_cache[key] = (Phi_o, kr(Xo, yo), Phi_eval @ ridge(Phi_o, yo, rs.lam))
        Phi_o, p_bad_krr, p_nonrob = base_cache[key]
        naive = l2_dist(p_bad_krr, rs.f_eval)
        t0 = time.time()
        c_star, lam_reg, cv_scores = robust_cv(cfg, Phi_o, yo, folds, eps, D, rng)
        beta, b0, info = fit_5fold(cfg, Phi_o, yo, folds, eps, D, lam_reg, rng, is_bad)
        sec = time.time() - t0
        common = dict(D=D, attack=attack, epsilon=eps, trial=trial, config=cfg, aim_lam_w=aim)
        preds = {"robust": Phi_eval @ beta + b0, "nonrobust RFF": p_nonrob, "corrupted KRR": p_bad_krr,
                 "oracle clean RFF": p_oracle, "clean KRR": p_clean_krr}
        for h, p in preds.items():
            row = dict(common, hypothesis=h, rel_std=l2_dist(p, rs.f_eval) / f_std,
                       rel_naive=l2_dist(p, rs.f_eval) / naive if naive > 0 else np.nan)
            if h == "robust":
                row.update(info, c_reg=c_star, lam_reg=lam_reg, seconds=sec,
                           cv_scores=None if cv_scores is None else ";".join(f"{v:.5g}" for v in cv_scores))
            rows.append(row)
    return pd.DataFrame(rows)


def job(D, attack, eps, trial, rerun=False):
    path = os.path.join(OUT, f"D{D}_{attack}_eps{eps:g}_t{trial}.csv")
    if os.path.exists(path) and not rerun:
        return path, 0.0
    t0 = time.time()
    run_draw(D, attack, eps, trial).to_csv(path, index=False)
    return path, time.time() - t0


def load_results():
    import glob
    files = sorted(glob.glob(os.path.join(OUT, "*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


if __name__ == "__main__":
    from joblib import Parallel, delayed, parallel_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--D", type=int, nargs="*", default=D_GRID)
    ap.add_argument("--eps", type=float, nargs="*", default=EPS_GRID)
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--attacks", nargs="*", default=ATTACKS)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for D in args.D:
        for e in args.eps:
            for t in range(args.trials):
                jobs += [(D, "none", e, t)] if e == 0 else [(D, a, e, t) for a in args.attacks]
    jobs.sort(key=lambda j: (-j[0], j[2] != 0, j[1] not in BAND_ATTACKS))   # big D first, then eps = 0 and band (slowest)
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for path, sec in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(job)(D, a, e, t, args.rerun) for D, a, e, t in jobs):
            print(f"[{time.time() - t0:7.1f}s] {os.path.basename(path)}  ({sec:.1f}s)", flush=True)
    print(f"done: {len(jobs)} draws in {time.time() - t0:.1f}s")
