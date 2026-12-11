"""
filter_study.py - is the covariate filter useful in the decoupled robust RFF pipeline?

For a grid of whitening floors lambda_w, compare on the same draw (5-fold overlapping cross-fitting, penalty lambda_reg =
clean-CV lambda_KRR fixed, trimming eps + 3 sqrt(eps / m_R)):
  no filter      all weights 1, trimming only
  filter, sample ref   covariate filter (C = 2, approximate scores) against R Sigma_hat_k R, tolerance t(m_R) + t(m_Sigma)
  filter, oracle ref   same against R Sigma_pop R (population covariance; an upper bound for any reference fix), tolerance t(m_R)
with t(m) = 2 sqrt(d_eff / m) + d_eff / m. For every fit the filter's starting statistic ||Cov - ref||_op is logged next
to its threshold max(C eps, tol), so one can see how close it comes to firing. band10 is aimed at the current band
[lambda_KRR, 50 lambda_KRR] for every lambda_w (not re-aimed).

One job = one (attack, epsilon, trial) at D = 1360; results/filter_study/<attack>_eps<eps>_t<trial>.csv.
Usage:  python filter_study.py [--n-jobs N] [--rerun]
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rff_setup as rs
from rff_setup import np, pd, KernelRidge, ridge, l2_dist
import algorithms.covariate_filtering as cfm
from agnostic_eval import eps_for, sample_moments, scores_chunked, shift_attack, EPS_MIN

cfm.APPROX_DEFAULT = True
D = 1360
LAM_W_GRID = [0.002, 0.005, 0.016, 0.05]
MODES = ["no filter", "filter, sample ref", "filter, oracle ref"]
ATTACKS = ["lowvar", "tail", "gross", "label_flip", "cluster", "band10"]
EPS_GRID = [0.05, 0.1, 0.2]
N_TRIALS = 3
K_FOLDS = 5
C_FILT = 2
T_MAX = 2000
OUT = os.path.join(HERE, "results", "filter_study")


def fit_fold(Phi_R, y_R, mu, Sigma_w, Sigma_ref, lam_w, eps_R, mode, rng, m_sigma, is_bad_R):
    m = len(Phi_R)
    ev, V = np.linalg.eigh((Sigma_w + Sigma_w.T) / 2)
    ev = np.clip(ev, 0, None)
    s = ev + lam_w
    R = (V / np.sqrt(s)) @ V.T
    Phi_c = Phi_R - mu
    Xw = Phi_c @ R
    S_ref = Sigma_w if mode != "filter, oracle ref" else Sigma_ref
    ref = R @ S_ref @ R
    evr = np.clip(np.linalg.eigvalsh(ref), 0, None)
    d_eff = evr.sum()
    t = lambda mm: 2 * np.sqrt(d_eff / mm) + d_eff / mm
    tol = t(m) + (t(m_sigma) if mode == "filter, sample ref" else 0.0)
    eps_f = max(eps_R, EPS_MIN)
    thr = max(C_FILT * eps_f, tol)
    Xc = Xw - Xw.mean(0)
    stat = np.abs(np.linalg.eigvalsh(Xc.T @ Xc / m - ref))[[0, -1]].max()
    if mode == "no filter":
        omega = np.ones(m)
    else:
        omega = np.asarray(cfm.covariate_filtering(Xw, eps_f, C=C_FILT, ref=ref, tol=tol, approx=True,
                                                   rng=rng)).ravel() * m
    lam = rs.lam
    k = int(np.ceil(m * (1 - min(eps_R, 0.45))))
    yc = y_R - np.median(y_R)
    w = np.zeros(Xw.shape[1])
    for _ in range(int(min(30 + 5 * lam_w / lam, T_MAX))):
        r = Xw @ w - yc
        S = np.argpartition(r**2, k - 1)[:k]
        w -= Xw[S].T @ (omega[S] * r[S]) / k + lam * (V @ ((V.T @ w) / s))
    beta = R @ w
    r = y_R - Phi_c @ beta
    keep = np.argsort(np.abs(r - np.median(r)))[:k]
    info = dict(stat=stat, thr=thr, fired=float(np.any(np.abs(omega - 1) > 1e-9)),
                w_clean=omega[~is_bad_R].mean(), w_bad=omega[is_bad_R].mean() if is_bad_R.any() else np.nan,
                outliers_kept=is_bad_R[S].sum() / is_bad_R.sum() if is_bad_R.any() else np.nan)
    return beta, r[keep].mean() - mu @ beta, info


def run_draw(attack, eps, trial):
    rs.D = D
    rng = np.random.default_rng([rs.SEED, 41, int(1000 * eps), trial])
    rng_a = np.random.default_rng([rs.SEED, 42, int(1000 * eps), trial, ATTACKS.index(attack)])
    n = rs.n
    X, y = rs.sample_xy(n, rng)
    Omega, b = rs.sample_rff(rs.d, D, rs.sigma, rng)
    folds = np.array_split(rng.permutation(n), K_FOLDS)
    Phi_eval = rs.rff(rs.X_eval, Omega, b)
    mu_pop = Phi_eval.mean(0)
    Sigma_pop = (Phi_eval - mu_pop).T @ (Phi_eval - mu_pop) / len(Phi_eval)
    ev, U = np.linalg.eigh(Sigma_pop)
    n_bad = int(np.floor(eps * n))
    if attack == "band10":
        idx = rng_a.choice(n, n_bad, replace=False)
        band = np.flatnonzero((ev >= rs.lam) & (ev <= 50 * rs.lam))
        v = U[:, band[-1]]
        cand = rs.sample_x(20 * n, rng_a)
        Xo, yo = shift_attack(X, y, idx, cand, scores_chunked(cand, Omega, b, mu_pop, v[:, None]), [np.arange(n_bad)], 10.0, rng_a)
    else:
        Xo, yo, idx = rs.corrupt_inputs(X, y, eps, attack, rng_a, rs.y_bound, feat=(Omega, b, mu_pop, U[:, 0], U[:, -1]))
    is_bad = np.zeros(n, dtype=bool); is_bad[idx] = True
    Phi, Phi_o = rs.rff(X, Omega, b), rs.rff(Xo, Omega, b)
    kr = lambda Xf, yf: KernelRidge(alpha=n * rs.lam, kernel="rbf", gamma=1 / (2 * rs.sigma**2)).fit(Xf, yf).predict(rs.X_eval)
    f_std = np.std(rs.f_eval)
    rows = []
    base = dict(attack=attack, epsilon=eps, trial=trial)
    for h, p in [("corrupted KRR", kr(Xo, yo)), ("oracle clean RFF", Phi_eval @ ridge(Phi, y, rs.lam)),
                 ("nonrobust RFF", Phi_eval @ ridge(Phi_o, yo, rs.lam))]:
        rows.append(dict(base, hypothesis=h, rel_std=l2_dist(p, rs.f_eval) / f_std))
    for lam_w in LAM_W_GRID:
        for mode in MODES:
            t0 = time.time()
            bs, b0s, infos = [], [], []
            for k in range(K_FOLDS):
                rest = np.concatenate([folds[j] for j in range(K_FOLDS) if j != k])
                mu_k, S_k = sample_moments(Phi_o[folds[k]])
                b_, b0_, inf = fit_fold(Phi_o[rest], yo[rest], mu_k, S_k, Sigma_pop, lam_w, eps_for(eps, len(rest)), mode,
                                        rng, len(folds[k]), is_bad[rest])
                bs.append(b_); b0s.append(b0_); infos.append(inf)
            p = Phi_eval @ np.mean(bs, 0) + np.mean(b0s)
            rows.append(dict(base, hypothesis=mode, lam_w=lam_w, rel_std=l2_dist(p, rs.f_eval) / f_std,
                             seconds=time.time() - t0, **pd.DataFrame(infos).mean().to_dict()))
    return pd.DataFrame(rows)


def job(attack, eps, trial, rerun=False):
    path = os.path.join(OUT, f"{attack}_eps{eps:g}_t{trial}.csv")
    if os.path.exists(path) and not rerun:
        return path, 0.0
    t0 = time.time()
    run_draw(attack, eps, trial).to_csv(path, index=False)
    return path, time.time() - t0


if __name__ == "__main__":
    from joblib import Parallel, delayed, parallel_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--attacks", nargs="*", default=ATTACKS)
    ap.add_argument("--eps", type=float, nargs="*", default=EPS_GRID)
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(a, e, t) for a in args.attacks for e in args.eps for t in range(args.trials)]
    jobs.sort(key=lambda j: -j[1])
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for path, sec in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(job)(a, e, t, args.rerun) for a, e, t in jobs):
            print(f"[{time.time() - t0:7.1f}s] {os.path.basename(path)}  ({sec:.1f}s)", flush=True)
    print(f"done: {len(jobs)} draws in {time.time() - t0:.1f}s")
