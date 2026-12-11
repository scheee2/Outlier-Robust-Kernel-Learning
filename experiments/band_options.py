"""
band_options.py - band-attack comparison of filter, trimming and sample-splitting options for the decoupled
robust RFF pipeline (whiten with Sigma_hat + lambda_w I, lambda_w = 50 lambda_KRR; trimmed GD with penalty lambda_KRR).

One job = one (attack, epsilon, trial) draw; every variant runs on the same draw, so comparisons are paired.
Jobs run in a process pool and each writes results/band_options/<attack>_eps<eps>_t<trial>.csv, so an
interrupted run resumes where it stopped. robust_rff_band_options.ipynb loads the CSVs and plots.

Variants (all with the approximate covariate-filtering scores):
  reference          single split A/B, filter constant C = 20, reference S^{-1/2} Sigma_A S^{-1/2}, trim eps
  filter C=c, ref=r  c in C_GRID, r in {sample (Sigma_A), trimmed (Sigma_A after dropping the 2 eps fraction of A with
                     the largest whitened norm), oracle (population Sigma; upper bound for any reference fix)}
  trim x m           trim m * eps instead of eps (reference filter)
  5-fold overlap     for k = 1..5: Sigma_hat on fold k, regress on the other 4 folds; average the 5 fits
  5-fold disjoint GM 5 disjoint folds, each split in half (Sigma_hat half, regression half); geometric median of the 5
                     coefficient vectors in the norm ||.||_{Sigma_pool + lambda_w I} (Sigma_pool: sample covariance of
                     all points), median of the intercepts
  5 halvings (GM/mean) baseline: 5 independent random A/B halvings of the full sample, each a reference fit
                     (Sigma_hat on 1000 points, regression on the other 1000); geometric median (same norm) and mean of
                     the 5 fits. Written to separate *_halvings.csv files (python band_options.py --halvings).
plus clean KRR, corrupted KRR, oracle clean RFF, nonrobust RFF and the current pipeline (sample Sigma, early stopping).

Usage:  python band_options.py [--n-jobs N] [--rerun] [--only ATTACK] [--halvings]
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rff_setup import *                                   # noqa: F401,F403 (data, f*, RFF, attacks, lam, draw, ...)
import algorithms.covariate_filtering as cfm
from algorithms.itgd_ridge import itgd_ridge, _sym_power

cfm.APPROX_DEFAULT = True
RATIO = 50
LAM_W_DEC = RATIO * lam
C_REF = 20
ATTACKS_RUN = ["band10", "band5"]
EPS_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]
N_TRIALS = 5
C_GRID = [1, 2, 5]
REFS = ["sample", "trimmed", "oracle"]
TRIM_MULTS = [1.5, 2.0]
K_FOLDS = 5
OUT = os.path.join(HERE, "results", "band_options")


def eps_for(epsilon, m):
    # corruption level assumed on a regression set of size m: hypergeometric slack + floor
    return max(epsilon + 3 * np.sqrt(epsilon / m), EPS_ITGD_MIN)


def sample_moments(Phi):
    mu = Phi.mean(0)
    return mu, (Phi - mu).T @ (Phi - mu) / len(Phi)


def trimmed_cov(Phi, mu, Sigma, epsilon):
    # drop the 2 eps fraction with the largest whitened norm ||(Sigma + lambda_w I)^{-1/2} (phi - mu)||, recompute
    R = _sym_power(Sigma + LAM_W_DEC * np.eye(len(Sigma)), -0.5)
    z = np.sum(((Phi - mu) @ R) ** 2, axis=1)
    keep = np.argsort(z)[: int(np.ceil(len(Phi) * (1 - min(2 * epsilon, 0.5))))]
    return sample_moments(Phi[keep])[1]


def fit_dec(Phi_R, y_R, mu, Sigma_w, epsilon, rng, C=C_REF, Sigma_ref=None, trim_mult=1.0):
    # decoupled fit on regression set (Phi_R, y_R): whiten with Sigma_w + lambda_w I, filter against Sigma_ref
    # (default Sigma_w), trimmed GD with penalty lambda_KRR, trimming trim_mult * eps
    eps_R = eps_for(epsilon, len(y_R))
    Phi_c = Phi_R - mu
    ev = np.clip(np.linalg.eigvalsh(Sigma_w), 0, None)
    d_eff = np.sum(ev / (ev + LAM_W_DEC))
    tol = 2 * np.sqrt(d_eff / len(y_R)) + d_eff / len(y_R)
    beta, info = itgd_ridge(Phi_c, y_R - np.median(y_R), Sigma_w, eps_R, lam=lam, lam_w=LAM_W_DEC, eta=1.0,
                            T=30 + 5 * RATIO, C=C, filter_ref=True if Sigma_ref is None else Sigma_ref,
                            filter_tol=tol, filter_approx=True, rng=rng, trim_eps=min(trim_mult * eps_R, 0.45))
    r = y_R - Phi_c @ beta
    keep = np.argsort(np.abs(r - np.median(r)))[: int(np.ceil(len(r) * (1 - min(trim_mult * eps_R, 0.45))))]
    return beta, r[keep].mean() - mu @ beta, info


def weiszfeld(Z, iters=200, tol=1e-10):
    g = Z.mean(0)
    for _ in range(iters):
        w = 1 / np.maximum(np.linalg.norm(Z - g, axis=1), 1e-12)
        g_new = (w[:, None] * Z).sum(0) / w.sum()
        if np.linalg.norm(g_new - g) <= tol * max(1.0, np.linalg.norm(g)):
            return g_new
        g = g_new
    return g


def run_draw(attack, eps, trial):
    rng = np.random.default_rng([SEED, ATTACKS_RUN.index(attack), int(1000 * eps), trial])
    g = draw(eps, attack, rng)
    Phi_o, yo, A, B, Phi_eval = g["Phi_o"], g["yo"], g["A"], g["B"], g["Phi_eval"]
    bad = g["is_bad"]
    mu_A, Sigma_A = sample_moments(Phi_o[A])
    fits, infos, timing = {}, {}, {}

    def add(name, fn):
        t0 = time.time()
        out = fn()
        timing[name] = time.time() - t0
        fits[name] = out[:2]
        if len(out) > 2 and out[2] is not None:
            infos[name] = out[2]

    krr = KernelRidge(alpha=n * lam, kernel="rbf", gamma=1 / (2 * sigma**2)).fit(g["X"], g["y"])
    krr_bad = KernelRidge(alpha=n * lam, kernel="rbf", gamma=1 / (2 * sigma**2)).fit(g["Xo"], yo)
    add("oracle clean RFF", lambda: (ridge(g["Phi"], g["y"], lam), 0.0))
    add("nonrobust RFF", lambda: (ridge(Phi_o, yo, lam), 0.0))
    add("current pipeline (sample Σ)", lambda: fit_current(Phi_o[B], yo[B], mu_A, Sigma_A, eps)[0])
    add("reference", lambda: fit_dec(Phi_o[B], yo[B], mu_A, Sigma_A, eps, rng))

    # options 1 + 2: filter constant x filter reference
    refs = {"sample": None, "trimmed": trimmed_cov(Phi_o[A], mu_A, Sigma_A, eps), "oracle": g["Sigma_pop"]}
    for c in C_GRID:
        for rname, Sref in refs.items():
            add(f"filter C={c}, ref={rname}", lambda c=c, Sref=Sref: fit_dec(Phi_o[B], yo[B], mu_A, Sigma_A, eps, rng,
                                                                         C=c, Sigma_ref=Sref))
    # option 3: trim more
    for m in TRIM_MULTS:
        add(f"trim x{m:g}", lambda m=m: fit_dec(Phi_o[B], yo[B], mu_A, Sigma_A, eps, rng, trim_mult=m))

    # option 6: 5-fold overlapping, Sigma on one fold, regress on the other four, average
    folds = np.array_split(rng.permutation(n), K_FOLDS)
    def overlap():
        bs, b0s = [], []
        for k in range(K_FOLDS):
            rest = np.concatenate([folds[j] for j in range(K_FOLDS) if j != k])
            mu_k, S_k = sample_moments(Phi_o[folds[k]])
            b_, b0_, _ = fit_dec(Phi_o[rest], yo[rest], mu_k, S_k, eps, rng)
            bs.append(b_); b0s.append(b0_)
        return np.mean(bs, 0), float(np.mean(b0s))
    add("5-fold overlap (mean)", overlap)

    # option 8: 5 disjoint folds, each split in half, geometric median in ||.||_{Sigma_pool + lambda_w I}
    folds8 = np.array_split(rng.permutation(n), K_FOLDS)
    def disjoint():
        bs, b0s = [], []
        for f in folds8:
            h = len(f) // 2
            mu_k, S_k = sample_moments(Phi_o[f[:h]])
            b_, b0_, _ = fit_dec(Phi_o[f[h:]], yo[f[h:]], mu_k, S_k, eps, rng)
            bs.append(b_); b0s.append(b0_)
        _, S_pool = sample_moments(Phi_o)
        M_half = _sym_power(S_pool + LAM_W_DEC * np.eye(D), 0.5)
        Minv_half = _sym_power(S_pool + LAM_W_DEC * np.eye(D), -0.5)
        z = weiszfeld(np.array(bs) @ M_half)
        return z @ Minv_half, float(np.median(b0s))
    add("5-fold disjoint (GM)", disjoint)

    preds = {"clean KRR": krr.predict(X_eval), "corrupted KRR": krr_bad.predict(X_eval)}
    preds.update({k: Phi_eval @ b_ + b0_ for k, (b_, b0_) in fits.items()})
    f_std = np.std(f_eval)
    naive = l2_dist(preds["corrupted KRR"], f_eval)
    bad_B = bad[B]
    rows = []
    for name, p in preds.items():
        row = dict(attack=attack, epsilon=eps, trial=trial, hypothesis=name, rel_std=l2_dist(p, f_eval) / f_std,
                   rel_naive=l2_dist(p, f_eval) / naive, seconds=timing.get(name, np.nan))
        if name in fits:
            row["err_v"] = np.sqrt(g["lam_v"]) * abs((fits[name][0] - fits["oracle clean RFF"][0]) @ g["v"])
        if name in infos:
            om = infos[name]["omega"]
            row.update(w_clean=om[~bad_B].mean(), w_bad=om[bad_B].mean() if bad_B.any() else np.nan,
                       outliers_kept=bad_B[infos[name]["kept"]].sum() / bad_B.sum() if bad_B.any() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def run_halvings(attack, eps, trial, n_halvings=5):
    # same draw as run_draw (same seed, draw() is called first), then 5 independent random halvings
    rng = np.random.default_rng([SEED, ATTACKS_RUN.index(attack), int(1000 * eps), trial])
    g = draw(eps, attack, rng)
    Phi_o, yo, Phi_eval = g["Phi_o"], g["yo"], g["Phi_eval"]
    rng_h = np.random.default_rng([SEED, 11, ATTACKS_RUN.index(attack), int(1000 * eps), trial])
    t0 = time.time()
    bs, b0s = [], []
    for _ in range(n_halvings):
        perm = rng_h.permutation(n)
        A_h, B_h = perm[: n // 2], perm[n // 2:]
        mu_h, S_h = sample_moments(Phi_o[A_h])
        b_, b0_, _ = fit_dec(Phi_o[B_h], yo[B_h], mu_h, S_h, eps, rng_h)
        bs.append(b_); b0s.append(b0_)
    _, S_pool = sample_moments(Phi_o)
    M_half = _sym_power(S_pool + LAM_W_DEC * np.eye(D), 0.5)
    Minv_half = _sym_power(S_pool + LAM_W_DEC * np.eye(D), -0.5)
    fits = {"5 halvings (GM)": (weiszfeld(np.array(bs) @ M_half) @ Minv_half, float(np.median(b0s))),
            "5 halvings (mean)": (np.mean(bs, 0), float(np.mean(b0s)))}
    sec = time.time() - t0
    krr_bad = KernelRidge(alpha=n * lam, kernel="rbf", gamma=1 / (2 * sigma**2)).fit(g["Xo"], yo)
    naive = l2_dist(krr_bad.predict(X_eval), f_eval)
    beta_orc = ridge(g["Phi"], g["y"], lam)
    rows = []
    for name, (b_, b0_) in fits.items():
        p = Phi_eval @ b_ + b0_
        rows.append(dict(attack=attack, epsilon=eps, trial=trial, hypothesis=name, rel_std=l2_dist(p, f_eval) / np.std(f_eval),
                         rel_naive=l2_dist(p, f_eval) / naive, seconds=sec,
                         err_v=np.sqrt(g["lam_v"]) * abs((b_ - beta_orc) @ g["v"])))
    return pd.DataFrame(rows)


def job(attack, eps, trial, rerun=False, halvings=False):
    path = os.path.join(OUT, f"{attack}_eps{eps:g}_t{trial}{'_halvings' if halvings else ''}.csv")
    if os.path.exists(path) and not rerun:
        return path, 0.0
    t0 = time.time()
    df = run_halvings(attack, eps, trial) if halvings else run_draw(attack, eps, trial)
    df.to_csv(path, index=False)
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
    ap.add_argument("--only", default=None, help="run a single attack")
    ap.add_argument("--eps", type=float, nargs="*", default=None, help="subset of epsilon values")
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--halvings", action="store_true", help="run the 5-random-halvings baseline instead")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    attacks = [args.only] if args.only else ATTACKS_RUN
    eps_list = args.eps if args.eps is not None else EPS_GRID
    jobs = [(a, e, t) for a in attacks for e in eps_list for t in range(args.trials)]
    # larger epsilon first: those draws make the filter work hardest, so the pool finishes evenly
    jobs.sort(key=lambda j: -j[1])
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for path, sec in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(job)(a, e, t, args.rerun, args.halvings) for a, e, t in jobs):
            print(f"[{time.time() - t0:7.1f}s] {os.path.basename(path)}  ({sec:.1f}s)", flush=True)
    print(f"done: {len(jobs)} draws in {time.time() - t0:.1f}s")
