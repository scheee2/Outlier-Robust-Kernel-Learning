"""
trimmed_ridge.py - is the whitening doing the robustness work? Trimmed ridge without any whitening, on the same draws
as filter_study.py (same seeds, D = 1360, same attacks / eps / trials, same 5 folds).

The whitened pipeline converges (approximately) to a fixed point of the trimmed ridge objective
    min_beta, b  (1/2k) sum_{i in S(beta)} (phi_i^T beta + b - y_i)^2 + (lambda_reg / 2) ||beta||^2,
S(beta) = the k = ceil((1 - eps_R) m) smallest residuals; Sigma_hat + lambda_w I only preconditions the path. Here the
same objective is solved by concentration steps (as in least trimmed squares): exact ridge with an unpenalized intercept
on the kept set, re-trim by residual, repeat until the kept set stops changing (at most MAX_STEPS).

Variants (lambda_reg = clean-CV lambda_KRR, eps_R = eps + 3 sqrt(eps / m_R)):
  trimmed ridge, 5-fold, init 0      regression on the 4 folds other than k, first kept set = labels closest to their
                                     median (what the GD path sees at beta = 0); average of the 5 fits
  trimmed ridge, 5-fold, init ridge  same, first kept set from the nonrobust ridge fit
  trimmed ridge, full, init 0        one fit on all n points (no Sigma_hat is needed, so no fold is held out)
  whitened GD, lambda_w = 0.016      the no-filter pipeline from filter_study.py, recomputed (checks that the draws match)
Results: results/trimmed_ridge/<attack>_eps<eps>_t<trial>.csv
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rff_setup as rs
from rff_setup import np, pd, l2_dist
import filter_study as fs
from agnostic_eval import eps_for, sample_moments

MAX_STEPS = 50
OUT = os.path.join(HERE, "results", "trimmed_ridge")


def trimmed_ridge(Phi, y, eps_R, lam, init="zero"):
    m, D = Phi.shape
    k = int(np.ceil(m * (1 - min(eps_R, 0.45))))
    G_all, h_all, s_all, ysum = Phi.T @ Phi, Phi.T @ y, Phi.sum(0), y.sum()

    def fit(keep):
        out = np.setdiff1d(np.arange(m), keep, assume_unique=True)
        Po = Phi[out]
        G, h = G_all - Po.T @ Po, h_all - Po.T @ y[out]
        s, ys = s_all - Po.sum(0), ysum - y[out].sum()
        mu, ym = s / k, ys / k
        A = (G - k * np.outer(mu, mu)) / k + lam * np.eye(D)            # centered Gram on the kept set
        beta = np.linalg.solve(A, (h - k * mu * ym) / k)
        return beta, ym - mu @ beta

    if init == "zero":
        keep = np.argsort(np.abs(y - np.median(y)))[:k]
    else:
        A = np.cov(Phi.T, bias=True) + lam * np.eye(D)
        beta = np.linalg.solve(A, (Phi - Phi.mean(0)).T @ (y - y.mean()) / m)
        keep = np.argsort((Phi @ beta + y.mean() - Phi.mean(0) @ beta - y) ** 2)[:k]
    keep = np.sort(keep)
    for step in range(MAX_STEPS):
        beta, b0 = fit(keep)
        new = np.sort(np.argpartition((Phi @ beta + b0 - y) ** 2, k - 1)[:k])
        if np.array_equal(new, keep):
            break
        keep = new
    return beta, b0, keep, step + 1


def whitened_gd_intercept(Phi_R, y_R, Sigma_w, lam_w, eps_R, lam):
    # whitened trimmed GD (no filter) with an unpenalized intercept updated on the kept set every step,
    # features centered by their overall mean (the intercept absorbs any offset)
    m = len(Phi_R)
    ev, V = np.linalg.eigh((Sigma_w + Sigma_w.T) / 2)
    ev = np.clip(ev, 0, None); s = ev + lam_w
    R = (V / np.sqrt(s)) @ V.T
    mu = Phi_R.mean(0)
    Xw = (Phi_R - mu) @ R
    k = int(np.ceil(m * (1 - min(eps_R, 0.45))))
    w = np.zeros(Xw.shape[1]); b0 = np.median(y_R)
    for _ in range(int(min(30 + 5 * lam_w / lam, 2000))):
        r = Xw @ w + b0 - y_R
        S = np.argpartition(r**2, k - 1)[:k]
        w -= Xw[S].T @ r[S] / k + lam * (V @ ((V.T @ w) / s))
        b0 = np.mean(y_R[S] - Xw[S] @ w)
    beta = R @ w
    return beta, b0 - mu @ beta, S


def run_draw(attack, eps, trial):
    rs.D = fs.D
    rng = np.random.default_rng([rs.SEED, 41, int(1000 * eps), trial])
    rng_a = np.random.default_rng([rs.SEED, 42, int(1000 * eps), trial, fs.ATTACKS.index(attack)])
    n = rs.n
    X, y = rs.sample_xy(n, rng)
    Omega, b = rs.sample_rff(rs.d, fs.D, rs.sigma, rng)
    folds = np.array_split(rng.permutation(n), fs.K_FOLDS)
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
        Xo, yo = fs.shift_attack(X, y, idx, cand, fs.scores_chunked(cand, Omega, b, mu_pop, v[:, None]), [np.arange(n_bad)], 10.0, rng_a)
    else:
        Xo, yo, idx = rs.corrupt_inputs(X, y, eps, attack, rng_a, rs.y_bound, feat=(Omega, b, mu_pop, U[:, 0], U[:, -1]))
    is_bad = np.zeros(n, dtype=bool); is_bad[idx] = True
    Phi_o = rs.rff(Xo, Omega, b)
    f_std = np.std(rs.f_eval)
    base = dict(attack=attack, epsilon=eps, trial=trial)
    rows = []

    def add(name, beta, b0, kept_bad, steps, t0):
        p = Phi_eval @ beta + b0
        rows.append(dict(base, hypothesis=name, rel_std=l2_dist(p, rs.f_eval) / f_std, outliers_kept=kept_bad,
                         steps=steps, seconds=time.time() - t0))

    for init in ["zero", "ridge"]:
        t0 = time.time(); bs, b0s, kb, st = [], [], [], []
        for k in range(fs.K_FOLDS):
            rest = np.concatenate([folds[j] for j in range(fs.K_FOLDS) if j != k])
            beta, b0, keep, steps = trimmed_ridge(Phi_o[rest], yo[rest], eps_for(eps, len(rest)), rs.lam, init)
            bs.append(beta); b0s.append(b0); st.append(steps)
            bad_r = is_bad[rest]; kb.append(bad_r[keep].sum() / max(bad_r.sum(), 1))
        add(f"trimmed ridge, 5-fold, init {'0' if init == 'zero' else 'ridge'}", np.mean(bs, 0), np.mean(b0s), np.mean(kb), np.mean(st), t0)
    t0 = time.time()
    beta, b0, keep, steps = trimmed_ridge(Phi_o, yo, eps_for(eps, n), rs.lam, "zero")
    add("trimmed ridge, full, init 0", beta, b0, is_bad[keep].sum() / max(is_bad.sum(), 1), steps, t0)
    t0 = time.time(); bs, b0s, kb = [], [], []
    for k in range(fs.K_FOLDS):
        rest = np.concatenate([folds[j] for j in range(fs.K_FOLDS) if j != k])
        mu_k, S_k = sample_moments(Phi_o[folds[k]])
        b_, b0_, inf = fs.fit_fold(Phi_o[rest], yo[rest], mu_k, S_k, Sigma_pop, 0.016, eps_for(eps, len(rest)), "no filter",
                                   rng, len(folds[k]), is_bad[rest])
        bs.append(b_); b0s.append(b0_); kb.append(inf["outliers_kept"])
    add("whitened GD, lambda_w = 0.016", np.mean(bs, 0), np.mean(b0s), np.nanmean(kb) if is_bad.any() else np.nan, np.nan, t0)
    for lw in [0.016, 0.05]:
        t0 = time.time(); bs, b0s, kb = [], [], []
        for k in range(fs.K_FOLDS):
            rest = np.concatenate([folds[j] for j in range(fs.K_FOLDS) if j != k])
            mu_k, S_k = sample_moments(Phi_o[folds[k]])
            b_, b0_, S = whitened_gd_intercept(Phi_o[rest], yo[rest], S_k, lw, eps_for(eps, len(rest)), rs.lam)
            bs.append(b_); b0s.append(b0_); bad_r = is_bad[rest]; kb.append(bad_r[S].sum() / max(bad_r.sum(), 1))
        add(f"whitened GD + intercept, lambda_w = {lw:g}", np.mean(bs, 0), np.mean(b0s), np.mean(kb), np.nan, t0)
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
    ap.add_argument("--attacks", nargs="*", default=fs.ATTACKS)
    ap.add_argument("--eps", type=float, nargs="*", default=fs.EPS_GRID)
    ap.add_argument("--trials", type=int, default=fs.N_TRIALS)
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
