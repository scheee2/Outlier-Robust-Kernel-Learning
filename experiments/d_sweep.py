"""
d_sweep.py - number of random features D vs. robustness under the band attacks, with 5-fold overlapping
cross-fitting as the default splitting.

One job = one (D, attack, epsilon, trial) draw. Jobs run in a process pool and each writes
results/d_sweep/D<D>_<attack>_eps<eps>_t<trial>.csv, so an interrupted run resumes where it stopped.
robust_rff_d_sweep.ipynb loads the CSVs and plots.

Per draw (same data for every variant):
  clean KRR, corrupted KRR      exact KRR on the clean / contaminated sample (do not depend on D)
  oracle clean RFF              ridge on the clean sample with D features: the RFF approximation floor
  nonrobust RFF                 ridge on the contaminated sample
  single split                  decoupled pipeline on one A/B split (band_options.py "reference")
  5-fold overlap (mean)         Sigma_hat on one fold, decoupled fit on the other four, average of 5 (the default now)
The decoupled pipeline: whitening floor lambda_w = 50 lambda_KRR, penalty lambda_KRR, covariate filter C = 20 with
approximate scores, trim eps (see band_options.fit_dec). The band attack targets the top band direction of the
population covariance of the D features in use.

Usage:  python d_sweep.py [--n-jobs N] [--rerun] [--D 340 680 1360] [--eps ...] [--trials T]
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import band_options as bo
import rff_setup as rs
from band_options import np, pd, fit_dec, sample_moments, l2_dist, ridge, KernelRidge

D_GRID = [340, 680, 1360]
ATTACKS_RUN = ["band10", "band5"]
EPS_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]
N_TRIALS = 5
K_FOLDS = 5
OUT = os.path.join(HERE, "results", "d_sweep")


def run_draw(D, attack, eps, trial):
    rs.D = D                                                   # draw() reads the module-level D
    rng = np.random.default_rng([rs.SEED, 21, D, ATTACKS_RUN.index(attack), int(1000 * eps), trial])
    g = rs.draw(eps, attack, rng)
    n, lam = rs.n, rs.lam
    Phi_o, yo, A, B, Phi_eval = g["Phi_o"], g["yo"], g["A"], g["B"], g["Phi_eval"]
    fits, timing = {}, {}

    def add(name, fn):
        t0 = time.time(); fits[name] = fn(); timing[name] = time.time() - t0

    krr = KernelRidge(alpha=n * lam, kernel="rbf", gamma=1 / (2 * rs.sigma**2)).fit(g["X"], g["y"])
    krr_bad = KernelRidge(alpha=n * lam, kernel="rbf", gamma=1 / (2 * rs.sigma**2)).fit(g["Xo"], yo)
    add("oracle clean RFF", lambda: (ridge(g["Phi"], g["y"], lam), 0.0))
    add("nonrobust RFF", lambda: (ridge(Phi_o, yo, lam), 0.0))
    mu_A, Sigma_A = sample_moments(Phi_o[A])
    add("single split", lambda: fit_dec(Phi_o[B], yo[B], mu_A, Sigma_A, eps, rng)[:2])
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

    preds = {"clean KRR": krr.predict(rs.X_eval), "corrupted KRR": krr_bad.predict(rs.X_eval)}
    preds.update({k: Phi_eval @ b_ + b0_ for k, (b_, b0_) in fits.items()})
    f_std = np.std(rs.f_eval)
    naive = l2_dist(preds["corrupted KRR"], rs.f_eval)
    rows = []
    for name, p in preds.items():
        row = dict(D=D, attack=attack, epsilon=eps, trial=trial, hypothesis=name,
                   rel_std=l2_dist(p, rs.f_eval) / f_std, rel_naive=l2_dist(p, rs.f_eval) / naive,
                   seconds=timing.get(name, np.nan), lam_v=g["lam_v"])
        if name in fits:
            row["err_v"] = np.sqrt(g["lam_v"]) * abs((fits[name][0] - fits["oracle clean RFF"][0]) @ g["v"])
        rows.append(row)
    return pd.DataFrame(rows)


def job(D, attack, eps, trial, rerun=False):
    path = os.path.join(OUT, f"D{D}_{attack}_eps{eps:g}_t{trial}.csv")
    if os.path.exists(path) and not rerun:
        return path, 0.0
    t0 = time.time()
    run_draw(D, attack, eps, trial).to_csv(path, index=False)
    return path, time.time() - t0


if __name__ == "__main__":
    from joblib import Parallel, delayed, parallel_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--D", type=int, nargs="*", default=D_GRID)
    ap.add_argument("--eps", type=float, nargs="*", default=EPS_GRID)
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(D, a, e, t) for D in args.D for a in ATTACKS_RUN for e in args.eps for t in range(args.trials)]
    jobs.sort(key=lambda j: (-j[0], j[2]))          # biggest D first (longest jobs), eps = 0 early (filter runs longest)
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for path, sec in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
                delayed(job)(D, a, e, t, args.rerun) for D, a, e, t in jobs):
            print(f"[{time.time() - t0:7.1f}s] {os.path.basename(path)}  ({sec:.1f}s)", flush=True)
    print(f"done: {len(jobs)} draws in {time.time() - t0:.1f}s")
