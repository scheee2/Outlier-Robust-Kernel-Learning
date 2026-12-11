"""
make_figures.py - build every figure and table in paper/paper.tex from the cached results in experiments/results/.

    python paper/make_figures.py          (from the repo root, or from paper/)

Outputs (all overwritten):
    paper/figures/rff_spectrum.pdf     Figure 1: eigenvalues of Sigma = Cov(phi(X)) (exact, no Monte Carlo)
    paper/figures/worst_case.pdf       Figure 2: worst case over the held-out attacks vs epsilon
    paper/tables/*.tex                 Tables 1-2, as LaTeX fragments \\input by paper.tex

Runs in well under a minute on a laptop. Only numpy, pandas and matplotlib are needed. To regenerate the CSVs
themselves, see the README (experiments/agnostic_eval.py, filter_study.py, trimmed_ridge.py, d_sweep.py).
"""
import os
from math import comb

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, os.pardir, "experiments", "results")
FIG = os.path.join(HERE, "figures")
TAB = os.path.join(HERE, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

# Categorical slots in fixed order (validated default palette); text stays in neutral inks.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID = "#26302c", "#6b6b6b", "#e1e0d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "lines.linewidth": 1.6,
    "lines.markersize": 4.5, "legend.frameon": False, "pdf.fonttype": 42,
})

TUNING = ["label_flip", "gross", "lowvar", "band5"]
HELDOUT = ["tail", "cluster", "band10", "band-spread", "random-shift"]


# ---------------------------------------------------------------------------------------------------------------
# Figure 1: spectrum of the RFF covariance (setup of experiments/rff_setup.py: X ~ N(0, I_10), sigma = 2 sqrt(2))
# ---------------------------------------------------------------------------------------------------------------
def rff_cov(Omega, b):
    """Population Cov(phi(X)) for X ~ N(0, I), in closed form."""
    D = len(b)
    sq = np.sum(Omega**2, 1)
    G = Omega @ Omega.T
    minus = np.exp(-(sq[:, None] + sq[None, :] - 2 * G) / 2)
    plus = np.exp(-(sq[:, None] + sq[None, :] + 2 * G) / 2)
    second = 0.5 * (np.cos(b[:, None] - b[None, :]) * minus + np.cos(b[:, None] + b[None, :]) * plus)
    mu = np.cos(b) * np.exp(-sq / 2)
    return (2.0 / D) * (second - np.outer(mu, mu))


def figure_spectrum(D=1360, d=10, eps=0.1, lam_krr=0.0147 / np.sqrt(2000), seed=0):
    sigma = 2.0 * np.sqrt(d / 5)
    rng = np.random.default_rng(seed)
    Omega = rng.normal(0.0, 1.0 / sigma, size=(D, d))
    b = rng.uniform(0.0, 2 * np.pi, size=D)
    ev = np.maximum(np.linalg.eigvalsh(rff_cov(Omega, b))[::-1], 1e-300)
    lam_w = 50 * lam_krr
    thr = eps * ev[0]
    stats = dict(D=D, lam_max=ev[0], lam_min=ev[-1], frac_below_eps=np.mean(ev < thr),
                 n_band=int(np.sum((ev >= lam_krr) & (ev <= lam_w))), frac_below_lamw=np.mean(ev < lam_w))

    fig, ax = plt.subplots(figsize=(5.5, 1.9))
    j = np.arange(1, D + 1)
    ymin = 10 ** np.floor(np.log10(ev[-1]))
    ax.axhspan(lam_krr, lam_w, color=YELLOW, alpha=0.18, lw=0, zorder=0)
    ax.plot(j, ev, color=BLUE, zorder=3)
    for y, ls, lab in [(thr, "--", r"$\varepsilon\|\Sigma\|_2$, $\varepsilon=0.1$"),
                       (lam_w, ":", r"$\lambda_w = 50\lambda_{\rm KRR}$"),
                       (lam_krr, "-.", r"$\lambda_{\rm KRR}$")]:
        ax.axhline(y, color=INK2, lw=0.9, ls=ls, zorder=2)
        ax.text(D * 1.01, y, lab, va="center", ha="left", fontsize=7.5, color=INK)
    ax.text(D * 0.6, np.sqrt(lam_krr * thr), r"blind band $[\lambda_{\rm KRR}, \lambda_w]$", ha="center", va="center",
            fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_xlim(0, D)
    ax.set_ylim(ymin, 1.0)
    ax.set_xlabel(rf"index $j$ ($D={D}$ features)")
    ax.set_ylabel(r"$\lambda_j(\Sigma)$")
    fig.subplots_adjust(left=0.1, right=0.78, bottom=0.25, top=0.95)
    fig.savefig(os.path.join(FIG, "rff_spectrum.pdf"))
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------------------------------------------
# Figure 2 + Table 1: attack-agnostic evaluation (experiments/agnostic_eval.py)
# ---------------------------------------------------------------------------------------------------------------
def load_agnostic():
    raw = pd.read_csv(os.path.join(RES, "agnostic_all.csv"))
    none = raw[raw.attack == "none"]  # eps = 0 is attack-free; it is every attack's eps = 0 point
    df = pd.concat([raw[raw.attack != "none"]] + [none.assign(attack=a) for a in TUNING + HELDOUT],
                   ignore_index=True)
    return df.groupby(["D", "config", "hypothesis", "attack", "epsilon"]).rel_std.agg(["mean", "std"])


def worst(m, hyp, attacks, D, cfg):
    s = m.loc[(D, cfg, hyp), "mean"]
    s = s[s.index.get_level_values(0).isin(attacks)]
    return s.groupby(level=1).max()


def choose_kappa(m):
    """Selection rule fixed in advance: smallest worst-case tuning error, averaged over eps > 0 and over D."""
    score = {}
    for cfg in ["kappa=0.1", "kappa=0.3", "kappa=1"]:
        score[cfg] = np.mean([worst(m, "robust", TUNING, D, cfg).loc[lambda s: s.index > 0].mean()
                              for D in (340, 1360)])
    return min(score, key=score.get), score


def figure_worst_case(m, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
    series = [("robust", cfg, GREEN, "o", "-", "robust pipeline (ours)"),
              ("robust", "current", AQUA, "s", "--", "robust, hand-tuned constants"),
              ("corrupted KRR", cfg, ORANGE, "X", "-.", "KRR on corrupted data"),
              ("nonrobust RFF", cfg, MAGENTA, "v", "-", "RFF ridge on corrupted data"),
              ("oracle clean RFF", cfg, BLUE, "D", ":", "RFF ridge on clean data (oracle)")]
    for ax, D in zip(axes, (340, 1360)):
        for hyp, c, col, mk, ls, lab in series:
            w = worst(m, hyp, HELDOUT, D, c)
            ax.plot(w.index, w.values, color=col, marker=mk, ls=ls, label=lab)
        ax.set_title(rf"$D={D}$", fontsize=9)
        ax.set_xlabel(r"corruption fraction $\varepsilon$")
    axes[0].set_ylabel(r"worst-case $\|\widehat f-f_\star\|_{L^2}/\mathrm{sd}(f_\star)$", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=7)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.2, top=0.74, wspace=0.08)
    fig.savefig(os.path.join(FIG, "worst_case.pdf"))
    plt.close(fig)


def table_attacks(m, cfg, D=1360, eps_list=(0.1, 0.2)):
    rows = [("robust", cfg, "Robust (ours)"), ("corrupted KRR", cfg, "KRR, corrupted"),
            ("nonrobust RFF", cfg, "RFF ridge, corrupted"), ("oracle clean RFF", cfg, "RFF ridge, clean")]
    names = {"label_flip": "flip", "gross": "gross", "lowvar": "lowvar", "band5": "band5", "tail": "tail",
             "cluster": "cluster", "band10": "band10", "band-spread": "spread", "random-shift": "shift"}
    atk = TUNING + HELDOUT
    lines = [r"\begin{tabular}{ll" + "c" * len(atk) + "}", r"\toprule",
             r" & & \multicolumn{4}{c}{tuning attacks} & \multicolumn{5}{c}{held-out attacks}\\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-11}",
             r"$\varepsilon$ & estimator & " + " & ".join(names[a] for a in atk) + r"\\", r"\midrule"]
    for e in eps_list:
        vals = {lab: [m.loc[(D, c, hyp, a, e), "mean"] for a in atk] for hyp, c, lab in rows}
        best = [min(vals[lab][k] for _, _, lab in rows[:3]) for k in range(len(atk))]
        for i, (_, _, lab) in enumerate(rows):
            cells = []
            for k, v in enumerate(vals[lab]):
                s = f"{v:.2f}" if v < 10 else f"{v:.0f}"
                cells.append(rf"\textbf{{{s}}}" if i < 3 and v == best[k] else s)
            lines.append((f"{e:g}" if i == 0 else "") + f" & {lab} & " + " & ".join(cells) + r"\\")
        if e != eps_list[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "attacks.tex"), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Table 2: ablations at D = 1360 (filter_study.py, trimmed_ridge.py, d_sweep.py)
# ---------------------------------------------------------------------------------------------------------------
def table_ablation():
    fs = pd.read_csv(os.path.join(RES, "filter_study_all.csv"))
    tr = pd.read_csv(os.path.join(RES, "trimmed_ridge_all.csv"))
    ds = pd.read_csv(os.path.join(RES, "d_sweep_all.csv"))
    atk = ["label_flip", "cluster", "lowvar", "band10"]
    eps = [0.1, 0.2]
    lam_w = 0.016
    f = fs[np.isclose(fs.lam_w, lam_w) | fs.lam_w.isna()].groupby(["hypothesis", "attack", "epsilon"]).rel_std.mean()
    t = tr.groupby(["hypothesis", "attack", "epsilon"]).rel_std.mean()
    rows = [
        ("Whitened GD + filter (sample reference)", f, "filter, sample ref"),
        ("Whitened GD + filter (oracle reference)", f, "filter, oracle ref"),
        ("Whitened GD, no filter", f, "no filter"),
        ("Trimmed ridge, no whitening, init 0", t, "trimmed ridge, 5-fold, init 0"),
        ("Trimmed ridge, no whitening, init ridge", t, "trimmed ridge, 5-fold, init ridge"),
        ("RFF ridge on clean data (oracle)", f, "oracle clean RFF"),
        ("KRR on corrupted data", f, "corrupted KRR"),
    ]
    names = {"label_flip": "flip", "cluster": "cluster", "lowvar": "lowvar", "band10": "band10"}
    lines = [r"\begin{tabular}{l" + "c" * (len(atk) * len(eps)) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{len(atk)}}}{{c}}{{$\varepsilon={e:g}$}}" for e in eps) + r"\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             "variant & " + " & ".join(names[a] for _ in eps for a in atk) + r"\\", r"\midrule"]
    for lab, src, hyp in rows:
        cells = []
        for e in eps:
            for a in atk:
                v = src.get((hyp, a, e), np.nan)
                cells.append("--" if np.isnan(v) else (f"{v:.2f}" if v < 10 else f"{v:.0f}"))
        lines.append(f"{lab} & " + " & ".join(cells) + r"\\")
        if hyp == "trimmed ridge, 5-fold, init ridge":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "ablation.tex"), "w").write("\n".join(lines) + "\n")

    # single split vs 5-fold cross-fitting, and D (quoted in the text)
    d = ds.groupby(["hypothesis", "attack", "epsilon", "D"]).rel_std.mean()
    print("\nD sweep (band10 / band5, eps = 0 and 0.1):")
    print(d.unstack("D").loc[(slice(None), slice(None), [0.0, 0.1]), :].round(3).to_string())


if __name__ == "__main__":
    st = figure_spectrum()
    print("Figure 1:", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in st.items()})
    m = load_agnostic()
    cfg, score = choose_kappa(m)
    print("kappa selection (worst-case tuning error):", {k: round(v, 4) for k, v in score.items()}, "->", cfg)
    figure_worst_case(m, cfg)
    for D in (340, 1360):
        print(f"\nworst case over held-out attacks, D = {D}:")
        print(pd.DataFrame({h: worst(m, h, HELDOUT, D, cfg) for h in
                            ["robust", "corrupted KRR", "nonrobust RFF", "oracle clean RFF", "clean KRR"]}).T.round(3))
    table_attacks(m, cfg)
    table_ablation()
    print("\nwrote", FIG, "and", TAB)
