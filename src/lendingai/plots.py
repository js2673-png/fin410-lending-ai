"""All figures, drawn with one consistent matplotlib style."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import config as C  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
MODEL_COLORS = {"grade_only": "#8a8a8a", "logistic": "#257de0", "random_forest": "#f47230"}
MODEL_LABELS = {"grade_only": "Grade only (LendingClub's grade)", "logistic": "Logistic regression",
                "random_forest": "Random forest"}
KIND_COLORS = {"Benchmark": "#8a8a8a", "Rule": "#f47230", "Model": "#257de0"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110,
    "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.axisbelow": True,
})
USD = matplotlib.ticker.FuncFormatter(lambda v, _: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}")


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def default_by_grade(df, path):
    g = df.groupby("grade").agg(rate=("default", "mean"), n=("default", "size"), rate_int=("int_rate", "mean"))
    fig, ax = plt.subplots(figsize=(8.6, 4))
    x = np.arange(len(g))
    ax.bar(x, g["rate"], color="#257de0", width=0.6)
    for xi, r in zip(x, g["rate"]):
        ax.text(xi, r + 0.006, f"{r:.0%}", ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, [f"{gr}\n{n:,} loans\n{ir:.0%} rate" for gr, n, ir in zip(g.index, g["n"], g["rate_int"])],
                  fontsize=8)
    ax.set_ylim(0, g["rate"].max() * 1.18)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of loans charged off")
    ax.set_title("Default rate rises steadily with LendingClub grade (36-month loans, 2007–2014)")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def default_by_vintage(df, path):
    q = df.groupby(df["issue_d"].dt.to_period("Q")).agg(rate=("default", "mean"), n=("default", "size"))
    q = q[q["n"] >= 200]
    x = q.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    t_end, v_end = pd.Timestamp(C.TRAIN_END), pd.Timestamp(C.VALID_END)
    ax.axvspan(t_end, v_end, color="#f2a600", alpha=0.10, lw=0)
    ax.axvspan(v_end, x.max() + pd.Timedelta(days=80), color="#257de0", alpha=0.08, lw=0)
    ax.plot(x, q["rate"], color=TEXT, lw=2, marker="o", ms=4)
    ymax = q["rate"].max() * 1.15
    ax.text(x.min(), ymax * 0.97, "TRAIN", color=MUTED, fontsize=8, va="top")
    ax.text(t_end + pd.Timedelta(days=15), ymax * 0.97, "VALID", color=MUTED, fontsize=8, va="top")
    ax.text(v_end + pd.Timedelta(days=15), ymax * 0.97, "TEST", color=MUTED, fontsize=8, va="top")
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.04))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Default rate")
    ax.set_title("Default rate by issue quarter, with the chronological split (quarters with ≥200 loans)")
    _save(fig, path)


def roc_curves(y_test, probs, metrics, path):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, ls="--")
    for name in ["grade_only", "logistic", "random_forest"]:
        fpr, tpr, _ = roc_curve(y_test, probs[name]["test"])
        auc = metrics.set_index("model").loc[name, "test_auc"]
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], lw=2, label=f"{MODEL_LABELS[name]}  AUC {auc:.3f}")
    ax.set_xlabel("False positive rate (good loans flagged)")
    ax.set_ylabel("True positive rate (defaults caught)")
    ax.set_title("ROC curves, test loans (Jan–Sep 2014)")
    ax.legend(loc="lower right", fontsize=8.5)
    _save(fig, path)


def calibration(calib, path):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    lim = max(max(c["predicted"].max(), c["actual"].max()) for c in calib.values()) * 1.08
    ax.plot([0, lim], [0, lim], color=GRID, lw=1.5, ls="--", label="Perfect calibration")
    for name in ["grade_only", "logistic", "random_forest"]:
        c = calib[name]
        ax.plot(c["predicted"], c["actual"], color=MODEL_COLORS[name], lw=2, marker="o", ms=5,
                label=MODEL_LABELS[name])
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("Predicted default rate (decile average)")
    ax.set_ylabel("Actual default rate")
    ax.set_title("Calibration on test loans")
    ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, path)


def _kind(name):
    return name.split(":")[0]


def strategy_profit(summary, path):
    s = summary.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(s))
    colors = [KIND_COLORS[_kind(n)] for n in s["strategy"]]
    ax.barh(y, s["actual_profit_$"], color=colors, height=0.6)
    err = np.vstack([s["actual_profit_$"] - s["roi_ci_low"] * 1e5, s["roi_ci_high"] * 1e5 - s["actual_profit_$"]])
    ax.errorbar(s["actual_profit_$"], y, xerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    exp = ax.scatter(s["expected_profit_$"], y, marker="D", s=34, color="white", edgecolor=TEXT, zorder=3)
    for yi, v, ad in zip(y, s["actual_profit_$"], s["actual_default_rate"]):
        ax.text(300, yi, f"${v:,.0f}   ·   {ad:.1%} defaulted", va="center", fontsize=8.5, color="white",
                fontweight="bold")
    ax.set_yticks(y, s["strategy"])
    ax.axvline(0, color=MUTED, lw=1)
    ax.xaxis.set_major_formatter(USD)
    ax.set_xlabel("Actual profit per $100,000 invested, over the life of the loans (bars; whiskers = 95% bootstrap CI)")
    ax.set_title("What each strategy actually earned on the 2014 test loans")
    handles = [matplotlib.patches.Patch(color=c, label=k) for k, c in KIND_COLORS.items()]
    handles.append(matplotlib.lines.Line2D([], [], marker="D", ls="none", markerfacecolor="white",
                                           markeredgecolor=TEXT, label="Expected profit at decision time"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.35, -0.13), ncol=4, fontsize=8.5)
    ax.set_xlim(0, max(s["actual_profit_$"].max(), s["expected_profit_$"].max()) * 1.12)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def monte_carlo(sims, summary_mc, path):
    names = list(sims)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    data = [sims[n] for n in names]
    bp = ax.boxplot(data, vert=False, whis=(5, 95), showfliers=False, widths=0.5, patch_artist=True,
                    medianprops={"color": TEXT, "lw": 1.5})
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(KIND_COLORS[_kind(n)])
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    ax.set_yticks(range(1, len(names) + 1), names)
    ax.axvline(0, color=MUTED, lw=1)
    mc = summary_mc.set_index("strategy")
    for i, n in enumerate(names, start=1):
        ax.text(np.percentile(sims[n], 95) + 25, i,
                f"avg \\${mc.loc[n, 'mean_profit_$']:,.0f} · bad case \\${mc.loc[n, 'worst_5pct_$']:,.0f}",
                va="center", fontsize=8.5, color=TEXT)
    ax.xaxis.set_major_formatter(USD)
    ax.set_xlim(min(0, min(np.percentile(v, 5) for v in sims.values())) - 50,
                max(np.percentile(v, 95) for v in sims.values()) * 1.42)
    lost = (summary_mc["chance_of_losing_money"] > 0).any()
    ax.set_xlabel(f"Profit on \\${C.PORTFOLIO_DOLLARS:,} spread over \\${C.NOTE_SIZE} notes "
                  f"(box = middle 50%, whiskers = 5th–95th percentile)")
    ax.set_title(f"How much a \\${C.PORTFOLIO_DOLLARS:,} investor could earn or lose "
                 f"({C.N_SIMULATIONS:,} simulated portfolios"
                 + ("" if lost else "; none lost money") + ")")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def lr_coefficients(model, path, top=15):
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    names = pre.get_feature_names_out()
    coef = pd.Series(clf.coef_[0], index=[n.split("__", 1)[1] for n in names])
    coef = coef.reindex(coef.abs().sort_values(ascending=False).index)[:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(coef.index, coef.values, color=np.where(coef.values > 0, "#f47230", "#257de0"), height=0.6)
    ax.axvline(0, color=MUTED, lw=1)
    ax.legend(handles=[matplotlib.patches.Patch(color="#f47230", label="raises default risk"),
                       matplotlib.patches.Patch(color="#257de0", label="lowers default risk")],
              loc="lower right", fontsize=8.5)
    ax.set_xlabel("Coefficient (log-odds per 1 SD or per category) — right = riskier")
    ax.set_title("Logistic regression: strongest drivers of default")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def permutation_importance_chart(model, X, y, path, n_rows=20_000, top=12):
    """Drop in test ROC-AUC when one input column is shuffled (larger = more important)."""
    from sklearn.inspection import permutation_importance
    idx = np.random.default_rng(C.SEED).choice(len(X), size=min(n_rows, len(X)), replace=False)
    res = permutation_importance(model, X.iloc[idx], np.asarray(y)[idx], scoring="roc_auc", n_repeats=3,
                                 random_state=C.SEED)
    imp = pd.DataFrame({"feature": X.columns, "mean": res.importances_mean, "std": res.importances_std})
    imp = imp.sort_values("mean", ascending=False)
    top_imp = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh(top_imp["feature"], top_imp["mean"], xerr=top_imp["std"], color="#f47230", height=0.6,
            error_kw={"ecolor": TEXT, "elinewidth": 1})
    ax.set_xlabel("Drop in test ROC-AUC when the column is shuffled")
    ax.set_title("Random forest: which inputs matter most")
    ax.grid(axis="y", visible=False)
    _save(fig, path)
    return imp
