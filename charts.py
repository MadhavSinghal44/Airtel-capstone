import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CITIES4 = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    t = tickets.copy()
    t["resolution_hours"] = pd.to_numeric(t["resolution_hours"], errors="coerce")
    return t[t["resolution_hours"].notna()]


def chart_city_bar(tickets):
    t = _closed(tickets)
    m = t[t["city"].isin(CITIES4)].groupby("city")["resolution_hours"].mean().reindex(CITIES4)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(m.index, m.values, color="#4C78A8")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    worst = m.idxmax()
    ax.set_title("%s is slowest at %.1f hours per ticket" % (worst, m.max()))
    return fig


def chart_resolution_hist(tickets):
    t = _closed(tickets)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(t["resolution_hours"], bins=30, color="#4C78A8")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title("Median %.1f hours, but the tail runs past 100" % t["resolution_hours"].median())
    return fig


def chart_corr_heatmap(features):
    num = features.select_dtypes(include=[np.number])
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax)
    c = corr["churned"].drop("churned").abs()
    ax.set_title("%s correlates most with churn (r = %.2f)" % (c.idxmax(), corr.loc[c.idxmax(), "churned"]))
    return fig