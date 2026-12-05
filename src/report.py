"""
report.py — Tablas resumen (media ± DE entre semillas) y gráficos de auditoría.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CFG

# Paleta (orden categorical fijo) + tintas de texto neutras
C = {"GRU": "#257de0", "Poisson GLM": "#f47230", "Binomial Negativa (NB2)": "#00b894",
     "Naive persistencia (y τ−1)": "#8a8a8a", "Naive estacional (y τ−52)": "#bdbdbd",
     "obs": "#191919", "train": "#257de0", "val": "#f47230", "text": "#191919", "text2": "#666666",
     "grid": "#e6e6e6"}
MODEL_ORDER = ["GRU", "Poisson GLM", "Binomial Negativa (NB2)",
               "Naive persistencia (y τ−1)", "Naive estacional (y τ−52)"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": C["text2"],
    "xtick.color": C["text2"], "ytick.color": C["text2"], "axes.grid": True,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titlecolor": C["text"],
    "legend.frameon": False, "figure.dpi": 130,
})


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
def aggregate_seeds(metrics_long: pd.DataFrame) -> pd.DataFrame:
    """Media y DE entre semillas. Modelos deterministas (GLM, naive) → DE = 0, n_semillas = 1."""
    g = metrics_long.groupby(["modelo", "conjunto", "nivel", "grupo"], sort=False)
    out = g.agg(n=("n", "first"),
                n_semillas=("devianza_poisson", "size"),
                devianza_media=("devianza_poisson", "mean"),
                devianza_de=("devianza_poisson", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
                mae_media=("mae", "mean"),
                mae_de=("mae", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0)).reset_index()
    out["devianza (media ± DE)"] = out.apply(lambda r: f"{r.devianza_media:.3f} ± {r.devianza_de:.3f}", axis=1)
    out["MAE (media ± DE)"] = out.apply(lambda r: f"{r.mae_media:.2f} ± {r.mae_de:.2f}", axis=1)
    out["modelo"] = pd.Categorical(out["modelo"], MODEL_ORDER, ordered=True)
    return out.sort_values(["nivel", "conjunto", "grupo", "modelo"]).reset_index(drop=True)


def wide_table(agg: pd.DataFrame, nivel: str, conjunto: str, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    sub = agg[(agg["nivel"] == nivel) & (agg["conjunto"] == conjunto)]
    w = sub.pivot(index="grupo", columns="modelo", values=["devianza (media ± DE)", "MAE (media ± DE)"])
    w.columns = [f"{a} | {b}" for a, b in w.columns]
    w = w.reset_index().rename(columns={"grupo": nivel})
    if ref is not None and nivel == "alcaldia":
        w = w.merge(ref[["alcaldia", "idsm", "tercil_vuln"]], on="alcaldia").sort_values("idsm")
    return w


def to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def plot_learning_curves(hist: pd.DataFrame, path):
    seeds = sorted(hist["seed"].unique())
    fig, axes = plt.subplots(1, len(seeds), figsize=(3.1 * len(seeds), 2.9), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), seeds):
        h = hist[hist["seed"] == s]
        ax.plot(h["epoch"], h["train_loss"], color=C["train"], lw=2, label="Entrenamiento")
        ax.plot(h["epoch"], h["val_loss"], color=C["val"], lw=2, label="Validación (2023)")
        be = int(h["best_epoch"].iloc[0])
        ax.axvline(be, color=C["text2"], lw=1, ls="--")
        ax.text(be, ax.get_ylim()[1], f" mejor época {be}", va="top", fontsize=7.5, color=C["text2"])
        ax.set_title(f"Semilla {s}")
        ax.set_xlabel("Época")
    np.atleast_1d(axes)[0].set_ylabel("PoissonNLLLoss (media)")
    np.atleast_1d(axes)[0].legend(loc="center right", fontsize=8)
    fig.suptitle("GRU — pérdida de entrenamiento vs. validación por semilla", color=C["text"], x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_val_metric_curves(hist: pd.DataFrame, glm_val: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, (col, lab, key) in zip(axes, [("val_deviance", "Devianza de Poisson (validación)", "dev"),
                                          ("val_mae", "MAE (validación)", "mae")]):
        for s, h in hist.groupby("seed"):
            ax.plot(h["epoch"], h[col], color=C["GRU"], lw=1.2, alpha=0.55)
        ax.plot([], [], color=C["GRU"], lw=2, label="GRU (una línea por semilla)")
        ax.axhline(glm_val[key], color=C["Poisson GLM"], lw=2, ls="--", label="Poisson GLM")
        ax.set_title(lab)
        ax.set_xlabel("Época")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_obs_vs_pred(preds: pd.DataFrame, ref: pd.DataFrame, path, drought=None):
    sub = preds[preds["conjunto"].isin(["val", "test"])]
    gru = sub[sub["modelo"] == "GRU"].groupby(["alcaldia", "semana"], as_index=False)["mu"].mean()
    pois = sub[sub["modelo"] == "Poisson GLM"]
    obs = pois[["alcaldia", "semana", "y"]]
    order = ref.sort_values("idsm")["alcaldia"].tolist()
    fig, axes = plt.subplots(4, 4, figsize=(15, 10.5), sharex=True)
    for ax, alc in zip(axes.flat, order):
        o = obs[obs["alcaldia"] == alc]
        ax.plot(o["semana"], o["y"], color=C["obs"], lw=1.1, label="Observado")
        g = gru[gru["alcaldia"] == alc]
        ax.plot(g["semana"], g["mu"], color=C["GRU"], lw=1.6, label="GRU (media 5 semillas)")
        p = pois[pois["alcaldia"] == alc]
        ax.plot(p["semana"], p["mu"], color=C["Poisson GLM"], lw=1.6, label="Poisson GLM")
        ax.axvline(pd.Timestamp("2024-01-01"), color=C["text2"], lw=0.8, ls=":")
        t = ref.loc[ref["alcaldia"] == alc, "tercil_vuln"].iloc[0].split()[0]
        ax.set_title(f"{alc} · {t}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(
        "Solicitudes semanales de pipas: observado vs. pronóstico t+1 (validación 2023 | prueba 2024–2025)",
        fontsize=11,
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bars_by_group(agg: pd.DataFrame, nivel: str, conjunto: str, models: list, order: list, path, title):
    sub = agg[(agg["nivel"] == nivel) & (agg["conjunto"] == conjunto) & (agg["modelo"].isin(models))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(order) + 1.6), sharey=True)
    ypos = np.arange(len(order))
    h = 0.8 / len(models)
    for ax, (m, sd, lab) in zip(axes, [("devianza_media", "devianza_de", "Devianza de Poisson media"),
                                       ("mae_media", "mae_de", "MAE")]):
        for i, mod in enumerate(models):
            d = sub[sub["modelo"] == mod].set_index("grupo").reindex(order)
            ax.barh(ypos + (i - (len(models) - 1) / 2) * h, d[m], height=h * 0.9,
                    xerr=d[sd].where(d[sd] > 0), color=C[mod], label=mod,
                    error_kw={"elinewidth": 1, "ecolor": C["text"], "capsize": 2})
        ax.set_title(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, order)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", color=C["text"])
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
