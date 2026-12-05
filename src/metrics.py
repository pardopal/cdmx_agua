"""
metrics.py — Devianza de Poisson y MAE, global / por alcaldía / por tercil de vulnerabilidad.

Devianza de Poisson media (por observación):
  d_i = 2 · [ y_i · log(y_i / μ_i) − (y_i − μ_i) ]      con  y·log(y/μ) := 0  si y = 0
  D   = (1/n) · Σ d_i

Error absoluto medio:
  MAE = (1/n) · Σ |y_i − μ_i|
"""
import numpy as np
import pandas as pd


def poisson_deviance_units(y, mu) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    ylogy = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return 2.0 * (ylogy - (y - mu))


def mean_poisson_deviance(y, mu) -> float:
    return float(poisson_deviance_units(y, mu).mean())


def mae(y, mu) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(mu))))


def metrics_by_group(meta: pd.DataFrame, y, mu, model: str, split: str, seed=None) -> pd.DataFrame:
    """Tabla larga con métricas: nivel ∈ {global, alcaldia, tercil}."""
    df = meta[["alcaldia", "tercil_vuln"]].copy()
    df["dev"] = poisson_deviance_units(y, mu)
    df["ae"] = np.abs(np.asarray(y) - np.asarray(mu))
    rows = [{"nivel": "global", "grupo": "Global", "n": len(df),
             "devianza_poisson": df["dev"].mean(), "mae": df["ae"].mean()}]
    for nivel, col in [("alcaldia", "alcaldia"), ("tercil", "tercil_vuln")]:
        g = df.groupby(col).agg(n=("dev", "size"), devianza_poisson=("dev", "mean"), mae=("ae", "mean"))
        for k, r in g.iterrows():
            rows.append({"nivel": nivel, "grupo": k, **r.to_dict()})
    out = pd.DataFrame(rows)
    out.insert(0, "conjunto", split)
    out.insert(0, "seed", seed)
    out.insert(0, "modelo", model)
    return out
