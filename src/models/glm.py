"""
models/glm.py — Línea base: Regresión de Poisson y comparación exploratoria con Binomial Negativa.

Especificación (ambos modelos):
  log μ = log(POBTOT)                                 ← offset (coeficiente fijo = 1)
        + β0
        + β1·pipas_lag1 + β2·pipas_lag2 + β3·pipas_lag4 + β4·pipas_lag52
        + γ·[faltas_lag1, faltas_lag2, fugas_lag1, fugas_lag2]
        + θ·[sen/cos semana objetivo, 2 armónicos]
        + λ·vuln_z
  Poisson:           Var(y) = μ
  Binomial Negativa: Var(y) = μ + α·μ²   (NB2; α > 0 indica sobredispersión)

Los GLM son deterministas: las cinco semillas producen el mismo ajuste (DE = 0).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.discrete.discrete_model import NegativeBinomial


class PoissonGLM:
    name = "Poisson GLM"

    def fit(self, X, y, offset, names):
        self.names = ["const"] + list(names)
        self.res = sm.GLM(y, sm.add_constant(X, has_constant="add"),
                          family=sm.families.Poisson(), offset=offset).fit()
        return self

    def predict(self, X, offset):
        return self.res.predict(sm.add_constant(X, has_constant="add"), offset=offset)

    def coef_table(self):
        r = self.res
        return pd.DataFrame({"variable": self.names, "coef": r.params, "se": r.bse,
                             "z": r.tvalues, "p": r.pvalues,
                             "IRR": np.exp(r.params)})


class NegBinGLM:
    name = "Binomial Negativa (NB2)"

    def fit(self, X, y, offset, names):
        self.names = ["const"] + list(names) + ["alpha"]
        mod = NegativeBinomial(y, sm.add_constant(X, has_constant="add"), offset=offset,
                               loglike_method="nb2")
        self.res = mod.fit(disp=0, maxiter=500, method="bfgs")
        return self

    def predict(self, X, offset):
        Xc = sm.add_constant(X, has_constant="add")
        return np.exp(Xc @ self.res.params[:-1] + offset)

    @property
    def alpha(self):
        return float(self.res.params[-1])

    def coef_table(self):
        r = self.res
        return pd.DataFrame({"variable": self.names, "coef": r.params, "se": r.bse,
                             "z": r.tvalues, "p": r.pvalues,
                             "IRR": np.r_[np.exp(r.params[:-1]), np.nan]})


def overdispersion_diagnostics(pois: PoissonGLM, nb: NegBinGLM, X, y, offset) -> pd.DataFrame:
    """
    Diagnósticos en el conjunto de ENTRENAMIENTO:
      1. Razón de dispersión de Pearson del Poisson:  χ²_Pearson / gl  (≈1 si no hay sobredispersión)
      2. Prueba de Cameron–Trivedi:  ((y−μ)² − y)/μ = α·μ + error   (H0: α = 0)
      3. Razón de verosimilitudes Poisson vs NB2:
           LR = 2·(ℓ_NB − ℓ_Poisson)
           p  = 0.5·P(χ²₁ > LR)        (α en la frontera del espacio paramétrico)
      4. AIC de ambos modelos y α estimado.
    """
    r = pois.res
    mu = pois.predict(X, offset)
    pearson = float(r.pearson_chi2 / r.df_resid)
    aux_y = ((y - mu) ** 2 - y) / mu
    ct = sm.OLS(aux_y, mu).fit()
    lr = 2 * (nb.res.llf - r.llf)
    p_lr = 0.5 * stats.chi2.sf(lr, 1)
    rows = [
        ("Razón de dispersión de Pearson (Poisson)", pearson, np.nan),
        ("Cameron–Trivedi: α (coef. auxiliar)", float(ct.params[0]), float(ct.pvalues[0])),
        ("α estimado NB2", nb.alpha, float(nb.res.pvalues[-1])),
        ("LR Poisson vs NB2", float(lr), float(p_lr)),
        ("Log-verosimilitud Poisson", float(r.llf), np.nan),
        ("Log-verosimilitud NB2", float(nb.res.llf), np.nan),
        ("AIC Poisson", float(r.aic), np.nan),
        ("AIC NB2", float(nb.res.aic), np.nan),
    ]
    return pd.DataFrame(rows, columns=["diagnostico", "valor", "p_valor"])
