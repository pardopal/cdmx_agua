"""
main.py — Orquestador del pipeline de pronóstico semanal de pipas (CDMX, 16 alcaldías).
Elimine lo relacionado a la base sintetica.

Uso:
  python -m src.main                           # todo: ETL → features → GLM → GRU (5 semillas) → reporte
  python -m src.main --stage data              # solo ETL de datos reales SEGIAGUA + construcción del panel
  python -m src.main --seeds 42 43             # sobrescribe semillas (por defecto 42–46)
  python -m src.main --seeds 42 --max-epochs 3 # prueba rápida de humo

Salidas en ./outputs: tables/ (CSV + resumen.md), figures/ (PNG), logs/ (historial por época), models/.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from config import CFG
from etl_segiagua import build_weekly_panel
from features import build_samples, split, split_summary
from metrics import mean_poisson_deviance, mae, metrics_by_group
from models.glm import NegBinGLM, PoissonGLM, overdispersion_diagnostics
from models.gru import predict as gru_predict, train_gru
from reference_data import build_reference_table, load_ids_dictionary
from report import (aggregate_seeds, plot_bars_by_group, plot_learning_curves, plot_obs_vs_pred,
                    plot_val_metric_curves, to_markdown, wide_table)

NAIVE_LAST, NAIVE_SEAS = "Naive persistencia (y τ−1)", "Naive estacional (y τ−52)"


def banner(msg):
    print(f"\n{'=' * 78}\n{msg}\n{'=' * 78}")


def pred_frame(meta, y, mu, model, split_name, seed=None):
    df = meta[["folio_mun", "alcaldia", "tercil_vuln", "semana"]].copy()
    df["y"], df["mu"], df["modelo"], df["conjunto"], df["seed"] = y, mu, model, split_name, seed
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "data"], default="all")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--max-epochs", type=int, default=None, help="solo para pruebas rápidas")
    args = ap.parse_args()
    if args.max_epochs:
        CFG.model.max_epochs = args.max_epochs
    seeds = tuple(args.seeds) if args.seeds else CFG.model.seeds
    P = CFG.paths
    P.make_dirs()
    torch.set_num_threads(4)
    t_start = time.time()

    # ------------------------------------------------------------------ 1. Referencias
    banner("1. Tablas de referencia (INEGI / EVALÚA CDMX)")
    ref = build_reference_table()
    ref.to_csv(P.tables_dir / "referencia_alcaldias.csv", index=False)
    load_ids_dictionary().to_csv(P.tables_dir / "diccionario_ids.csv", index=False)

    # ------------------------------------------------------------------ 2. ETL
    banner("2. ETL: estandarización de registros reales SEGIAGUA → alcaldía × semana")
    panel = build_weekly_panel()
    if args.stage == "data":
        return

    # ------------------------------------------------------------------ 3. Features
    banner("3. Ventanas de 52 semanas → t+1 y división cronológica")
    data = build_samples(panel)
    splits = split(data)
    ss = split_summary(splits)
    ss.to_csv(P.tables_dir / "resumen_division.csv", index=False)
    print(ss.to_string(index=False))
    json.dump({"mean_log1p": data["scaler"].mean, "std_log1p": data["scaler"].std,
               "ajustado_con_anios_hasta": CFG.time.scaler_last_year},
              open(P.tables_dir / "escalador_entrenamiento.json", "w"), indent=2)

    preds, metrics_long = [], []

    def record(model, split_name, d, mu, seed=None):
        preds.append(pred_frame(d["meta"], d["y"], mu, model, split_name, seed))
        metrics_long.append(metrics_by_group(d["meta"], d["y"], mu, model, split_name, seed))

    # ------------------------------------------------------------------ 4. GLM
    banner("4. Línea base: Poisson GLM y Binomial Negativa (NB2)")
    tr = splits["train"]
    pois = PoissonGLM().fit(tr["X_glm"], tr["y"], tr["offset"], data["glm_names"])
    nb = NegBinGLM().fit(tr["X_glm"], tr["y"], tr["offset"], data["glm_names"])
    pois.coef_table().to_csv(P.tables_dir / "coeficientes_poisson.csv", index=False)
    nb.coef_table().to_csv(P.tables_dir / "coeficientes_binomial_negativa.csv", index=False)
    diag = overdispersion_diagnostics(pois, nb, tr["X_glm"], tr["y"], tr["offset"])
    diag.to_csv(P.tables_dir / "diagnostico_sobredispersion.csv", index=False)
    print(diag.to_string(index=False))
    for k in ["train", "val", "test"]:
        d = splits[k]
        record("Poisson GLM", k, d, pois.predict(d["X_glm"], d["offset"]))
        record("Binomial Negativa (NB2)", k, d, nb.predict(d["X_glm"], d["offset"]))
        record(NAIVE_LAST, k, d, np.maximum(d["meta"]["y_lag1"].values, CFG.model.naive_floor))
        record(NAIVE_SEAS, k, d, np.maximum(d["meta"]["y_lag52"].values, CFG.model.naive_floor))
    mu_val_pois = pois.predict(splits["val"]["X_glm"], splits["val"]["offset"])
    glm_val = {"dev": mean_poisson_deviance(splits["val"]["y"], mu_val_pois),
               "mae": mae(splits["val"]["y"], mu_val_pois)}

    # ------------------------------------------------------------------ 5. GRU
    banner(f"5. GRU (hidden={CFG.model.hidden_size}, Adam lr={CFG.model.lr}, batch={CFG.model.batch_size}, "
           f"máx {CFG.model.max_epochs} épocas, paciencia {CFG.model.patience}) — semillas {list(seeds)}")
    hists, train_summary = [], []
    for s in seeds:
        t0 = time.time()
        model, hist = train_gru(splits, s)
        hist.to_csv(P.logs_dir / f"gru_training_log_seed{s}.csv", index=False)
        torch.save(model.state_dict(), P.models_dir / f"gru_seed{s}.pt")
        hists.append(hist)
        for k in ["train", "val", "test"]:
            record("GRU", k, splits[k], gru_predict(model, splits[k]), seed=s)
        best = hist.loc[hist["epoch"] == hist["best_epoch"].iloc[0]].iloc[0]
        train_summary.append({"seed": s, "mejor_epoca": int(best["epoch"]),
                              "epoca_paro": int(hist["stopped_epoch"].iloc[0]),
                              "train_loss_mejor": best["train_loss"], "val_loss_mejor": best["val_loss"],
                              "val_devianza_mejor": best["val_deviance"], "val_mae_mejor": best["val_mae"],
                              "segundos": round(time.time() - t0, 1),
                              "n_parametros": sum(p.numel() for p in model.parameters())})
    hist_all = pd.concat(hists, ignore_index=True)
    hist_all.to_csv(P.logs_dir / "gru_training_log_all_seeds.csv", index=False)
    ts = pd.DataFrame(train_summary)
    ts.to_csv(P.tables_dir / "gru_resumen_entrenamiento.csv", index=False)
    print(ts.to_string(index=False))

    # ------------------------------------------------------------------ 6. Evaluación
    banner("6. Evaluación y reporte")
    preds_df = pd.concat(preds, ignore_index=True)
    preds_df.to_csv(P.tables_dir / "predicciones.csv", index=False)
    ml = pd.concat(metrics_long, ignore_index=True)
    ml.to_csv(P.tables_dir / "metricas_por_semilla.csv", index=False)
    agg = aggregate_seeds(ml)
    agg.to_csv(P.tables_dir / "metricas_agregadas.csv", index=False)

    g_all = agg[agg["nivel"] == "global"].pivot(index="modelo", columns="conjunto",
                                                values=["devianza (media ± DE)", "MAE (media ± DE)"])
    g_all = g_all.reindex(columns=["train", "val", "test"], level=1)
    g_all.columns = [f"{a} — {b}" for a, b in g_all.columns]
    g_all = g_all.reset_index()
    g_all.to_csv(P.tables_dir / "tabla_global.csv", index=False)
    tab_alc_test = wide_table(agg, "alcaldia", "test", ref)
    tab_alc_val = wide_table(agg, "alcaldia", "val", ref)
    tab_ter_test = wide_table(agg, "tercil", "test")
    tab_ter_val = wide_table(agg, "tercil", "val")
    tab_alc_test.to_csv(P.tables_dir / "tabla_por_alcaldia_test.csv", index=False)
    tab_alc_val.to_csv(P.tables_dir / "tabla_por_alcaldia_val.csv", index=False)
    tab_ter_test.to_csv(P.tables_dir / "tabla_por_tercil_test.csv", index=False)
    tab_ter_val.to_csv(P.tables_dir / "tabla_por_tercil_val.csv", index=False)

    # Gráficos
    F = P.figures_dir
    plot_learning_curves(hist_all, F / "01_curvas_entrenamiento_validacion.png")
    plot_val_metric_curves(hist_all, glm_val, F / "02_metricas_validacion_por_epoca.png")
    plot_obs_vs_pred(preds_df, ref, F / "03_observado_vs_pronostico.png")
    main_models = ["GRU", "Poisson GLM", "Binomial Negativa (NB2)"]
    alc_order = ref.sort_values("idsm")["alcaldia"].tolist()
    plot_bars_by_group(agg, "alcaldia", "test", main_models, alc_order, F / "04_metricas_por_alcaldia_test.png",
                       "Prueba 2024–2025 · métricas por alcaldía (de mayor a menor vulnerabilidad) · "
                       "barras de error = DE entre 5 semillas (GRU)")
    terc = sorted(ref["tercil_vuln"].unique())
    plot_bars_by_group(agg, "tercil", "test", main_models + [NAIVE_LAST, NAIVE_SEAS], terc,
                       F / "05_metricas_por_tercil_test.png",
                       "Prueba 2024–2025 · métricas por tercil de vulnerabilidad (IDS)")
    plot_bars_by_group(agg, "tercil", "val", main_models + [NAIVE_LAST, NAIVE_SEAS], terc,
                       F / "06_metricas_por_tercil_val.png",
                       "Validación 2023 · métricas por tercil de vulnerabilidad (IDS)")

    # Resumen Markdown
    md = [f"# Resumen — pronóstico semanal de solicitudes de pipas (CDMX)\n",
          f"**Datos SEGIAGUA: REALES (2018–2025).** "
          f"Semillas GRU: {list(seeds)}. GLM y referencias naive son deterministas (DE = 0).\n",
          "\n## División cronológica\n", to_markdown(ss),
          "\n## Diagnóstico de sobredispersión (entrenamiento)\n", to_markdown(diag.round(4)),
          "\n## Entrenamiento GRU por semilla\n", to_markdown(ts.round(4)),
          "\n## Métricas globales (media ± DE)\n", to_markdown(g_all),
          "\n## Prueba 2024–2025 por tercil de vulnerabilidad\n", to_markdown(tab_ter_test),
          "\n## Validación 2023 por tercil de vulnerabilidad\n", to_markdown(tab_ter_val),
          "\n## Prueba 2024–2025 por alcaldía (ordenadas por IDS ascendente)\n", to_markdown(tab_alc_test),
          f"\n_Tiempo total: {time.time() - t_start:.0f} s_\n"]
    (P.tables_dir / "resumen.md").write_text("\n".join(md), encoding="utf-8")
    print(g_all.to_string(index=False))
    print(tab_ter_test.to_string(index=False))
    print(f"\nListo en {time.time() - t_start:.0f} s. Resultados en {P.out_dir}")


if __name__ == "__main__":
    main()
