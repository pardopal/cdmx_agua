"""
etl_segiagua.py — Estandariza los archivos de SEGIAGUA y agrega a alcaldía × semana.

Pasos:
 1. Leer cada archivo anual en faltas/, fugas/ y pipas/ (prueba UTF-8 y luego Latin-1).
 2. Renombrar columnas a un esquema canónico mediante un mapa de alias.
 3. Parsear fechas en los formatos históricos configurados.
 4. Asignar el tipo según la subcarpeta de origen ({pipa, falta, fuga}).
 5. Normalizar el nombre de la alcaldía y mapearlo a folio_mun (con alias de captura).
 6. Deduplicar por folio y agregar conteos semanales (lunes–domingo) SIN filtrar por estatus.
 7. Completar la malla 16 alcaldías × todas las semanas con ceros.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG
from reference_data import build_reference_table, strip_accents

SUBCARPETAS_TIPO = {
    "faltas": "falta",
    "fugas": "fuga",
    "pipas": "pipa",
}

CANON = {
    "folio": ["folio"],
    "medio": ["medio_de_recepción", "medio_de_recepcion", "medio_recepcion"],
    "ubicacion": ["ubicación", "ubicacion"],
    "atiende": ["atiende", "campamento_o_alcaldía", "campamento_o_alcaldia"],
    "alcaldia": ["alcaldia", "alcaldía"],
    "estatus": ["status", "estatus"],
    "fecha": ["fecha_captura", "fecha_reporte", "fecha_ingreso"],
    "fecha_geo": ["fecha_georeferenciacion", "fecha_georreferenciacion", "fecha_georreferenciación"],
    "lat": ["latitude", "latitud"],
    "lon": ["longitude", "longitud"],
    "codificacion": [
        "Column1",
        "concat",
        "codificación_y_tipo_de_codificación",
        "codificacion_y_tipo_de_codificacion",
    ],
    "tipo_solucion": ["tipo_solucion"],
    "dictamen": ["dictamen"],
}
ALIAS_TO_CANON = {a: c for c, al in CANON.items() for a in al}

ALCALDIA_ALIASES = {
    "GAM": "09005",
    "G.A.M.": "09005",
    "G A M": "09005",
    "GUSTAVO A MADERO": "09005",
    "CUAJIMALPA": "09004",
    "MAGDALENA CONTRERAS": "09008",
    "V. CARRANZA": "09017",
    "V CARRANZA": "09017",
}
DATE_FORMATS = [
    "%d/%m/%Y %H:%M",          # 2018–2021: 20/03/2019 19:52
    "%d/%m/%Y %H:%M:%S",
    "%Y/%m/%d, %H:%M:%S",      # 2024/08/12, 09:24:00
    "%Y-%m-%d %H:%M:%S.%f",    # FUGAS 2023+: 2023-01-01 04:21:50.000
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%d/%m/%Y",
]


def clean_date_text(s: pd.Series) -> pd.Series:
    """Quita espacios y comillas simples/dobles en los extremos ('2023-01-01 ...')."""
    t = s.astype("string").str.strip().str.strip("'\"").str.strip()
    return t.mask(t.isin(["", "NULL", "nan", "NaT"]))


def week_index(cfg=CFG) -> pd.DatetimeIndex:
    return pd.date_range(cfg.time.first_week, cfg.time.last_week, freq="W-MON")


def _norm(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).map(strip_accents).str.upper()
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def read_any_encoding(path):
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"No se pudo leer {path}")


def parse_dates(s: pd.Series) -> pd.Series:
    cleaned = clean_date_text(s)
    out = pd.Series(pd.NaT, index=s.index)
    for fmt in DATE_FORMATS:
        m = out.isna() & cleaned.notna()
        out[m] = pd.to_datetime(cleaned[m], format=fmt, errors="coerce")
    return out


def classify(cod: pd.Series) -> pd.Series:
    c = _norm(cod)
    tipo = np.select(
        [
            c.str.contains("PIPA"),
            c.str.contains("FALTA DE AGUA"),
            c.str.contains("FUGA"),
        ],
        ["pipa", "falta", "fuga"],
        default="otro",
    )
    return pd.Series(tipo, index=cod.index)


def map_alcaldia(names: pd.Series, ref: pd.DataFrame) -> pd.Series:
    lookup = dict(zip(ref["alcaldia_key"], ref["folio_mun"]))
    lookup.update(ALCALDIA_ALIASES)
    n = _norm(names)
    out = n.map(lookup)
    # Segundo intento sin puntuación
    m = out.isna()
    out[m] = n[m].str.replace(r"[^\w ]", "", regex=True).str.strip().map(lookup)
    return out


def standardize_file(path: Path, ref: pd.DataFrame, tipo_forzado: str | None = None) -> tuple[pd.DataFrame, dict]:
    raw = read_any_encoding(path)
    df = raw.rename(columns={c: ALIAS_TO_CANON.get(c, c) for c in raw.columns})

    required = ["folio", "alcaldia", "fecha"] if tipo_forzado else ["folio", "alcaldia", "fecha", "codificacion"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{path.name}: faltan columnas canónicas {missing}")

    if tipo_forzado:
        tipo_serie = pd.Series(tipo_forzado, index=df.index)
    else:
        tipo_serie = classify(df["codificacion"])

    out = pd.DataFrame({
        "folio": df["folio"].str.strip(),
        "folio_mun": map_alcaldia(df["alcaldia"], ref),
        "fecha": parse_dates(df["fecha"]),
        "tipo": tipo_serie,
        "estatus": df["estatus"] if "estatus" in df else "",
    })
    info = {
        "subcarpeta": path.parent.name,
        "archivo": path.name,
        "esquema_columnas": "|".join(raw.columns),
        "filas_leidas": len(out),
        "duplicados_folio": int(out["folio"].duplicated().sum()),
        "fecha_no_parseada": int(out["fecha"].isna().sum()),
        "alcaldia_no_mapeada": int(out["folio_mun"].isna().sum()),
        "otros_temas": int((out["tipo"] == "otro").sum()),
    }
    out = out.drop_duplicates("folio")
    out = out[out["tipo"].ne("otro") & out["folio_mun"].notna() & out["fecha"].notna()]
    info["filas_utiles"] = len(out)
    return out, info


def build_weekly_panel(paths=CFG.paths, verbose=True) -> pd.DataFrame:
    ref = build_reference_table()
    recs, infos = [], []

    for subcarpeta, tipo_forzado in SUBCARPETAS_TIPO.items():
        carpeta_path = paths.raw_dir / subcarpeta
        files = sorted(carpeta_path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No se encontraron CSV en {carpeta_path}")

        for f in files:
            r, info = standardize_file(f, ref, tipo_forzado=tipo_forzado)
            recs.append(r)
            infos.append(info)
            if verbose:
                print(f"  [{subcarpeta}] {f.name}: {info['filas_leidas']:,} leídas → {info['filas_utiles']:,} útiles")

    rec = pd.concat(recs, ignore_index=True)
    # Semana lunes–domingo: inicio = lunes
    rec["semana"] = rec["fecha"].dt.to_period("W-SUN").dt.start_time
    counts = (
        rec.groupby(["folio_mun", "semana", "tipo"])
        .size()
        .unstack("tipo", fill_value=0)
        .rename(columns={"pipa": "pipas", "falta": "faltas", "fuga": "fugas"})
        .reindex(columns=["pipas", "faltas", "fugas"], fill_value=0)
    )
    grid = pd.MultiIndex.from_product([ref["folio_mun"], week_index()], names=["folio_mun", "semana"])
    panel = counts.reindex(grid, fill_value=0).reset_index()
    panel = panel.merge(
        ref[["folio_mun", "alcaldia", "POBTOT", "log_pob", "idsm", "e_idsm",
             "vuln_z", "tercil_vuln", "alc_idx"]],
        on="folio_mun",
    )
    panel = panel.sort_values(["alc_idx", "semana"]).reset_index(drop=True)

    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(paths.processed_dir / "panel_alcaldia_semana.csv", index=False)
    pd.DataFrame(infos).to_csv(paths.tables_dir / "etl_log_por_archivo.csv", index=False)
    return panel


if __name__ == "__main__":
    p = build_weekly_panel()
    print("\nPanel generado:", p.shape)
