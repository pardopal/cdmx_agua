"""
reference_data.py — Lectura y unión de los insumos territoriales reales.

- ITER_09CSV20.csv (Censo 2020, INEGI): POBTOT por alcaldía
  (ENTIDAD == 9, LOC == 0, MUN != 0 → 16 alcaldías).
- ids_alcaldias.csv (EVALÚA CDMX): idsm (Índice de Desarrollo Social) y e_idsm.
- Diccionario IDS: se lee solo para documentar las variables usadas.

La unión es por CLAVE (folio_mun ↔ ENTIDAD+MUN), no por nombre, porque el
CSV del IDS viene en Latin-1 y sus acentos no son confiables.
"""
import unicodedata

import numpy as np
import pandas as pd

from config import CFG


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c))


def load_census(path=CFG.paths.iter_csv) -> pd.DataFrame:
    """POBTOT municipal del Censo 2020. El archivo trae BOM (utf-8-sig)."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    mun = df[(df["ENTIDAD"].astype(int) == 9)
             & (df["LOC"].astype(int) == 0)
             & (df["MUN"].astype(int) != 0)].copy()
    mun["cve_mun"] = mun["MUN"].str.zfill(3)
    mun["folio_mun"] = "09" + mun["cve_mun"]
    mun["POBTOT"] = mun["POBTOT"].astype(int)
    out = mun[["folio_mun", "cve_mun", "NOM_MUN", "POBTOT"]].rename(columns={"NOM_MUN": "alcaldia"})
    assert len(out) == 16, f"Se esperaban 16 alcaldías, se obtuvieron {len(out)}"
    return out.reset_index(drop=True)


def load_ids(path=CFG.paths.ids_csv) -> pd.DataFrame:
    """IDS a nivel alcaldía. Codificación Latin-1; folio con cero a la izquierda."""
    df = pd.read_csv(path, encoding="latin-1", dtype={"folio_mun": str})
    df["folio_mun"] = df["folio_mun"].str.zfill(5)
    df["prop_pob_nbi"] = df["pob_nbi"] / df["pob"]
    return df[["folio_mun", "idsm", "e_idsm", "prop_pob_nbi"]]


def load_ids_dictionary(path=CFG.paths.ids_dict_xlsx) -> pd.DataFrame:
    """Diccionario de campos (encabezado en la fila 6 del Excel)."""
    raw = pd.read_excel(path, header=None)
    hdr_row = raw.index[raw.apply(lambda r: r.astype(str).str.contains("Etiqueta").any(), axis=1)][0]
    d = raw.iloc[hdr_row + 1:, 1:5]
    d.columns = ["numero", "tabla", "etiqueta", "descripcion"]
    return d.dropna(subset=["etiqueta"]).drop_duplicates("etiqueta").reset_index(drop=True)


def build_reference_table() -> pd.DataFrame:
    """
    Tabla de 16 filas con: folio, alcaldía (nombre del Censo, con acentos correctos),
    POBTOT, log_pob (offset), idsm, estrato y tercil de vulnerabilidad.

    Tercil de vulnerabilidad: se ordena idsm de menor a mayor.
      T1 = IDS más bajo  → MAYOR vulnerabilidad
      T3 = IDS más alto  → MENOR vulnerabilidad
    Con 16 alcaldías los grupos quedan de 6 / 5 / 5.
    """
    census = load_census()
    ids = load_ids()
    ref = census.merge(ids, on="folio_mun", how="inner", validate="one_to_one")
    assert len(ref) == 16, "La unión Censo–IDS no produjo 16 alcaldías"
    ref["log_pob"] = np.log(ref["POBTOT"])
    ranks = ref["idsm"].rank(method="first")
    ref["tercil_vuln"] = pd.qcut(ranks, 3, labels=["T1 Alta vulnerabilidad",
                                                    "T2 Media vulnerabilidad",
                                                    "T3 Baja vulnerabilidad"]).astype(str)
    # Índice de vulnerabilidad (positivo = más vulnerable). Estandarizar sobre
    # las 16 alcaldías: es una variable estática transversal, sin dimensión temporal,
    # por lo que no hay fuga de información futura.
    ref["vuln_z"] = -(ref["idsm"] - ref["idsm"].mean()) / ref["idsm"].std(ddof=0)
    ref["alcaldia_key"] = ref["alcaldia"].map(lambda s: strip_accents(s).upper())
    ref = ref.sort_values("folio_mun").reset_index(drop=True)
    ref["alc_idx"] = np.arange(len(ref))   # índice para one-hot de la GRU
    return ref


if __name__ == "__main__":
    ref = build_reference_table()
    print(ref.to_string())
    print(load_ids_dictionary().to_string())
