"""
config.py — Configuración central del pipeline de pronóstico de pipas (CDMX).

Todo parámetro que afecte resultados vive aquí, para que cada corrida sea
auditable y reproducible. Los scripts no deben tener "números mágicos".
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Paths:
    # Archivos de referencia reales (Censo 2020 INEGI, IDS EVALÚA CDMX, diccionario)
    iter_csv: Path = ROOT / "data" / "raw" / "inegi" / "ITER_09CSV20.csv"
    ids_csv: Path = ROOT / "data" / "raw" / "evalua" / "ids_alcaldias.csv"
    ids_dict_xlsx: Path = ROOT / "data" / "raw" / "evalua" / "diccionario-de-ids-cdmx-a-nivel-alcaldia.xlsx"
    # Salidas
    raw_dir: Path = ROOT / "data" / "raw" / "segiagua"      # registros reales
    processed_dir: Path = ROOT / "data" / "processed"              # panel alcaldía × semana
    out_dir: Path = ROOT / "outputs"
    tables_dir: Path = ROOT / "outputs" / "tables"
    figures_dir: Path = ROOT / "outputs" / "figures"
    logs_dir: Path = ROOT / "outputs" / "logs"
    models_dir: Path = ROOT / "outputs" / "models"

    def make_dirs(self):
        for p in [self.raw_dir, self.processed_dir, self.out_dir, self.tables_dir,
                  self.figures_dir, self.logs_dir, self.models_dir]:
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class TimeConfig:
    # Semanas lunes–domingo. 2018-01-01 es lunes; la última semana completa
    # de 2025 inicia el 2025-12-22 (termina 2025-12-28).
    first_week: str = "2018-01-01"
    last_week: str = "2025-12-22"
    window: int = 52            # ventana histórica (semanas)
    horizon: int = 1            # se predice t+1
    # División cronológica estricta, por año de inicio de la semana OBJETIVO.
    # 2018 solo alimenta ventanas (no hay objetivos de 2018 en ningún conjunto).
    train_years: tuple = (2019, 2020, 2021, 2022)
    val_years: tuple = (2023,)
    test_years: tuple = (2024, 2025)
    # Los escaladores se ajustan SOLO con semanas <= este año (periodo de entrenamiento)
    scaler_last_year: int = 2022
    schema_change_year: int = 2022  # 2018–2021: esquema A; 2022–2025: esquema B


@dataclass
class SyntheticConfig:
    seed: int = 2026
    # --- Choque de sequía 2024 (tipo crisis Cutzamala). Parámetro configurable. ---
    drought_shock_2024: bool = True
    drought_start: str = "2024-02-05"
    drought_end: str = "2024-07-01"
    drought_magnitude: float = 0.55     # incremento máximo en log-tasa de faltas de agua
    # --- Proceso de faltas de agua (por 100 mil hab./semana, en log) ---
    faltas_base_log_rate: float = 1.6
    faltas_vuln_coef: float = 0.55
    faltas_season_amp: float = 0.45
    faltas_ar_phi: float = 0.75
    faltas_ar_sd: float = 0.18
    # --- Fugas ---
    fugas_base_log_rate: float = 1.4
    fugas_vuln_coef: float = 0.20
    fugas_season_amp: float = 0.15
    fugas_ar_phi: float = 0.6
    fugas_ar_sd: float = 0.15
    # --- Solicitudes de pipa ---
    pipas_base_log_rate: float = 1.1
    pipas_vuln_coef: float = 0.65
    pipas_season_amp: float = 0.25
    pipas_coef_faltas_lag1: float = 0.55   # faltas de agua preceden a las pipas
    pipas_coef_faltas_lag2: float = 0.20
    pipas_coef_fugas_lag1: float = 0.15
    pipas_ar_sd: float = 0.08
    # Sobredispersión: NegBin con parámetro de tamaño k (Var = mu + mu^2/k)
    nb_size_pipas: float = 12.0
    nb_size_faltas: float = 10.0
    nb_size_fugas: float = 15.0
    # Ruido administrativo
    frac_otras_codificaciones: float = 0.08   # registros de otros temas (drenaje, etc.)
    frac_alcaldia_sin_dato: float = 0.001     # registros sin alcaldía identificable
    frac_duplicados: float = 0.002            # folios duplicados (se deduplican en ETL)


@dataclass
class ModelConfig:
    seeds: tuple = (42, 43, 44, 45, 46)
    # GRU
    hidden_size: int = 16
    num_layers: int = 1
    lr: float = 1e-3
    batch_size: int = 16
    max_epochs: int = 200
    patience: int = 20
    # Poisson / Binomial Negativa (línea base)
    poisson_pipas_lags: tuple = (1, 2, 4, 52)
    poisson_operativas_lags: tuple = (1, 2)     # rezagos de faltas y fugas
    n_harmonics: int = 2                        # armónicos de semana del año
    naive_floor: float = 0.5                    # piso de mu para referencias naive (devianza finita)


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    time: TimeConfig = field(default_factory=TimeConfig)
    synth: SyntheticConfig = field(default_factory=SyntheticConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


CFG = Config()
