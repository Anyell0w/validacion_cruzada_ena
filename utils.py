"""
utils.py - Configuración común del proyecto
Validación cruzada aplicada a la ENA (INEI) - Puno, 2016-2025

Todos los scripts numerados importan este módulo, de modo que las rutas,
la semilla y la lista de variables se definen en un solo lugar.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---- Rutas ---------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DATOS_CRUDOS = RAIZ / "data" / "raw" / "FINAL_UNIFICADO.csv"
DATOS_PROC = RAIZ / "data" / "processed" / "ena_puno.csv"
FIGURAS = RAIZ / "outputs" / "figures"
TABLAS = RAIZ / "outputs" / "tables"
for carpeta in (DATOS_PROC.parent, FIGURAS, TABLAS):
    carpeta.mkdir(parents=True, exist_ok=True)

# ---- Reproducibilidad ----------------------------------------------------
SEMILLA = 2026

# ---- Problema ------------------------------------------------------------
# Variable respuesta: ¿el productor QUEMA / INCINERA los residuos de sus
# cultivos? (P601_1 de la ENA, Capítulo 600: Inocuidad agroalimentaria)
OBJETIVO = "QUEMA"

# Predictores binarios (0/1) construidos en 01_carga_limpieza.py
BINARIAS = [
    "RC_ALIMENTO",  # P601_2 residuos de cultivo como alimento animal
    "RC_BOTA",      # P601_3 bota los residuos de cultivo
    "RC_ABONO",     # P601_4 usa los residuos de cultivo como abono
    "RC_CAMPO",     # P601_5 deja los residuos de cultivo en el campo
    "RC_OTRO",      # P601_6 otro destino
    "RA_QUEMA",     # P602_1 quema residuos de animales
    "RA_ENTIERRA",  # P602_2 entierra residuos de animales
    "RA_BOTA",      # P602_3 bota residuos de animales
    "RA_ABONO",     # P602_4 usa estiércol como abono
    "RA_COMBUST",   # P602_5 usa estiércol como combustible (bosta)
    "RA_CAMPO",     # P602_6 deja residuos de animales en el campo
    "MINA",         # P603  minas en explotación cerca del predio
    "INFO_EST",     # P604  el Estado le informó sobre contaminación de alimentos
    "ALM_REFRIG",   # P606_1 guarda alimentos en lugar refrigerado
    "ALM_INTEMP",   # P606_2 guarda alimentos a la intemperie
    "ALM_CUARTO",   # P606_3 guarda alimentos en cuarto seguro y ventilado
    "ALM_NOADEC",   # P606_4 guarda alimentos en cuarto no adecuado
    "CONOCE_ID",    # P607  sabe que los alimentos deben estar identificados
    "CERTIF",       # P608  tiene certificación de calidad
    "SELVA",        # REGION = 3 (selva); 0 = sierra
]
NUMERICAS = ["ANIO"]
CATEGORICAS = ["PROVINCIA"]
PREDICTORES = BINARIAS + NUMERICAS + CATEGORICAS


def cargar_datos():
    """Lee la base procesada (generada por 01_carga_limpieza.py)."""
    if not DATOS_PROC.exists():
        raise FileNotFoundError(
            "No existe data/processed/ena_puno.csv. Ejecute primero 01_carga_limpieza.py"
        )
    return pd.read_csv(DATOS_PROC)


def preprocesador(escalar=True):
    """Transformaciones que APRENDEN de los datos.

    Se devuelven como un objeto de scikit-learn para meterlas dentro de un
    Pipeline: así se reajustan en cada pliegue y no hay fuga de información.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer([
        ("bin", "passthrough", BINARIAS),
        ("num", num, NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    ])


def brier(y, p):
    """Puntaje de Brier = MSE entre la respuesta 0/1 y la probabilidad predicha.

    Es el mismo MSE de la lectura, aplicado a un problema de clasificación.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((y - p) ** 2))
