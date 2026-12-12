import numpy as np
import pandas as pd

from utils import DATOS_CRUDOS, DATOS_PROC, OBJETIVO, PREDICTORES

# Todo se lee como texto: la ENA codifica los vacíos con un espacio " "
crudo = pd.read_csv(DATOS_CRUDOS, dtype=str, low_memory=False)
print("Base nacional:", crudo.shape)

# %%
crudo = crudo.apply(lambda s: s.str.strip())          # " " -> ""
crudo = crudo.replace("", np.nan)

puno = crudo[(crudo["NOMBREDD"] == "PUNO") & (crudo["RESFIN"] == "1")].copy()
puno["ANIO"] = puno["ANIO"].astype(int)
puno = puno[puno["ANIO"] >= 2016]
puno = puno.dropna(subset=["P601_1"])
print("Puno, 2016-2025, completas:", puno.shape)

# %% Construcción de variables 0/1
def si(col, valor="1"):
    """1 si la columna toma el valor indicado; 0 en otro caso (incluye vacíos)."""
    return (puno[col] == valor).astype(int)

d = pd.DataFrame({
    "ANIO": puno["ANIO"],
    "PROVINCIA": puno["NOMBREPV"],
    "DISTRITO": puno["NOMBREPV"] + " - " + puno["NOMBREDI"],  # solo para 08_fuga
    OBJETIVO: si("P601_1"),
    "RC_ALIMENTO": si("P601_2"), "RC_BOTA": si("P601_3"), "RC_ABONO": si("P601_4"),
    "RC_CAMPO": si("P601_5"), "RC_OTRO": si("P601_6"),
    "RA_QUEMA": si("P602_1"), "RA_ENTIERRA": si("P602_2"), "RA_BOTA": si("P602_3"),
    "RA_ABONO": si("P602_4"), "RA_COMBUST": si("P602_5"), "RA_CAMPO": si("P602_6"),
    "MINA": si("P603"), "INFO_EST": si("P604"),
    "ALM_REFRIG": si("P606_1"), "ALM_INTEMP": si("P606_2"),
    "ALM_CUARTO": si("P606_3"), "ALM_NOADEC": si("P606_4"),
    "CONOCE_ID": si("P607"), "CERTIF": si("P608"),
    "SELVA": si("REGION", "3"),
})

# %% Controles de calidad
assert d[PREDICTORES + [OBJETIVO]].notna().all().all(), "Hay vacíos en el modelo"
print("Observaciones:", len(d))
print("Prevalencia de quema de residuos de cultivo:", round(d[OBJETIVO].mean(), 3))
print(d["ANIO"].value_counts().sort_index())

d.to_csv(DATOS_PROC, index=False)
print("Guardado en", DATOS_PROC)
