# %% [markdown]
# # 02 - Análisis exploratorio
# ¿Cuántos productores de Puno queman los residuos de sus cultivos y dónde?
# El desbalance de clases y la estructura por provincia y año justifican,
# más adelante, la validación estratificada, la agrupada y la temporal.

# %%
import matplotlib.pyplot as plt
import pandas as pd

from utils import FIGURAS, OBJETIVO, TABLAS, BINARIAS, cargar_datos

d = cargar_datos()
print("n =", len(d), "| prevalencia =", round(d[OBJETIVO].mean(), 3))

# %% Prevalencia por año
por_anio = d.groupby("ANIO")[OBJETIVO].agg(["mean", "size"])
print(por_anio.round(3))

# %% Prevalencia por provincia
por_prov = d.groupby("PROVINCIA")[OBJETIVO].agg(["mean", "size"]).sort_values("mean")
print(por_prov.round(3))
por_prov.round(4).to_csv(TABLAS / "02_quema_por_provincia.csv")

# %% Asociación simple de cada predictor binario con la quema
asoc = pd.DataFrame({
    "quema_si_x=1": [d.loc[d[v] == 1, OBJETIVO].mean() for v in BINARIAS],
    "quema_si_x=0": [d.loc[d[v] == 0, OBJETIVO].mean() for v in BINARIAS],
    "frecuencia_x": [d[v].mean() for v in BINARIAS],
}, index=BINARIAS).round(3)
print(asoc.sort_values("quema_si_x=1", ascending=False))
asoc.to_csv(TABLAS / "02_asociacion_predictores.csv")

# %% Figura
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
(100 * por_anio["mean"]).plot(marker="o", ax=ax[0], color="#1F4E79")
ax[0].set(title="Quema de residuos de cultivo por año", xlabel="Año", ylabel="% de productores")
(100 * por_prov["mean"]).plot.barh(ax=ax[1], color="#D9822B")
ax[1].set(title="Quema por provincia (2016-2025)", xlabel="% de productores", ylabel="")
fig.tight_layout()
fig.savefig(FIGURAS / "02_eda_quema.png", dpi=150)
plt.show()
