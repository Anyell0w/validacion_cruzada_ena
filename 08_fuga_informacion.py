# %% [markdown]
# # 08 - Fuga de información 
# Toda transformación que aprende de los datos debe ajustarse DENTRO de cada
# pliegue. Aquí la transformación es una "codificación por objetivo" del
# DISTRITO: se reemplaza cada distrito por su tasa de quema.
#
#   Incorrecto: la tasa se calcula con TODA la base y luego se hace la CV
#               -> el pliegue de validación ya "contó" sus propias respuestas.
#   Correcto  : la tasa se calcula solo con los pliegues de entrenamiento,
#               dentro de un Pipeline.

# %%
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import OBJETIVO, SEMILLA, cargar_datos

d = cargar_datos()
y = d[OBJETIVO]
kf = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
metricas = ["neg_brier_score", "roc_auc"]


class TasaPorDistrito(BaseEstimator, TransformerMixin):
    """Reemplaza el distrito por su tasa de quema (aprendida en fit)."""

    def fit(self, X, y):
        tabla = (y.groupby(X["DISTRITO"].to_numpy()).agg(["sum", "count"]))
        self.global_ = y.mean()
        # suavizado: distritos con pocos productores se acercan a la media global
        self.tasa_ = (tabla["sum"] + 10 * self.global_) / (tabla["count"] + 10)
        return self

    def transform(self, X):
        t = X["DISTRITO"].map(self.tasa_).fillna(self.global_)
        return np.log(t / (1 - t)).to_frame("logit_tasa")


# %% INCORRECTO: codificar con toda la base y luego validar
X_fuga = TasaPorDistrito().fit(d[["DISTRITO"]], y).transform(d[["DISTRITO"]])
r_mal = cross_validate(make_pipeline(StandardScaler(), LogisticRegression()),
                       X_fuga, y, cv=kf, scoring=metricas)

# %% CORRECTO: la codificación vive dentro del Pipeline y se reajusta en cada pliegue
r_bien = cross_validate(make_pipeline(TasaPorDistrito(), StandardScaler(), LogisticRegression()),
                        d[["DISTRITO"]], y, cv=kf, scoring=metricas)

for nombre, r in [("Con fuga (incorrecto)", r_mal), ("Sin fuga (Pipeline)", r_bien)]:
    print(f"{nombre:22s} Brier = {-r['test_neg_brier_score'].mean():.4f}   "
          f"AUC = {r['test_roc_auc'].mean():.3f}")
print("\nLa versión con fuga parece mejor, pero ese error no se repetirá con datos nuevos.")
