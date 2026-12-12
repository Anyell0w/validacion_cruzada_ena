# %% [markdown]
# # 07 - Variantes de la validación cruzada
#   a) Estratificada : la quema es poco frecuente (~8 %); cada pliegue debe
#                      conservar esa proporción.
#   b) Agrupada      : productores de una misma provincia comparten clima y
#                      costumbres; ¿el modelo generaliza a una provincia nueva?
#   c) Temporal      : se entrena con años pasados y se valida con el siguiente.
#   d) Anidada       : un ciclo interno elige la profundidad y uno externo
#                      estima el error de todo el procedimiento.

# %%
import numpy as np
import pandas as pd
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold,
                                     StratifiedKFold, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from utils import OBJETIVO, PREDICTORES, SEMILLA, TABLAS, brier, cargar_datos, preprocesador

d = cargar_datos().reset_index(drop=True)
X, y = d[PREDICTORES], d[OBJETIVO]
PROF = 7  # profundidad de referencia (ver resultado de 05_complejidad_cv.py)


def arbol(prof=PROF):
    return Pipeline([("prep", preprocesador()),
                     ("arbol", DecisionTreeClassifier(max_depth=prof, random_state=SEMILLA))])


def cv(esquema, **kw):
    s = -cross_val_score(arbol(), X, y, cv=esquema, scoring="neg_brier_score", **kw)
    return s.mean(), s.std()

resumen = []

# %% a) Estratificada vs. simple: proporción de quema en cada pliegue de validación
for nombre, esq in [("KFold", KFold(10, shuffle=True, random_state=SEMILLA)),
                    ("StratifiedKFold", StratifiedKFold(10, shuffle=True, random_state=SEMILLA))]:
    prop = [y.iloc[v].mean() for _, v in esq.split(X, y)]
    m, s = cv(esq)
    print(f"{nombre:16s} % quema por pliegue: {np.round(100 * np.array(prop), 1)}")
    resumen.append({"esquema": nombre, "brier_cv": m, "de": s})

# %% b) Agrupada por provincia (13 grupos)
gkf = GroupKFold(n_splits=13)       # cada provincia se valida una vez, sin verse al entrenar
m, s = cv(gkf, groups=d["PROVINCIA"])
resumen.append({"esquema": "GroupKFold (provincia)", "brier_cv": m, "de": s})
por_prov = []
for ent, val in gkf.split(X, y, groups=d["PROVINCIA"]):
    mod = arbol().fit(X.iloc[ent], y.iloc[ent])
    por_prov.append({"provincia_validada": d.loc[val[0], "PROVINCIA"],
                     "brier": brier(y.iloc[val], mod.predict_proba(X.iloc[val])[:, 1])})
print(pd.DataFrame(por_prov).sort_values("brier").round(4).to_string(index=False))

# %% c) Temporal: entrenar con el pasado y validar con el año siguiente
anios = sorted(d["ANIO"].unique())
temporal = []
for i in range(2, len(anios)):                     # al menos dos años de historia
    ent = d.index[d["ANIO"] < anios[i]]
    val = d.index[d["ANIO"] == anios[i]]
    mod = arbol().fit(X.loc[ent], y.loc[ent])
    temporal.append({"entrena": f"{anios[0]}-{anios[i - 1]}", "valida": anios[i],
                     "brier": brier(y.loc[val], mod.predict_proba(X.loc[val])[:, 1])})
temporal = pd.DataFrame(temporal)
print(temporal.round(4).to_string(index=False))
resumen.append({"esquema": "Temporal (año siguiente)", "brier_cv": temporal["brier"].mean(),
                "de": temporal["brier"].std(ddof=0)})

# %% d) Anidada: interno elige profundidad, externo estima el error
interno = StratifiedKFold(5, shuffle=True, random_state=1)
externo = StratifiedKFold(5, shuffle=True, random_state=2)
busqueda = GridSearchCV(arbol(), {"arbol__max_depth": list(range(1, 13))},
                        cv=interno, scoring="neg_brier_score")
s = -cross_val_score(busqueda, X, y, cv=externo, scoring="neg_brier_score")
resumen.append({"esquema": "Anidada (5x5)", "brier_cv": s.mean(), "de": s.std()})

busqueda.fit(X, y)   # el mejor valor "no anidado" es optimista: también eligió con esos datos
print("Profundidad elegida con todos los datos:", busqueda.best_params_["arbol__max_depth"])
print("Brier no anidado (optimista):", round(-busqueda.best_score_, 4))
print("Brier anidado (honesto)     :", round(s.mean(), 4))

# %%
resumen = pd.DataFrame(resumen)
print(resumen.round(4).to_string(index=False))
resumen.round(5).to_csv(TABLAS / "07_variantes.csv", index=False)
