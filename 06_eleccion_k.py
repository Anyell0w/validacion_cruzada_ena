# %% [markdown]
# # 06 - Elegir k: k = 2, 5, 10 y dejar uno fuera (LOOCV)

# %%
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_score
from sklearn.pipeline import make_pipeline

from utils import OBJETIVO, PREDICTORES, SEMILLA, TABLAS, cargar_datos, preprocesador

d = cargar_datos().sample(400, random_state=SEMILLA)
X, y = d[PREDICTORES], d[OBJETIVO]
modelo = make_pipeline(preprocesador(), LogisticRegression(max_iter=2000))

# %%
filas = []
for k in [2, 5, 10]:
    t0 = time.perf_counter()
    estim = [-cross_val_score(modelo, X, y, scoring="neg_brier_score",
                              cv=KFold(k, shuffle=True, random_state=r)).mean()
             for r in range(20)]
    seg = (time.perf_counter() - t0) / 20
    filas.append({"k": k, "CV_medio": np.mean(estim), "de_entre_barajados": np.std(estim),
                  "ajustes": k, "segundos": seg})

t0 = time.perf_counter()
loo = -cross_val_score(modelo, X, y, scoring="neg_brier_score", cv=LeaveOneOut()).mean()
filas.append({"k": "n (LOOCV)", "CV_medio": loo, "de_entre_barajados": 0.0,
              "ajustes": len(y), "segundos": time.perf_counter() - t0})

res = pd.DataFrame(filas)
print(res.round(4).to_string(index=False))
res.to_csv(TABLAS / "06_eleccion_k.csv", index=False)
print("\nLOOCV no depende del barajado, pero cuesta n ajustes; k = 5 o 10 es el equilibrio.")
