# %% [markdown]
# # 04 - Validación cruzada de k pliegues desde cero (NumPy)
# Réplica del Ejemplo 1 de la lectura, aplicada a la ENA:
#   1. se barajan los índices y se forman k = 5 pliegues;
#   2. en cada iteración se entrena con k-1 pliegues y se valida con el restante;
#   3. CV(k) = promedio de los k errores.
# Se comparan tres complejidades (profundidad del árbol 1, 7 y 20),
# equivalentes a los polinomios de grado 1, 3 y 10 de la lectura.

# %%
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from utils import OBJETIVO, PREDICTORES, SEMILLA, brier, cargar_datos, preprocesador

d = cargar_datos()
X, y = d[PREDICTORES], d[OBJETIVO].to_numpy()
n = len(y)

rng = np.random.default_rng(SEMILLA)
pliegues = np.array_split(rng.permutation(n), 5)   # pliegues fijos para todos los modelos


def cv_kfold(profundidad):
    errores = []
    for val in pliegues:                               # cada pliegue valida una vez
        ent = np.setdiff1d(np.arange(n), val)          # el resto entrena
        modelo = make_pipeline(
            preprocesador(),
            DecisionTreeClassifier(max_depth=profundidad, random_state=SEMILLA),
        )
        modelo.fit(X.iloc[ent], y[ent])                # ajuste SOLO con entrenamiento
        p = modelo.predict_proba(X.iloc[val])[:, 1]    # predice el pliegue de validación
        errores.append(brier(y[val], p))               # MSE (Brier) del pliegue
    return np.array(errores)

# %%
for prof in [1, 7, 20]:
    e = cv_kfold(prof)
    print(f"profundidad {prof:>2}: MSE_i = {np.round(e, 4)}  ->  CV(5) = {e.mean():.4f}  (de = {e.std():.4f})")
