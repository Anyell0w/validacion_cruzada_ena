# %% [markdown]
# # 05 - Elegir la complejidad con scikit-learn (cross_validate)
# se recorre la profundidad del árbol de 1 a 15 y se comparan el error de
# entrenamiento y el de validación cruzada (k = 5, estratificada).
# Luego se compara el árbol elegido con una regresión logística.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from utils import FIGURAS, OBJETIVO, PREDICTORES, SEMILLA, TABLAS, cargar_datos, preprocesador

d = cargar_datos()
X, y = d[PREDICTORES], d[OBJETIVO]
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# %%
filas = []
for prof in range(1, 16):
    modelo = make_pipeline(preprocesador(), DecisionTreeClassifier(max_depth=prof, random_state=SEMILLA))
    r = cross_validate(modelo, X, y, cv=kf, return_train_score=True,
                       scoring=["neg_brier_score", "roc_auc"])
    filas.append({
        "profundidad": prof,
        "brier_ent": -r["train_neg_brier_score"].mean(),
        "brier_cv": -r["test_neg_brier_score"].mean(),
        "brier_cv_de": r["test_neg_brier_score"].std(),
        "auc_cv": r["test_roc_auc"].mean(),
    })
res = pd.DataFrame(filas)
print(res.round(4).to_string(index=False))
res.round(5).to_csv(TABLAS / "05_complejidad_cv.csv", index=False)

mejor = int(res.loc[res["brier_cv"].idxmin(), "profundidad"])
print("\nProfundidad con menor error de validación cruzada:", mejor)

# %% Figura: entrenamiento vs validación cruzada
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(res["profundidad"], res["brier_ent"], "o-", label="entrenamiento", color="#7F7F7F")
ax.plot(res["profundidad"], res["brier_cv"], "o-", label="validación cruzada (k=5)", color="#1F4E79")
ax.axvline(mejor, ls="--", color="#D9822B")
ax.set(xlabel="Profundidad del árbol (complejidad)", ylabel="Brier (MSE)",
       title="Error y complejidad - quema de residuos, Puno")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURAS / "05_error_vs_complejidad.png", dpi=150)
plt.show()

# %% Comparación de modelos sobre LOS MISMOS pliegues
modelos = {
    "Modelo nulo (prevalencia)": None,
    f"Árbol (profundidad {mejor})": make_pipeline(
        preprocesador(), DecisionTreeClassifier(max_depth=mejor, random_state=SEMILLA)),
    "Regresión logística": make_pipeline(
        preprocesador(), LogisticRegression(max_iter=2000)),
}
comp = []
for nombre, m in modelos.items():
    if m is None:   # el modelo nulo predice la prevalencia del entrenamiento
        e = [np.mean((y.iloc[v] - y.iloc[t].mean()) ** 2) for t, v in kf.split(X, y)]
        comp.append({"modelo": nombre, "brier_cv": np.mean(e), "de": np.std(e), "auc_cv": 0.5})
        continue
    r = cross_validate(m, X, y, cv=kf, scoring=["neg_brier_score", "roc_auc"])
    comp.append({"modelo": nombre, "brier_cv": -r["test_neg_brier_score"].mean(),
                 "de": r["test_neg_brier_score"].std(), "auc_cv": r["test_roc_auc"].mean()})
comp = pd.DataFrame(comp)
print(comp.round(4).to_string(index=False))
comp.round(5).to_csv(TABLAS / "05_comparacion_modelos.csv", index=False)
