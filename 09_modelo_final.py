# %% [markdown]
# # 09 - Flujo completo y modelo final
# 1. Definir candidatos  2. Validación cruzada  3. Elegir el de menor error
# 4. Reentrenar con TODAS las observaciones e interpretar.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from utils import FIGURAS, OBJETIVO, PREDICTORES, SEMILLA, TABLAS, cargar_datos, preprocesador

d = cargar_datos()
X, y = d[PREDICTORES], d[OBJETIVO]
kf = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)

# %% 1-3. Elegir la profundidad por validación cruzada
cv = {p: -cross_val_score(make_pipeline(preprocesador(),
                                        DecisionTreeClassifier(max_depth=p, random_state=SEMILLA)),
                          X, y, cv=kf, scoring="neg_brier_score").mean()
      for p in range(1, 13)}
mejor = min(cv, key=cv.get)
print("Profundidad elegida:", mejor, "| CV(5) =", round(cv[mejor], 4))

# %% 4. Reentrenar con todos los datos
final = make_pipeline(preprocesador(), DecisionTreeClassifier(max_depth=mejor, random_state=SEMILLA))
final.fit(X, y)
nombres = final[0].get_feature_names_out()
nombres = [n.split("__")[-1] for n in nombres]

importancia = (pd.Series(final[-1].feature_importances_, index=nombres)
               .sort_values(ascending=False))
importancia = importancia[importancia > 0]
print(importancia.round(3))
importancia.round(4).to_csv(TABLAS / "09_importancia_variables.csv")

print(export_text(final[-1], feature_names=nombres, max_depth=3))

# %% Figura de importancia
fig, ax = plt.subplots(figsize=(7, 4))
importancia.head(10).iloc[::-1].plot.barh(ax=ax, color="#2A9D8F")
ax.set(title=f"Árbol final (profundidad {mejor}): importancia de variables",
       xlabel="Reducción de impureza")
fig.tight_layout()
fig.savefig(FIGURAS / "09_importancia.png", dpi=150)
plt.show()

# %% Probabilidad predicha de quema por provincia (modelo final)
d["p_quema"] = final.predict_proba(X)[:, 1]
tabla = d.groupby("PROVINCIA")[[OBJETIVO, "p_quema"]].mean().sort_values("p_quema", ascending=False)
print((100 * tabla).round(1))
tabla.round(4).to_csv(TABLAS / "09_quema_observada_predicha_provincia.csv")
