# %% [markdown]
# # 03 - Partición simple (holdout 70/30) y su inestabilidad
# Diapositivas 5-6: con una sola partición, el error estimado depende del azar.
# Se repite la partición 70/30 cinco veces con el mismo modelo
# (árbol de decisión de profundidad 4) y se compara el Brier (MSE) de validación:
#   a) con todos los productores de Puno (~13 800);
#   b) con una muestra pequeña de 300 productores (tamaño típico de un
#      estudio local, p. ej. un solo distrito).

# %%
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from utils import OBJETIVO, PREDICTORES, SEMILLA, brier, cargar_datos, preprocesador

d = cargar_datos()
y_todo = d[OBJETIVO].to_numpy()

# Error de referencia: predecir siempre la prevalencia (modelo "nulo")
p0 = y_todo.mean()
print("Brier del modelo nulo:", round(brier(y_todo, np.full(len(y_todo), p0)), 4))


def cinco_holdouts(datos, etiqueta):
    X, y = datos[PREDICTORES], datos[OBJETIVO].to_numpy()
    errores = []
    for semilla in range(5):
        X_ent, X_val, y_ent, y_val = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=SEMILLA + semilla
        )
        modelo = make_pipeline(preprocesador(),
                               DecisionTreeClassifier(max_depth=4, random_state=SEMILLA))
        modelo.fit(X_ent, y_ent)                      # se ajusta solo con el 70 %
        p_val = modelo.predict_proba(X_val)[:, 1]     # se evalúa en el 30 % no visto
        errores.append(brier(y_val, p_val))
    errores = np.array(errores)
    print(f"\n{etiqueta}: n = {len(y)}")
    print("  Brier de validación en 5 particiones:", np.round(errores, 4))
    print(f"  Rango {errores.min():.4f} - {errores.max():.4f}  "
          f"(el máximo es {errores.max() / errores.min():.2f} veces el mínimo)")
    return errores

# %%
cinco_holdouts(d, "a) Todos los productores")
cinco_holdouts(d.sample(300, random_state=SEMILLA), "b) Muestra de 300 productores")
print("\nConclusión: con una sola partición el error depende del azar, y la "
      "dependencia es mayor cuanto menos datos hay.")
