# Validación cruzada aplicada a la ENA: quema de residuos agrícolas en Puno

**Curso:** Ciencia de Datos 2026-II · FINESI – UNA Puno
**Tema:** Validación cruzada (holdout, k pliegues, LOOCV, estratificada, agrupada, temporal, anidada, fuga de información)
**Autor:** Angello Marcelo Zamora Valencia (código 231983)

## Problema

En el altiplano, la quema de rastrojos contamina el aire y empobrece el suelo. Con la
**Encuesta Nacional Agropecuaria (ENA, INEI), Capítulo 600**, se construye un modelo que
estima la probabilidad de que un productor de **Puno** queme o incinere los residuos de sus
cultivos (P601_1), a partir de sus otras prácticas de manejo de residuos, almacenamiento de
alimentos, información recibida del Estado, provincia y año.

La pregunta metodológica es la del curso: **¿cuánto se equivocará el modelo con productores
que no vio?** Para responderla se usa validación cruzada.

- Datos: 13 776 productores de Puno, encuestas completas, 2016–2025 (2014–2015 se excluyen
  porque las opciones de P601/P602 no son comparables).
- Prevalencia de quema: 8,2 % (clases desbalanceadas).
- Métrica principal: **puntaje de Brier** = MSE entre la respuesta 0/1 y la probabilidad
  predicha (el mismo MSE de la lectura). Complementaria: AUC.

## Estructura

| Script | Etapa | Diapositivas |
|---|---|---|
| `utils.py` | Rutas, semilla, variables y preprocesamiento comunes | — |
| `01_carga_limpieza.py` | Carga de la ENA, filtro Puno 2016–2025, variables 0/1 | — |
| `02_eda.py` | Prevalencia de quema por año y provincia | — |
| `03_holdout.py` | Cinco particiones 70/30: inestabilidad del holdout | 5–6 |
| `04_kfold_desde_cero.py` | CV de 5 pliegues programada con NumPy | 7–8 |
| `05_complejidad_cv.py` | Profundidad del árbol 1–15: entrenamiento vs. CV | 3–4, 14 |
| `06_eleccion_k.py` | k = 2, 5, 10 y LOOCV: sesgo, varianza y costo | 9–10 |
| `07_variantes.py` | Estratificada, agrupada por provincia, temporal, anidada | 11–13, 15 |
| `08_fuga_informacion.py` | Codificación del distrito con y sin fuga | 16 |
| `09_modelo_final.py` | Flujo completo y reentrenamiento final | 17 |
| `run_all.py` | Ejecuta todo en orden | — |

Salidas en `outputs/figures/` y `outputs/tables/`.

## Reproducción

Requisitos: Python 3.10 o superior.

```bash
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

En **Positron**: *File → Open Folder* con la carpeta del repositorio, seleccionar el intérprete
de `.venv` y ejecutar cada script completo o celda por celda (marcas `# %%`, Ctrl+Enter).
Siempre ejecutar primero `01_carga_limpieza.py`.

Los datos crudos están en `data/raw/FINAL_UNIFICADO.csv`; también en Zenodo:
https://doi.org/10.5281/zenodo.24371365

## Resultados principales (semilla 2026)

| Resultado | Valor |
|---|---|
| Brier del modelo nulo (predecir siempre 8,2 %) | 0,0756 |
| Holdout 70/30, 5 particiones, n = 13 776 | 0,0686 – 0,0715 |
| Holdout 70/30, 5 particiones, n = 300 | 0,0876 – 0,1376 |
| Profundidad elegida por CV(5) | 7 (Brier 0,0635; AUC 0,747) |
| Regresión logística, CV(5) | Brier 0,0714; AUC 0,712 |
| CV agrupada por provincia | 0,0686 (peor: Carabaya 0,128) |
| CV temporal (año siguiente) | 0,0816 |
| CV anidada 5×5 | 0,0642 |
| Codificación de distrito con fuga / sin fuga (AUC) | 0,722 / 0,693 |

**Interpretación.** El error de entrenamiento baja siempre con la profundidad, pero el de
validación cruzada alcanza su mínimo en 7 y luego sube: sobreajuste. La validación agrupada
y la temporal dan errores mayores que la k-fold común, porque predecir una provincia o un año
que el modelo no vio es más difícil (la quema bajó de 10–15 % en 2016–2019 a 4–8 % en
2022–2025). Carabaya, Sandia y Azángaro concentran la mayor probabilidad de quema.

## Licencia

Código: MIT. Datos: ENA–INEI, uso académico con cita de la fuente.
