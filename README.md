<div align="center">

# 🔁 Validación cruzada aplicada a la ENA
### ¿Qué productores de Puno queman los residuos de sus cultivos?

*Estimación honesta del error de generalización con datos reales de la Encuesta Nacional Agropecuaria (INEI)*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.1%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Positron](https://img.shields.io/badge/IDE-Positron-4B9CD3)](https://positron.posit.co/)
[![Datos](https://img.shields.io/badge/Datos-ENA%20INEI-C8102E)](https://proyectos.inei.gob.pe/microdatos/)
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24371365-1682D4?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.24371365)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)
[![Reproducible](https://img.shields.io/badge/reproducible-semilla%202026-success)](#-reproducibilidad)

**Ciencia de Datos 2026-II** · Escuela Profesional de Ingeniería Estadística e Informática (FINESI) · Universidad Nacional del Altiplano – Puno

[Video de la exposición](#-video) · [Inicio rápido](#-inicio-rápido) · [Resultados](#-resultados) · [Reproducibilidad](#-reproducibilidad)

</div>

---

## 📑 Contenido

- [Resumen](#-resumen)
- [Video](#-video)
- [Pregunta y datos](#-pregunta-y-datos)
- [Metodología](#-metodología)
- [Inicio rápido](#-inicio-rápido)
- [Estructura del repositorio](#-estructura-del-repositorio)
- [Flujo de análisis](#-flujo-de-análisis)
- [Resultados](#-resultados)
- [Reproducibilidad](#-reproducibilidad)
- [Solución de problemas](#-solución-de-problemas)
- [Cómo citar](#-cómo-citar)
- [Autor y licencia](#-autor-y-licencia)

---

## 🧭 Resumen

La quema de rastrojos en el altiplano contamina el aire, empobrece el suelo y aumenta el riesgo de incendios. Este repositorio construye un modelo que estima la **probabilidad de que un productor de Puno queme o incinere los residuos de sus cultivos** y, sobre todo, responde la pregunta central del tema del curso:

> **¿Cuánto se equivocará el modelo con productores que nunca vio?**

Para responderla se comparan la partición simple (*holdout*), la validación cruzada de *k* pliegues programada desde cero, LOOCV y sus variantes estratificada, agrupada, temporal y anidada, además de una demostración de **fuga de información**.

| | |
|---|---|
| 🗂️ **Fuente** | ENA 2014–2025, Capítulo 600 *Inocuidad agroalimentaria* (INEI) |
| 📍 **Ámbito** | Departamento de Puno, 13 provincias, 109 distritos |
| 👩‍🌾 **Unidad** | Productor agropecuario (encuesta completa) |
| 🔢 **Observaciones** | 13 776 productores, 2016–2025 |
| 🎯 **Respuesta** | `P601_1`: quema / incinera residuos de cultivos (8,2 % = sí) |
| 📏 **Métrica** | Puntaje de Brier (MSE de probabilidades) y AUC |
| 🏆 **Modelo elegido** | Árbol de decisión, profundidad 7 — Brier CV(5) = 0,0635 |

---

## 🎥 Video

> [!IMPORTANT]
> Exposición completa (15–20 min) con explicación de las diapositivas y ejecución del código en Positron:
> **▶️ [Ver en YouTube](https://youtube.com/REEMPLAZAR-ENLACE)**

---

## ❓ Pregunta y datos

### Variable respuesta

`QUEMA = 1` si el productor respondió que **quema o incinera** los residuos de sus cultivos (`P601_1`), `0` en otro caso.

### Predictores

<details>
<summary><b>Ver los 22 predictores (y la variable de distrito) con su pregunta de origen</b></summary>

| Variable | Origen ENA | Descripción |
|---|---|---|
| `RC_ALIMENTO` | P601_2 | Usa residuos de cultivo como alimento para animales |
| `RC_BOTA` | P601_3 | Bota los residuos de cultivo |
| `RC_ABONO` | P601_4 | Usa los residuos de cultivo como abono |
| `RC_CAMPO` | P601_5 | Deja los residuos de cultivo en el campo |
| `RC_OTRO` | P601_6 | Otro destino de residuos de cultivo |
| `RA_QUEMA` | P602_1 | Quema residuos de animales de crianza |
| `RA_ENTIERRA` | P602_2 | Entierra residuos de animales |
| `RA_BOTA` | P602_3 | Bota residuos de animales |
| `RA_ABONO` | P602_4 | Usa el estiércol como abono |
| `RA_COMBUST` | P602_5 | Usa el estiércol como combustible (bosta) |
| `RA_CAMPO` | P602_6 | Deja residuos de animales en el campo |
| `MINA` | P603 | Minas en explotación cerca del predio |
| `INFO_EST` | P604 | Alguna entidad del Estado le informó sobre contaminación de alimentos |
| `ALM_REFRIG` | P606_1 | Guarda alimentos en lugar refrigerado |
| `ALM_INTEMP` | P606_2 | Guarda alimentos a la intemperie |
| `ALM_CUARTO` | P606_3 | Guarda alimentos en cuarto seguro y ventilado |
| `ALM_NOADEC` | P606_4 | Guarda alimentos en cuarto no adecuado |
| `CONOCE_ID` | P607 | Sabe que los alimentos deben estar identificados |
| `CERTIF` | P608 | Cuenta con certificación de calidad |
| `SELVA` | REGION | Región natural selva (0 = sierra) |
| `ANIO` | ANIO | Año de la encuesta (estandarizado) |
| `PROVINCIA` | NOMBREPV | Provincia (codificación *one-hot*) |
| `DISTRITO` | NOMBREDI | Solo en `08_fuga_informacion.py` |

</details>

### Criterios de limpieza

1. Departamento de **Puno** y encuestas **completas** (`RESFIN = 1`).
2. Años **2016–2025**: en 2014–2015 las opciones de P601/P602 no son comparables.
3. Se eliminan registros sin respuesta en `P601` (capítulo omitido).
4. `CODIGO` (gran productor) no se usa: en Puno es constante.

---

## 🔬 Metodología

El **puntaje de Brier** es el mismo error cuadrático medio de la lectura, aplicado a una respuesta binaria:

$$
\text{Brier} = \frac{1}{m}\sum_{i=1}^{m}\left(y_i - \hat p_i\right)^2,
\qquad
CV_{(k)} = \frac{1}{k}\sum_{j=1}^{k}\text{Brier}_j
$$

La complejidad del modelo, equivalente al grado del polinomio de la lectura, es la **profundidad del árbol de decisión**.

| Técnica | Script | Qué responde |
|---|---|---|
| Holdout 70/30 | `03` | ¿Cuánto cambia el error según la partición? |
| *k*-fold desde cero | `04` | Implementación con NumPy, paso a paso |
| `cross_validate` | `05` | ¿Qué profundidad generaliza mejor? |
| *k* = 2, 5, 10 y LOOCV | `06` | Sesgo, varianza y costo de cómputo |
| Estratificada | `07` | Conservar el 8 % de quema en cada pliegue |
| Agrupada (provincia) | `07` | ¿Generaliza a una provincia no vista? |
| Temporal | `07` | ¿Predice el año siguiente? |
| Anidada 5 × 5 | `07` | Error honesto tras elegir hiperparámetros |
| Fuga de información | `08` | Transformaciones dentro vs. fuera del `Pipeline` |

> [!NOTE]
> Toda transformación que aprende de los datos (estandarización, *one-hot*, codificación por objetivo) vive dentro de un `Pipeline` de scikit-learn, de modo que se reajusta en cada pliegue.

---

## 🚀 Inicio rápido

```bash
# 1. Clonar
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>

# 2. Entorno virtual
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Dependencias
pip install -r requirements.txt

# 4. Ejecutar todo el flujo (≈ 30 s)
python run_all.py
```

<details>
<summary><b>💻 Ejecutar en Positron</b></summary>

1. **File → Open Folder…** y elegir la carpeta del repositorio.
2. En la barra superior, seleccionar el intérprete de `.venv` (*Python: Select Interpreter*).
3. Abrir `01_carga_limpieza.py` y ejecutarlo completo (`Ctrl+Shift+Enter`).
4. Ejecutar los demás scripts en orden, celda por celda (`Ctrl+Enter` sobre cada bloque `# %%`).
5. Las figuras aparecen en el panel **Plots** y se guardan en `outputs/figures/`.

</details>

<details>
<summary><b>📦 Si el CSV no está en <code>data/raw/</code></b></summary>

Descargue `FINAL_UNIFICADO.csv` desde [Zenodo](https://doi.org/10.5281/zenodo.24371365), guárdelo en `data/raw/` y verifique su integridad:

```bash
md5sum data/raw/FINAL_UNIFICADO.csv     # Windows: certutil -hashfile data\raw\FINAL_UNIFICADO.csv MD5
# esperado: b3375764c88669302a3b27c4b6763dc5
```

</details>

---

## 🗂️ Estructura del repositorio

```text
.
├── 📄 README.md
├── 📄 requirements.txt           # dependencias
├── 📄 LICENSE
├── ⚙️  utils.py                   # rutas, semilla, variables y preprocesamiento comunes
├── ▶️  run_all.py                 # ejecuta los 9 pasos en orden
│
├── 01_carga_limpieza.py          # ENA → Puno 2016-2025 → variables 0/1
├── 02_eda.py                     # prevalencia por año y provincia
├── 03_holdout.py                 # 5 particiones 70/30
├── 04_kfold_desde_cero.py        # CV k=5 con NumPy
├── 05_complejidad_cv.py          # profundidad 1-15: entrenamiento vs. CV
├── 06_eleccion_k.py              # k = 2, 5, 10 y LOOCV
├── 07_variantes.py               # estratificada, agrupada, temporal, anidada
├── 08_fuga_informacion.py        # codificación del distrito con y sin fuga
├── 09_modelo_final.py            # reentrenamiento e interpretación
│
├── data/
│   ├── raw/                      # FINAL_UNIFICADO.csv (ENA, INEI) + README
│   └── processed/                # ena_puno.csv (se genera; no se versiona)
└── outputs/
    ├── figures/                  # 02_eda_quema.png, 05_error_vs_complejidad.png, 09_importancia.png
    └── tables/                   # resultados en CSV de cada paso
```

---

## 🔄 Flujo de análisis

```mermaid
flowchart LR
    A[(ENA 2014-2025<br/>306 966 registros)] --> B[01 Limpieza<br/>Puno 2016-2025<br/>n = 13 776]
    B --> C[02 EDA]
    C --> D[03 Holdout 70/30]
    D --> E[04 k-fold<br/>desde cero]
    E --> F[05 Elegir<br/>profundidad]
    F --> G[06 Elegir k<br/>y LOOCV]
    G --> H[07 Variantes<br/>estratificada · agrupada<br/>temporal · anidada]
    H --> I[08 Fuga de<br/>información]
    I --> J[09 Modelo final<br/>reentrenado]
```

---

## 📊 Resultados

### Error y complejidad

<p align="center">
  <img src="outputs/figures/05_error_vs_complejidad.png" width="680" alt="Brier de entrenamiento y de validación cruzada según la profundidad del árbol">
</p>

El error de **entrenamiento** baja siempre (de 0,075 a 0,027), mientras que el de **validación cruzada** alcanza su mínimo en la **profundidad 7** y luego sube: a partir de ahí el árbol memoriza el ruido.

### Comparación de esquemas de validación

| Esquema | Brier medio | D. E. | Lectura |
|---|:---:|:---:|---|
| Modelo nulo (prevalencia) | 0,0756 | — | Referencia mínima |
| Holdout 70/30, n = 13 776 | 0,0686 – 0,0715 | — | Estable con muchos datos |
| Holdout 70/30, n = 300 | 0,0876 – 0,1376 | — | Muy inestable con pocos datos |
| KFold (*k* = 10) | 0,0637 | 0,0019 | — |
| StratifiedKFold (*k* = 10) | **0,0636** | 0,0040 | Conserva el 8,2 % en cada pliegue |
| GroupKFold (provincia) | 0,0686 | 0,0303 | Generalizar a otra provincia cuesta más |
| Temporal (año siguiente) | 0,0816 | 0,0320 | La quema disminuyó después de 2019 |
| Anidada 5 × 5 | 0,0642 | 0,0020 | Error honesto del procedimiento |

### Modelos

| Modelo | Brier CV(5) | AUC CV(5) |
|---|:---:|:---:|
| Nulo | 0,0756 | 0,500 |
| Regresión logística | 0,0714 | 0,712 |
| **Árbol, profundidad 7** | **0,0635** | **0,747** |

### Fuga de información

| Codificación del distrito | Brier | AUC |
|---|:---:|:---:|
| ❌ Calculada con toda la base (fuga) | 0,0715 | 0,722 |
| ✅ Dentro del `Pipeline` | 0,0728 | 0,693 |

> [!WARNING]
> La versión con fuga parece mejor, pero ese rendimiento no se repetiría con productores nuevos.

### Hallazgos para Puno

<p align="center">
  <img src="outputs/figures/02_eda_quema.png" width="760" alt="Quema de residuos de cultivo por año y por provincia">
</p>

- 🔥 La quema afecta al **8,2 %** de los productores y bajó de 10–15 % (2016–2019) a 4–8 % (2022–2025).
- 📍 **Carabaya (14,5 %)**, **Sandia (12,8 %)** y **Azángaro (11,5 %)** concentran la mayor quema; Lampa y El Collao, la menor.
- 🧠 Las variables más importantes del modelo final son el año, dejar los residuos en el campo, usarlos como abono y la provincia.

> [!CAUTION]
> Los resultados describen asociaciones en una encuesta transversal y no deben interpretarse como efectos causales. No se usan los factores de expansión de la ENA, por lo que las prevalencias corresponden a la muestra.

---

## ♻️ Reproducibilidad

| Elemento | Detalle |
|---|---|
| 🎲 Semilla | `SEMILLA = 2026` en `utils.py` (particiones, barajados y árboles) |
| 🧾 Datos | `FINAL_UNIFICADO.csv` · MD5 `b3375764c88669302a3b27c4b6763dc5` · [Zenodo](https://doi.org/10.5281/zenodo.24371365) |
| 🐍 Versiones probadas | Python 3.13 · NumPy 2.5 · pandas 3.0 · scikit-learn 1.9 · matplotlib 3.11 |
| ⏱️ Tiempo total | ≈ 30 s en un portátil de 2 núcleos |
| 📁 Salidas esperadas | 3 figuras y 8 tablas en `outputs/` |
| 🔒 Sin fuga | Todo preprocesamiento dentro de `Pipeline` |

<details>
<summary><b>✅ Verificar que la reproducción fue correcta</b></summary>

Tras `python run_all.py`, estos valores deben coincidir:

| Script | Valor esperado |
|---|---|
| `01_carga_limpieza.py` | `Observaciones: 13776` · prevalencia `0.082` |
| `03_holdout.py` | Brier del modelo nulo `0.0756` |
| `04_kfold_desde_cero.py` | profundidad 7 → `CV(5) = 0.0637` |
| `05_complejidad_cv.py` | profundidad elegida `7` |
| `07_variantes.py` | anidada `0.0642` |
| `08_fuga_informacion.py` | AUC `0.722` (con fuga) y `0.693` (sin fuga) |

Diferencias en la cuarta cifra decimal pueden aparecer con versiones muy distintas de scikit-learn.

</details>

---

## 🛠️ Solución de problemas

<details>
<summary><code>FileNotFoundError: No existe data/processed/ena_puno.csv</code></summary>

Ejecute primero `python 01_carga_limpieza.py`; los demás scripts leen la base procesada.
</details>

<details>
<summary><code>ModuleNotFoundError: No module named 'utils'</code></summary>

Ejecute los scripts desde la **raíz del repositorio** (en Positron, abra la carpeta del proyecto, no un archivo suelto).
</details>

<details>
<summary>Las figuras no se muestran</summary>

En terminal sin entorno gráfico, las figuras igual se guardan en `outputs/figures/`. Para evitar ventanas: `MPLBACKEND=Agg python run_all.py`.
</details>

---

## 📚 Cómo citar

```bibtex
@misc{zamora2026cvena,
  author       = {Zamora Valencia, Angello Marcelo},
  title        = {Validación cruzada aplicada a la ENA: quema de residuos agrícolas en Puno},
  year         = {2026},
  howpublished = {\url{https://github.com/<usuario>/<repositorio>}},
  note         = {Ciencia de Datos 2026-II, FINESI -- UNA Puno}
}
```

**Datos:** Instituto Nacional de Estadística e Informática (INEI). *Encuesta Nacional Agropecuaria 2014–2025, Capítulo 600*. Copia: [doi:10.5281/zenodo.24371365](https://doi.org/10.5281/zenodo.24371365).

**Material del curso:** Torres Cruz, F. (2026). *Validación cruzada*. Ciencia de Datos 2026-II, FINESI – UNA Puno.

---

## 👤 Autor y licencia

**Angello Marcelo Zamora Valencia** · Código 231983
Escuela Profesional de Ingeniería Estadística e Informática · Universidad Nacional del Altiplano – Puno

- 💻 Código: [MIT](LICENSE)
- 📊 Datos: ENA – INEI, uso académico citando la fuente

<div align="center">
<sub>Hecho en Puno, Perú 🇵🇪 · 2026</sub>
</div>
