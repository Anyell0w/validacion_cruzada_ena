import runpy
from pathlib import Path

PASOS = [
    "01_carga_limpieza.py", "02_eda.py", "03_holdout.py", "04_kfold_desde_cero.py",
    "05_complejidad_cv.py", "06_eleccion_k.py", "07_variantes.py",
    "08_fuga_informacion.py", "09_modelo_final.py",
]
for paso in PASOS:
    print(f"\n{'=' * 70}\n>>> {paso}\n{'=' * 70}")
    runpy.run_path(str(Path(__file__).parent / paso), run_name="__main__")
