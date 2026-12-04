# Hito 2 — Paralelización en Memoria Compartida (`CPU`)

Documentación técnica y guía de reproducción del **Hito 2** del Proyecto Integrador de Cómputo Paralelo (`6BM1`, Equipo 04), tomando como línea base intacta `proyecto/V1_secuencial.py`.

---

## 1. Entorno de Hardware y Software

- **CPU:** AMD Ryzen 5 3600 (6 núcleos físicos / 12 hilos lógicos, caché L3 de 32 MiB).
- **Memoria RAM:** 31 GiB DDR4.
- **Sistema Operativo:** Ubuntu 24.04.5 LTS.
- **Dependencias de Python:**
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `xgboost`
  - `threadpoolctl`
  - `matplotlib`

Instalación en un entorno virtual limpio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn xgboost threadpoolctl matplotlib
```

### Prevención de *Oversubscription*

Para garantizar que cada *worker* utilice exactamente **1 hilo interno** en rutinas numéricas (`OpenBLAS`, `OpenMP`, `MKL`, `NumExpr`, `scikit-learn` y `XGBoost`), todos los scripts fijan antes de importar las bibliotecas científicas:

```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
```

Además, limitan dinámicamente los *threadpools* nativos mediante `threadpool_limits(limits=1)` una sola vez por proceso/ejecución y configuran `n_jobs=1` en `RandomForestClassifier` y `XGBClassifier`.

---

## 2. Arquitectura Paralela (`V2_memoria_compartida.py`)

Siguiendo la metodología de **Ian Foster** documentada en el `README.md` principal:

1. **Partición:** El entrenamiento de los modelos base sobre `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` y su reentrenamiento sobre el 100% de `X_train` para predecir `X_test` conforman **12 tareas independientes**:
   - 3 tareas de ajuste final + predicción en prueba (`Random Forest`, `SVM`, `XGBoost`) que escriben columnas disjuntas de `meta_test`.
   - 9 tareas de validación fuera de muestra (`OOF`: 3 modelos $\times$ 3 pliegues) que escriben bloques disjuntos `(indices_val, columna)` de `meta_train`.
2. **Comunicación y Memoria Compartida:**
   - `--modo processes`: aloja `X_train`, `X_test` y `y_train` una sola vez en segmentos POSIX de `multiprocessing.shared_memory.SharedMemory` como arreglos contiguos de solo lectura (`write=False`), evitando serializar (`pickle`) los `DataFrame` en cada tarea. El proceso padre libera y elimina (`close()` + `unlink()`) los segmentos de forma determinista en un bloque `finally`.
   - `--modo threads`: utiliza `ThreadPoolExecutor` compartiendo arreglos inmutables en el mismo espacio de direcciones del proceso (aprovechando la liberación del GIL en los núcleos C/C++/Cython de `RandomForest`, `libsvm` y `XGBoost hist`).
3. **Agrupación (`--agrupacion`):**
   - `tareas` *(por defecto)*: despacha las 12 tareas independientes para escalar más allá de 3 núcleos físicos hasta los 6 núcleos / 12 hilos del Ryzen 5 3600.
   - `modelos`: agrupa en 3 tareas gruesas (una por modelo base), útil para contrastar en vivo la propuesta inicial del Hito 1 frente a la descomposición fina.
4. **Asignación (Planificación LPT):** Las tareas se encolan en orden *Longest Processing Time first* (priorizando ajustes finales sobre el 100% de `X_train` antes que pliegues del 66.7%, y modelos más costosos primero) para minimizar tiempos muertos al final de la barrera antes de entrenar el meta-aprendiz `LogisticRegression(max_iter=1000, random_state=42)`.

---

## 3. Estructura de Archivos en `proyecto/`

| Archivo | Propósito |
| :--- | :--- |
| `V1_secuencial.py` | Línea base secuencial original (sin modificaciones). |
| `V2_memoria_compartida.py` | Implementación paralela en memoria compartida (`processes` / `threads`). |
| `bench_h2.py` | Benchmark reproducible ($\ge 5$ repeticiones tras calentamiento) y verificación numérica estricta frente a `V1_secuencial.py`. |
| `plot_h2.py` | Cálculo de $\mu \pm \sigma$, Speedup $S_p$, Eficiencia $E_p$, ajuste de Ley de Amdahl y métrica de Karp-Flatt, con generación de gráficas. |
| `results/h2_mediciones.csv` | Mediciones crudas por repetición, configuración y tamaño de problema. |
| `results/h2_resumen.csv` | Tabla agregada con métricas de escalabilidad y equivalencia numérica. |
| `results/*.png` | Gráficas de tiempos, speedup/eficiencia y Amdahl/Karp-Flatt. |

---

## 4. Comandos Exactos de Ejecución

Ejecutar desde la raíz del repositorio (`cp/`) o desde `proyecto/` (el resolvedor localiza automáticamente `dataset/train.csv`):

### 4.1 Ejecución individual de `V2_memoria_compartida.py`

```bash
# Modo procesos (SharedMemory POSIX) con 6 workers (núcleos físicos) y 3000 registros
python3 proyecto/V2_memoria_compartida.py --modo processes --workers 6 --n-registros 3000 --data dataset/train.csv

# Modo hilos (ThreadPoolExecutor) con 6 workers y 3000 registros
python3 proyecto/V2_memoria_compartida.py --modo threads --workers 6 --n-registros 3000 --data dataset/train.csv

# Comparación en vivo de agrupación gruesa (3 modelos) vs fina (12 tareas)
python3 proyecto/V2_memoria_compartida.py --modo processes --workers 6 --n-registros 3000 --agrupacion modelos
python3 proyecto/V2_memoria_compartida.py --modo processes --workers 6 --n-registros 3000 --agrupacion tareas
```

**Parámetros soportados por `V2_memoria_compartida.py`:**
- `--modo {processes,threads}`: mecanismo de memoria compartida en CPU (por defecto: `processes`).
- `--workers INT`: número de procesos o hilos trabajadores (por defecto: `6`).
- `--n-registros INT`: tamaño estratificado del problema (por defecto: `3000`; si es `<= 0` o `>= 200000`, emplea el dataset completo).
- `--data RUTA`: ruta al archivo `train.csv` (por defecto busca `./train.csv`, `../dataset/train.csv` y `dataset/train.csv`).
- `--agrupacion {tareas,modelos}`: granularidad del grafo paralelo (por defecto: `tareas`).

### 4.2 Ejecución del Benchmark Reproducible (`bench_h2.py`)

Verifica primero la salida exacta del script intacto `proyecto/V1_secuencial.py` (`N=3000`), comprueba equivalencia numérica estricta (`tol=1e-10`) en `meta_train`, `meta_test`, probabilidades, `ROC-AUC`, `exactitud`, predicciones y matriz de confusión en cada corrida, y guarda las repeticiones en `proyecto/results/h2_mediciones.csv`:

```bash
python3 proyecto/bench_h2.py \
  --data dataset/train.csv \
  --tamanos 1000,2000,3000 \
  --workers-list 1,2,3,4,6,12 \
  --modos processes,threads \
  --warmups 1 \
  --reps 5 \
  --out proyecto/results/h2_mediciones.csv
```

### 4.3 Generación de Resumen Estadístico y Gráficas (`plot_h2.py`)

```bash
# Análisis sobre tiempo total de extremo a extremo (incluyendo carga y preparación)
python3 proyecto/plot_h2.py \
  --input proyecto/results/h2_mediciones.csv \
  --outdir proyecto/results \
  --metrica-tiempo tiempo_total_s
```

También puede analizarse excluyendo la lectura de disco (`--metrica-tiempo tiempo_sin_carga_s`).

---

## 5. Fórmulas de Evaluación Paralela

A partir de las repeticiones medidas para cada tamaño de muestra $N$ y cantidad de *workers* $p$:

- **Speedup:**
  $$S_p = \frac{T_{V1}}{T_{V2}(p)}$$
- **Eficiencia:**
  $$E_p = \frac{S_p}{p}$$
- **Ley de Amdahl** (con $f \in [0,1]$ fracción paralelizable y $1 - f$ fracción secuencial):
  $$S_{\text{Amdahl}}(p) = \frac{1}{(1 - f) + \frac{f}{p}}$$
- **Métrica de Karp-Flatt** ($p \ge 2$, fracción serial experimental):
  $$e_p = \frac{\frac{1}{S_p} - \frac{1}{p}}{1 - \frac{1}{p}}$$
