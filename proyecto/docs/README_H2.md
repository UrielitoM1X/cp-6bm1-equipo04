# Hito 2 — Paralelización en Memoria Compartida (`CPU`)

Documentación técnica y guía de reproducción del **Hito 2** del Proyecto Integrador de Cómputo Paralelo (`6BM1`, Equipo 04), tomando como línea base intacta `proyecto/src/V1_secuencial.py`.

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
| `src/V1_secuencial.py` | Línea base secuencial original (sin modificaciones). |
| `src/V2_memoria_compartida.py` | Implementación paralela en memoria compartida (`processes` / `threads`). |
| `scripts/bench_h2.py` | Benchmark reproducible ($\ge 5$ repeticiones tras calentamiento) y verificación numérica estricta frente a `V1_secuencial.py`. |
| `scripts/plot_h2.py` | Cálculo de $\mu \pm \sigma$, Speedup $S_p$, Eficiencia $E_p$, ajuste de Ley de Amdahl y métrica de Karp-Flatt, con generación de gráficas. |
| `results/h2_mediciones.csv` | Mediciones crudas por repetición, configuración y tamaño de problema. |
| `results/h2_resumen.csv` | Tabla agregada con métricas de escalabilidad y equivalencia numérica. |
| `results/*.png` | Gráficas de tiempos, speedup/eficiencia y Amdahl/Karp-Flatt. |

---

## 4. Comandos Exactos de Ejecución

Ejecutar desde la raíz del repositorio (`cp/`) o desde `proyecto/` (el resolvedor localiza automáticamente `dataset/train.csv`):

### 4.1 Ejecución individual de `V2_memoria_compartida.py`

```bash
# Modo procesos (SharedMemory POSIX) con 6 workers (núcleos físicos) y 3000 registros
python3 proyecto/src/V2_memoria_compartida.py --modo processes --workers 6 --n-registros 3000 --data dataset/train.csv

# Modo hilos (ThreadPoolExecutor) con 6 workers y 3000 registros
python3 proyecto/src/V2_memoria_compartida.py --modo threads --workers 6 --n-registros 3000 --data dataset/train.csv

# Comparación en vivo de agrupación gruesa (3 modelos) vs fina (12 tareas)
python3 proyecto/src/V2_memoria_compartida.py --modo processes --workers 6 --n-registros 3000 --agrupacion modelos
python3 proyecto/src/V2_memoria_compartida.py --modo processes --workers 6 --n-registros 3000 --agrupacion tareas
```

**Parámetros soportados por `V2_memoria_compartida.py`:**
- `--modo {processes,threads}`: mecanismo de memoria compartida en CPU (por defecto: `processes`).
- `--workers INT`: número de procesos o hilos trabajadores (por defecto: `6`).
- `--n-registros INT`: tamaño estratificado del problema (por defecto: `3000`; si es `<= 0` o `>= 200000`, emplea el dataset completo).
- `--data RUTA`: ruta al archivo `train.csv` (por defecto busca `./train.csv`, `../dataset/train.csv` y `dataset/train.csv`).
- `--agrupacion {tareas,modelos}`: granularidad del grafo paralelo (por defecto: `tareas`).

### 4.2 Ejecución del Benchmark Reproducible (`benchmarks/bench_h2.py`)

Verifica primero la salida exacta del script intacto `proyecto/src/V1_secuencial.py` (`N=3000`), comprueba equivalencia numérica estricta (`tol=1e-10`) en `meta_train`, `meta_test`, probabilidades, `ROC-AUC`, `exactitud`, predicciones y matriz de confusión en cada corrida, y guarda las repeticiones en `proyecto/results/h2/h2_mediciones.csv`:

```bash
python3 proyecto/benchmarks/bench_h2.py \
  --data dataset/train.csv \
  --tamanos 1000,2000,3000 \
  --workers-list 1,2,3,4,6,12 \
  --modos processes,threads \
  --warmups 1 \
  --reps 5 \
  --out proyecto/results/h2/h2_mediciones.csv
```

### 4.3 Generación de Resumen Estadístico y Gráficas (`graficas/plot_h2.py`)

```bash
# Análisis sobre tiempo total de extremo a extremo (incluyendo carga y preparación)
python3 proyecto/graficas/plot_h2.py \
  --input proyecto/results/h2/h2_mediciones.csv \
  --outdir proyecto/results/h3 \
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

---

## 6. Síntesis de Resultados Medidos (`AMD Ryzen 5 3600`, 5 repeticiones tras calentamiento)

Equivalencia numérica verificada contra `V1_secuencial.py` en las 195 ejecuciones (`verificado_v1 = True`, diferencia máxima en probabilidades $\le 2.29 \times 10^{-14}$, `ROC-AUC = 0.8552`, `exactitud = 0.9200` y matriz de confusión `[[533, 7], [41, 19]]` en $N=3000$):

| $N$ | $T_{V1}$ ($\mu \pm \sigma$) | Mejor `processes` ($p=6$) | $S_6$ (`processes`) | Mejor `threads` ($p=6$) | $S_6$ (`threads`) | $f_{\text{emp}}$ (`V1`) | $\hat{f}_{\text{Amdahl}}$ | $e_2 \to e_6 \to e_{12}$ (`processes`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1000` | $4.65 \pm 0.03\text{ s}$ | $1.66 \pm 0.02\text{ s}$ | $2.80\times$ | $1.81 \pm 0.04\text{ s}$ | $2.57\times$ | $0.873$ | $0.750$ | $0.218 \to 0.229 \to 0.328$ |
| `2000` | $9.79 \pm 0.07\text{ s}$ | $3.07 \pm 0.02\text{ s}$ | $3.19\times$ | $3.15 \pm 0.04\text{ s}$ | $3.10\times$ | $0.940$ | $0.823$ | $0.100 \to 0.176 \to 0.275$ |
| `3000` | $15.47 \pm 0.05\text{ s}$ | $4.60 \pm 0.04\text{ s}$ | **$3.37\times$** | $4.67 \pm 0.03\text{ s}$ | **$3.31\times$** | $0.962$ | $0.848$ | $0.066 \to 0.157 \to 0.257$ |

**Observaciones clave para defensa:**
1. **Escalamiento con el tamaño del problema ($N$):** Al crecer $N$ de `1000` a `3000`, el peso relativo de la carga/preparación secuencial cae de $12.7\%$ a $3.8\%$ ($f_{\text{emp}} = 0.962$), elevando el *speedup* máximo de $2.80\times$ a **$3.37\times$**.
2. **Cota de ruta crítica del DAG:** En $N=3000$, el ajuste final de `Random Forest` sobre el 100% de `X_train` toma $\approx 3.8\text{ s}$ en un núcleo; sumado a la carga y preparación ($\approx 0.6\text{ s}$), impone una cota inferior teórica de $\approx 4.4\text{ s}$. El tiempo medido de $4.60\text{ s}$ con $p=6$ alcanza prácticamente dicha cota crítica gracias al ordenamiento LPT.
3. **Diagnóstico de Karp-Flatt y límite físico SMT:** $e_p$ se mantiene bajo entre $p=2$ y $p=4$ ($0.054\text{–}0.087$ en $N=3000$, con eficiencias del $94\%\text{–}79\%$), sube en $p=6$ por el desbalance intrínseco de la tarea más pesada (`Random Forest` final) y aumenta en $p=12$ ($e_{12} \approx 0.257$) debido a la contención de recursos físicos bajo *Simultaneous Multithreading* (SMT) al superar los 6 núcleos reales del Ryzen 5 3600.

