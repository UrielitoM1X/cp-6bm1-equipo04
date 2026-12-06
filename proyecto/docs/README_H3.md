# Hito 3 / Entrega Final — Paralelización Distribuida con MPI (`mpi4py`)

Documentación técnica y guía de reproducción de la **Versión 3 (V3 — Memoria Distribuida con MPI)** del Proyecto Integrador de Cómputo Paralelo (`6BM1`, Equipo 04), tomando como línea base intacta `proyecto/src/V1_secuencial.py` y contrastando contra `proyecto/src/V2_memoria_compartida.py`.

---

## 1. Justificación Arquitectónica (MPI en CPU frente a GPU) y Dataset

El proyecto aborda la clasificación binaria de transacciones bancarias del conjunto de datos **Santander Customer Transaction Prediction** (`dataset/train.csv`: 200,000 registros, 200 variables numéricas anonimizadas `var_0`–`var_199`, identificador `ID_code` y etiqueta binaria `target` desbalanceada) mediante un ensamble por apilamiento (*stacking*) heterogéneo con `RandomForestClassifier`, `SVC(kernel="rbf")` y `XGBClassifier(tree_method="hist")` en `scikit-learn` y `xgboost`, combinados por un meta-aprendiz `LogisticRegression`.

Para la Versión 3 se eligió **memoria distribuida con MPI (`mpi4py`) en CPU** por tres razones técnicas verificadas:

1. **Equivalencia numérica estricta con `V1_secuencial.py` y `V2_memoria_compartida.py` (`tol = 1e-10`):** todos los rangos MPI ejecutan exactamente los mismos estimadores deterministas en CPU (`float64`, `n_jobs=1`, `random_state=42`, `threadpool_limits(limits=1)`), garantizando igualdad en `meta_train`, `meta_test`, probabilidades, `ROC-AUC`, exactitud y matriz de confusión.
2. **Contraste limpio de paradigmas:** permite comparar cuantitativamente **V1 (secuencial)** vs. **V2 (memoria compartida: `SharedMemory` POSIX e hilos)** vs. **V3 (memoria distribuida: difusión `MPI_Bcast` y paso de mensajes)** sobre los mismos tamaños comunes, midiendo explícitamente el costo de comunicación/coordinación frente al cómputo.
3. **Adecuación al problema y al *stack* de ML:** `scikit-learn` no ejecuta nativamente en GPU; reemplazar `RandomForestClassifier` o `SVC` por bibliotecas CUDA altera los algoritmos y generadores pseudoaleatorios, rompiendo la equivalencia estricta con `V1` y agregando *overhead* de inicialización CUDA/PCIe en los tamaños de *benchmark*.

### Manejo de `--n-registros`: *benchmarks* repetidos vs. pruebas de mayor escala

Dado que `SVC(kernel="rbf")` crece entre $O(n^2)$ y $O(n^3)$ y el protocolo de la rúbrica exige **$\ge 5$ repeticiones tras calentamiento** por cada combinación de $(N, P, \text{planificación})$:
- **Barridos sistemáticos repetidos (`--tamanos 1000,2000,3000` o `6000`):** se toma un subconjunto estratificado reproducible (`train_test_split(..., stratify=target, random_state=42)`) que conserva la proporción de clases del dataset bancario y coincide con los tamaños evaluados en H2 (`1000, 2000, 3000`) para la comparativa directa V1/V2/V3.
- **Pruebas puntuales de mayor escala (`N = 10000`, `20000` o `--n-registros 0` para los 200,000 registros):** se ejecutan de forma aislada hacia un CSV separado (con `--allow-short --reps 1 --warmups 0 --out ...`) para evaluar escalamiento de mayor volumen sin bloquear las corridas sistemáticas diarias ni sobrescribir `proyecto/results/h3/h3_mediciones.csv`.

---

## 2. Entorno de Hardware y Software (Ubuntu 24.04.5 LTS)

- **CPU:** AMD Ryzen 5 3600 (6 núcleos físicos / 12 hilos lógicos, caché L3 de 32 MiB).
- **Memoria RAM:** 31 GiB DDR4.
- **Sistema Operativo:** Ubuntu 24.04.5 LTS.
- **Dependencias de sistema y Python:**
  - `openmpi-bin`, `libopenmpi-dev` (lanzador `mpirun` y biblioteca OpenMPI)
  - `mpi4py`
  - `numpy`, `pandas`, `scikit-learn`, `xgboost`, `threadpoolctl`, `matplotlib`

Instalación en el servidor Ubuntu dentro del entorno virtual del proyecto:

```bash
sudo apt update
sudo apt install -y openmpi-bin libopenmpi-dev

source .venv/bin/activate
pip install mpi4py numpy pandas scikit-learn xgboost threadpoolctl matplotlib

# Verificar instalación de MPI y mpi4py
mpirun --version
python3 -c "from mpi4py import MPI; print('mpi4py OK | MPI:', MPI.Get_version())"
```

### Prevención de *Oversubscription*

Cada proceso MPI fijado por `mpirun -np P` configura antes de importar `numpy`, `scikit-learn` y `xgboost`:

```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
```

Adicionalmente, cada proceso ejecuta bajo `threadpool_limits(limits=1)` y utiliza `n_jobs=1` en `RandomForestClassifier` y `XGBClassifier`.

---

## 3. Arquitectura Distribuida con el Método de Foster (`V3_distribuida_mpi.py`)

1. **Partición:** igual que en V2, se descomponen los 3 modelos base con `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` en **12 tareas independientes** (`--agrupacion tareas`: 3 ajustes finales + 9 pliegues OOF) o **3 tareas gruesas** (`--agrupacion modelos`), ordenadas bajo prioridad **LPT** (*Longest Processing Time first*).
2. **Comunicación (Memoria Distribuida):**
   - El proceso `rank 0` carga `train.csv`, ejecuta el muestreo estratificado, divide `80/20` y construye los pliegues deterministas (`random_state=42`).
   - Difusión de datos sin serialización `pickle` de `DataFrame`: `comm.bcast` envía únicamente metadatos ligeros (`shapes`, `dtypes`, nombres de columnas) y `comm.Bcast` transfiere directamente los buffers contiguos nativos de NumPy (`X_train` y `X_test` en `float64`, `y_train` en `int64`) a todos los procesos.
   - La métrica `tiempo_comunicacion_s` reporta el **costo estimado de comunicación + espera/coordinación MPI** (`tiempo_broadcast + max(0, tiempo_fase_ejecucion - t_comp_max)`), separando explícitamente `_acumular_resultados` en `rank 0` para no mezclar ensamblaje local con comunicación/espera.
   - Al concluir cada tarea, únicamente se transfiere de regreso el vector de puntuaciones (`float64`) de tamaño $N_{\text{val}}$ o $N_{\text{test}}$, manteniendo bajo el volumen de comunicación.
3. **Agrupación y Asignación (`--planificacion`):**
   - `estatica` *(por defecto)*: asigna las tareas ordenadas por LPT en patrón **zig-zag** (`0, 1, ..., P-1, P-1, ..., 0`) entre **todos** los procesos `0..P-1` (sin desperdiciar el núcleo de `rank 0`), emparejando tareas pesadas con ligeras, y recolecta resultados con `comm.gather(..., root=0)`.
   - `dinamica`: implementa el patrón clásico **Master-Worker** mediante paso de mensajes punto a punto (`comm.send` / `comm.recv` con `MPI.ANY_SOURCE` y etiquetas `TAG_TAREA`, `TAG_RESULTADO`, `TAG_FIN`), donde `rank 0` despacha tareas bajo demanda a `1..P-1`. Permite contrastar en el reporte el costo de dedicar un proceso exclusivamente a la coordinación frente al balanceo dinámico.
4. **Barrera y Meta-aprendiz:** una vez recolectadas todas las predicciones en `rank 0`, se ensambla `meta_train` y `meta_test` en el orden exacto `["Random Forest", "SVM", "XGBoost"]`, se entrena `LogisticRegression(max_iter=1000, random_state=42)` y se evalúan `ROC-AUC`, exactitud y matriz de confusión.

---

## 4. Estructura de Archivos en `proyecto/` (V3)

| Archivo | Propósito |
| :--- | :--- |
| `src/V3_distribuida_mpi.py` | Implementación distribuida con `mpi4py` (`estatica` zig-zag LPT y `dinamica` Master-Worker). |
| `scripts/bench_h3.py` | Benchmark reproducible ($\ge 5$ repeticiones tras calentamiento) con verificación estricta (`tol=1e-10`) frente a `V1_secuencial.py`. |
| `scripts/plot_h3.py` | Cálculo de $\mu \pm \sigma$, Speedup $S_p$, Eficiencia $E_p$, Amdahl, Gustafson-Barsis, Karp-Flatt, desglose cómputo vs. comunicación y comparativa V1/V2/V3. |
| `scripts/roofline_h3.py` | Generación de la gráfica del Modelo Roofline para AMD Ryzen 5 3600. |
| `results/h3_mediciones.csv` | Mediciones crudas por repetición, planificación, procesos MPI y tamaño $N$. |
| `results/h3_resumen.csv` | Tabla agregada con métricas de escalabilidad, comunicación y equivalencia numérica. |
| `results/h3_*.png`, `results/comparativa_v1_v2_v3.png` | Gráficas finales para el reporte PDF y la defensa oral. |
| `Reporte_Proyecto.pdf` | Reporte final completo del proyecto integrador (V1, V2, V3 y Modelo Roofline). |

---

## 5. Comandos Exactos de Ejecución

Ejecutar desde la raíz del repositorio (`cp-6bm1-equipo04/`):

### 5.1 Ejecución individual de `V3_distribuida_mpi.py`

```bash
# Planificación estática zig-zag LPT con 6 procesos MPI (núcleos físicos)
mpirun -np 6 python3 proyecto/src/V3_distribuida_mpi.py --planificacion estatica --n-registros 3000 --data dataset/train.csv

# Planificación dinámica Master-Worker con 6 procesos MPI
mpirun -np 6 python3 proyecto/src/V3_distribuida_mpi.py --planificacion dinamica --n-registros 3000 --data dataset/train.csv

# Con 12 procesos (SMT / oversubscribe en OpenMPI)
mpirun --oversubscribe -np 12 python3 proyecto/src/V3_distribuida_mpi.py --planificacion estatica --n-registros 3000 --data dataset/train.csv
```

*(Opcional multi-nodo: añadir `--hostfile hosts.txt` a `mpirun` o a `benchmarks/bench_h3.py` si se ejecuta sobre más de una máquina conectada por SSH).*

### 5.2 Benchmark Reproducible (`benchmarks/bench_h3.py`)

Verifica primero `V1_secuencial.py` intacto (`N=3000`), valida equivalencia estricta (`tol=1e-10`) en cada repetición contra la referencia exacta de V1 y escribe `proyecto/results/h3/h3_mediciones.csv`:

```bash
python3 proyecto/benchmarks/bench_h3.py \
  --data dataset/train.csv \
  --tamanos 1000,2000,3000 \
  --procesos-list 1,2,3,4,6,12 \
  --planificaciones estatica,dinamica \
  --warmups 1 \
  --reps 5 \
  --out proyecto/results/h3/h3_mediciones.csv
```

Para evaluar también escalamiento con un tamaño mayor (Ley de Gustafson-Barsis):

```bash
python3 proyecto/benchmarks/bench_h3.py \
  --data dataset/train.csv \
  --tamanos 1000,2000,3000,6000 \
  --procesos-list 1,2,3,4,6,12 \
  --planificaciones estatica,dinamica \
  --warmups 1 \
  --reps 5 \
  --out proyecto/results/h3/h3_mediciones.csv
```

### 5.3 Resumen Estadístico y Gráficas (`graficas/plot_h3.py`)

```bash
python3 proyecto/graficas/plot_h3.py \
  --input proyecto/results/h3/h3_mediciones.csv \
  --h2-input proyecto/results/h2/h2_mediciones.csv \
  --outdir proyecto/results/h3 \
  --metrica-tiempo tiempo_total_s \
  --physical-cores 6
```

### 5.4 Prueba Puntual de Mayor Escala (aislada del barrido sistemático)

```bash
# Prueba aislada con N=10000 (o 20000; usar 0 para el dataset completo de 200,000 filas)
python3 proyecto/benchmarks/bench_h3.py \
  --data dataset/train.csv \
  --tamanos 10000 \
  --procesos-list 1,6 \
  --planificaciones estatica \
  --warmups 0 \
  --reps 1 \
  --allow-short \
  --skip-v1-cli-check \
  --out proyecto/results/h3_escala_grande.csv

# O ejecución directa puntual con mpirun (sin sobrescribir CSVs de resultados)
mpirun -np 6 python3 proyecto/src/V3_distribuida_mpi.py \
  --planificacion estatica \
  --n-registros 20000 \
  --data dataset/train.csv
```

---

## 6. Fórmulas de Evaluación Paralela y Distribuida

- **Speedup:** $S_p = \dfrac{T_{V1}}{T_{V3}(p)}$
- **Eficiencia:** $E_p = \dfrac{S_p}{p}$
- **Ley de Amdahl** (escalamiento fuerte, tamaño fijo): $S_{\text{Amdahl}}(p) = \dfrac{1}{(1 - f) + \frac{f}{p}}$
- **Ley de Gustafson-Barsis** (escalamiento débil, tamaño proporcional a $p$): $S_{\text{Gustafson}}(p) = p - (1 - f)(p - 1)$
- **Métrica de Karp-Flatt** ($p \ge 2$): $e_p = \dfrac{\frac{1}{S_p} - \frac{1}{p}}{1 - \frac{1}{p}}$
- **Desbalance de carga entre rangos activos:** $D = \dfrac{T_{\text{comp,max}} - T_{\text{comp,min}}}{T_{\text{comp,max}}}$
