# cp-6bm1-equipoNN — Cómputo Paralelo · 6BM1 · 27/1

Repositorio del equipo 04 para las Prácticas 1–6 y el proyecto integrador.

## Integrantes

| Nombre | Boleta | Usuario GitHub |
|---|---|---|
|Dimas Gonzalez Santiago |2024631046 |linkgamer10700 |
|Mendieta Mondragon Cristian Enrique | 2024630811 | Cr1st1an703 |
|Miranda Ferreyra Uriel |2024630834 |UrielitoM1X |

## Fichas técnicas de hardware
### Santiago Dimas Gonzalez
| Campo | Valor |
| :--- | :--- |
| **Modelo de CPU** | AMD Ryzen 5 3600 6-Core Processor |
| **Núcleos físicos / hilos lógicos** | 6 / 12 |
| **Frecuencia base / turbo** | 2.20 GHz / 4.20 GHz |
| **Caché L1d/L2/L3** | L1d: 192 KiB (6 instancias) / L2: 3 MiB (6 instancias) / L3: 32 MiB (2 instancias) |
| **Memoria RAM** | 31 GiB (Libre: 28 GiB) |
| **Extensiones vectoriales** | AVX, AVX2, FMA, SSE4_2 |
| **Sistema operativo y kernel** | Ubuntu 24.04.5 LTS |
| **Compilador** | gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 |
| **Python/NumPy / BLAS** | Python: 3.10.12 / NumPy: 2.2.6 / BLAS: OpenBLAS 0.3.29 |
| **GPU (si hay)** | NVIDIA GeForce RTX 3060 Ti (Driver: 580.178.04, CUDA: 13.0) |
| **Condiciones** | PC de escritorio, gobernador de CPU schedutil, sin otras aplicaciones pesadas abiertas durante la ejecución. |

### Mendieta Mondragon Cristian Enrique 
| Campo | Valor |
| :--- | :--- |
| **Modelo de CPU** | AMD Ryzen 5 3600 6-Core Processor |
| **Núcleos físicos / hilos lógicos** | 6 / 12 |
| **Frecuencia base / turbo** | 2.20 GHz / 4.20 GHz |
| **Caché L1d/L2/L3** | L1d: 192 KiB (6 instancias) / L2: 3 MiB (6 instancias) / L3: 32 MiB (2 instancias) |
| **Memoria RAM** | 31 GiB (Libre: 28 GiB) |
| **Extensiones vectoriales** | AVX, AVX2, FMA, SSE4_2 |
| **Sistema operativo y kernel** | Ubuntu 24.04.5 LTS |
| **Compilador** | gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 |
| **Python/NumPy / BLAS** | Python: 3.10.12 / NumPy: 2.2.6 / BLAS: OpenBLAS 0.3.29 |
| **GPU (si hay)** | NVIDIA GeForce RTX 3060 Ti (Driver: 580.178.04, CUDA: 13.0) |
| **Condiciones** | PC de escritorio, gobernador de CPU schedutil, sin otras aplicaciones pesadas abiertas durante la ejecución. |

### Miranda Ferreyra Uriel
| Campo | Valor |
| :--- | :--- |
| **Modelo de CPU** | AMD Ryzen 5 3600 6-Core Processor |
| **Núcleos físicos / hilos lógicos** | 6 / 12 |
| **Frecuencia base / turbo** | 2.20 GHz / 4.20 GHz |
| **Caché L1d/L2/L3** | L1d: 192 KiB (6 instancias) / L2: 3 MiB (6 instancias) / L3: 32 MiB (2 instancias) |
| **Memoria RAM** | 31 GiB (Libre: 28 GiB) |
| **Extensiones vectoriales** | AVX, AVX2, FMA, SSE4_2 |
| **Sistema operativo y kernel** | Ubuntu 24.04.5 LTS |
| **Compilador** | gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 |
| **Python/NumPy / BLAS** | Python: 3.10.12 / NumPy: 2.2.6 / BLAS: OpenBLAS 0.3.29 |
| **GPU (si hay)** | NVIDIA GeForce RTX 3060 Ti (Driver: 580.178.04, CUDA: 13.0) |
| **Condiciones** | PC de escritorio, gobernador de CPU schedutil, sin otras aplicaciones pesadas abiertas durante la ejecución. |

### Aclaraciones
En el desarrollo de las practicas y el proyecto para la materia, el equipo opto por utilizar un equipo compartido el cual es usado remotamente como servidor privado, es por eso que los datos en las tablas son las mismas.

## Convenciones

- Rama `main` siempre funcional; trabajo en ramas `practicaN/...` con pull request.
- Mensajes de commit descriptivos; commits de los tres integrantes.
- Cada práctica se entrega con una etiqueta (`practica1`, `practica2`, ...).

## Diseño del proyecto con el método de Foster

Usaremos el método de Foster para planear cómo dividir y distribuir el trabajo de un programa paralelo. Para nuestro proyecto, aplicamos cuatro etapas de la sigiente manera.

### Partición

Primero dividimos el trabajo en tareas:

1. Cargar y preparar los datos.
2. Entrenar Random Forest.
3. Entrenar SVM.
4. Entrenar XGBoost.
5. Reunir las predicciones de los tres modelos.
6. Entrenar el meta-aprendiz y evaluar el resultado.

Los tres modelos base son candidatos para ejecutarse en paralelo, porque cada uno puede entrenarse sin esperar a que los demás terminen.

En la versión secuencial de el entregable V1_secuencial.py, los modelos se procesan uno después del otro.

### Comunicación

Los modelos base necesitan recibir los datos de entrenamiento. Después, cada modelo entrega sus predicciones.

Estas predicciones se reúnen para formar las entradas del meta-aprendiz. Por lo tanto, el meta-aprendiz debe esperar a que estén disponibles las predicciones que necesita.

Para entrenar el meta-aprendiz se utilizan predicciones fuera de muestra, generadas mediante validación cruzada. Esto significa que cada predicción se obtiene con un modelo que no utilizó ese registro para entrenarse en esa vuelta.

### Agrupación

Como diseño inicial, proponemos agrupar el trabajo por modelo:

- Una tarea para Random Forest.
- Una tarea para SVM.
- Una tarea para XGBoost.

Cada tarea se encargaría de los entrenamientos y predicciones
necesarios de su modelo. Más adelante se medirá si esta agrupación
es conveniente y cuál es el costo de compartir o copiar los datos.

### Asignación

En la V1 actual, las tareas se ejecutan una después de otra en la
CPU, con los hilos limitados para establecer una línea base
secuencial.

Para una versión paralela en CPU, se propone asignar las tareas de
los modelos a distintos recursos de procesamiento. Esta asignación
todavía es una propuesta: deberá implementarse y evaluarse en un
avance posterior.

## Hito 2: Paralelización en Memoria Compartida (`proyecto/`)

La implementación paralela en memoria compartida (`proyecto/src/V2_memoria_compartida.py`), el protocolo de *benchmarking* reproducible (`proyecto/benchmarks/bench_h2.py`) y el análisis de escalabilidad con Ley de Amdahl y métrica de Karp-Flatt (`proyecto/graficas/plot_h2.py`) se encuentran documentados en detalle en **[proyecto/docs/README_H2.md](proyecto/docs/README_H2.md)**.

Ejecución rápida:

```bash
# Ejecución paralela en memoria compartida (procesos o hilos)
python3 proyecto/src/V2_memoria_compartida.py --modo processes --workers 6 --n-registros 3000 --data dataset/train.csv
python3 proyecto/src/V2_memoria_compartida.py --modo threads --workers 6 --n-registros 3000 --data dataset/train.csv

# Benchmark reproducible (1 calentamiento + 5 repeticiones) y gráficas
python3 proyecto/benchmarks/bench_h2.py --data dataset/train.csv --tamanos 1000,2000,3000 --workers-list 1,2,3,4,6,12 --reps 5
python3 proyecto/graficas/plot_h2.py --input proyecto/results/h2/h2_mediciones.csv --outdir proyecto/results/h2
```

## Hito 3 / Entrega Final: Paralelización Distribuida con MPI (`proyecto/`)

La implementación distribuida con MPI (`proyecto/src/V3_distribuida_mpi.py`), el protocolo de *benchmarking* reproducible (`proyecto/benchmarks/bench_h3.py`), el análisis con Leyes de Amdahl, Gustafson-Barsis, Karp-Flatt y comparativa V1/V2/V3 (`proyecto/graficas/plot_h3.py`, `proyecto/graficas/roofline_h3.py`) y el reporte final (**[proyecto/Reporte_Proyecto.pdf](proyecto/Reporte_Proyecto.pdf)**) se encuentran documentados en **[proyecto/docs/README_H3.md](proyecto/docs/README_H3.md)**.

Ejecución rápida:

```bash
# Ejecución distribuida con MPI (estática zig-zag LPT o dinámica Master-Worker)
mpirun -np 6 python3 proyecto/src/V3_distribuida_mpi.py --planificacion estatica --n-registros 3000 --data dataset/train.csv
mpirun -np 6 python3 proyecto/src/V3_distribuida_mpi.py --planificacion dinamica --n-registros 3000 --data dataset/train.csv

# Benchmark reproducible (1 calentamiento + 5 repeticiones) y gráficas comparativas V1/V2/V3
python3 proyecto/benchmarks/bench_h3.py --data dataset/train.csv --tamanos 1000,2000,3000 --procesos-list 1,2,3,4,6,12 --planificaciones estatica,dinamica --warmups 1 --reps 5
python3 proyecto/graficas/plot_h3.py --input proyecto/results/h3/h3_mediciones.csv --h2-input proyecto/results/h2/h2_mediciones.csv --outdir proyecto/results/h3 --physical-cores 6
python3 proyecto/graficas/roofline_h3.py --outdir proyecto/results
```

