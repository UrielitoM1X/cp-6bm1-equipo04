# Limitar los hilos ANTES de importar NumPy y las bibliotecas de modelos
# para evitar oversubscription entre procesos MPI en CPU.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
import traceback

try:
    from mpi4py import MPI
except ImportError as exc:
    raise ImportError(
        "No se encontró 'mpi4py'. En Ubuntu instale OpenMPI y mpi4py con:\n"
        "  sudo apt update && sudo apt install -y openmpi-bin libopenmpi-dev\n"
        "  pip install mpi4py"
    ) from exc

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ARCHIVO_DATOS = "train.csv"
NUM_REGISTROS = 3000
SEMILLA = 42
NUM_PLIEGUES = 3

# Orden exacto de columnas del meta-aprendiz (idéntico a V1_secuencial.py).
NOMBRES_MODELOS = ["Random Forest", "SVM", "XGBoost"]

# Etiquetas de mensajes MPI para planificación dinámica Master-Worker.
TAG_TAREA = 1
TAG_RESULTADO = 2
TAG_FIN = 3


def obtener_puntuaciones(modelo, datos):
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(datos)[:, 1]
    return modelo.decision_function(datos)


def crear_modelo_base(nombre):
    if nombre == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100,
            n_jobs=1,
            random_state=SEMILLA,
        )
    if nombre == "SVM":
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf"),
        )
    if nombre == "XGBoost":
        return XGBClassifier(
            n_estimators=100,
            n_jobs=1,
            tree_method="hist",
            random_state=SEMILLA,
            eval_metric="logloss",
        )
    raise ValueError(f"Modelo desconocido: {nombre}")


def resolver_ruta_datos(ruta):
    candidatos = []
    if ruta:
        candidatos.append(ruta)
    dir_src = os.path.dirname(os.path.abspath(__file__))
    dir_proyecto = os.path.dirname(dir_src)
    raiz_repo = os.path.dirname(dir_proyecto)
    nombre_base = os.path.basename(ruta) if ruta else ARCHIVO_DATOS

    candidatos.extend(
        [
            os.path.join(".", nombre_base),
            os.path.join(dir_src, nombre_base),
            os.path.join(dir_proyecto, nombre_base),
            os.path.join("..", "dataset", nombre_base),
            os.path.join("..", "..", "dataset", nombre_base),
            os.path.join(raiz_repo, "dataset", nombre_base),
        ]
    )

    vistos = set()
    for candidato in candidatos:
        ruta_abs = os.path.abspath(candidato)
        if ruta_abs in vistos:
            continue
        vistos.add(ruta_abs)
        if os.path.isfile(ruta_abs):
            return ruta_abs

    raise FileNotFoundError(
        f"No se encontró el archivo de datos '{ruta}'. "
        "Indique la ruta con --data (por ejemplo, dataset/train.csv)."
    )


def _orden_prioridad_lpt(n_registros):
    # Para tamaños grandes SVM (O(n^2)-O(n^3)) domina; en tamaños medianos
    # Random Forest y XGBoost tienen mayor costo por árbol.
    if n_registros >= 12000:
        return ["SVM", "Random Forest", "XGBoost"]
    return ["Random Forest", "XGBoost", "SVM"]


def construir_tareas(agrupacion, columnas_modelo, pliegues, n_registros):
    prioridad = _orden_prioridad_lpt(n_registros)

    if agrupacion == "tareas":
        # 12 tareas independientes (3 modelos x [1 ajuste final + 3 pliegues OOF])
        # ordenadas de mayor a menor carga estimada (LPT).
        tareas = []
        for nombre in prioridad:
            tareas.append(
                {
                    "tipo": "final",
                    "modelo": nombre,
                    "columna": columnas_modelo[nombre],
                }
            )
            for idx_pliegue, (idx_tr, idx_val) in enumerate(pliegues, start=1):
                tareas.append(
                    {
                        "tipo": "oof",
                        "modelo": nombre,
                        "columna": columnas_modelo[nombre],
                        "pliegue": idx_pliegue,
                        "idx_tr": idx_tr,
                        "idx_val": idx_val,
                    }
                )
        return tareas

    if agrupacion == "modelos":
        # 3 tareas gruesas (una por modelo base, diseño inicial de Foster).
        return [
            {
                "tipo": "modelo",
                "modelo": nombre,
                "columna": columnas_modelo[nombre],
                "pliegues": list(pliegues),
            }
            for nombre in prioridad
        ]

    raise ValueError(f"Agrupación no soportada: {agrupacion}")


def asignar_tareas_estaticas_zigzag(tareas, num_procesos):
    """Reparte tareas ordenadas por LPT en patrón zig-zag entre 0..P-1.

    El patrón zig-zag (0, 1, ..., P-1, P-1, ..., 1, 0) empareja las tareas
    más pesadas con las más ligeras en cada proceso MPI, reduciendo el
    desbalance de carga sin sacrificar al proceso 0 como mero coordinador.
    """
    asignacion = [[] for _ in range(num_procesos)]
    for idx, tarea in enumerate(tareas):
        bloque, offset = divmod(idx, num_procesos)
        destino = offset if bloque % 2 == 0 else (num_procesos - 1 - offset)
        asignacion[destino].append(tarea)
    return asignacion


def _df_vista(arreglo_2d, columnas):
    return pd.DataFrame(arreglo_2d, columns=columnas, copy=False)


def _ejecutar_tarea_local(tarea, x_tr, x_te, y_tr, columnas):
    tipo = tarea["tipo"]
    nombre = tarea["modelo"]
    columna = tarea["columna"]
    plantilla = crear_modelo_base(nombre)

    if tipo == "final":
        t0 = time.perf_counter()
        modelo_final = clone(plantilla)
        modelo_final.fit(
            _df_vista(x_tr, columnas),
            pd.Series(y_tr, copy=False),
        )
        t_fit = time.perf_counter() - t0

        t1 = time.perf_counter()
        valores = obtener_puntuaciones(modelo_final, _df_vista(x_te, columnas))
        t_pred = time.perf_counter() - t1

        return {
            "tipo": "final",
            "modelo": nombre,
            "columna": columna,
            "valores": np.asarray(valores, dtype=np.float64),
            "tiempo_oof": 0.0,
            "tiempo_entrenamiento_final": t_fit,
            "tiempo_prediccion": t_pred,
        }

    if tipo == "oof":
        idx_tr = tarea["idx_tr"]
        idx_val = tarea["idx_val"]
        t0 = time.perf_counter()
        modelo_pliegue = clone(plantilla)
        modelo_pliegue.fit(
            _df_vista(x_tr[idx_tr], columnas),
            pd.Series(y_tr[idx_tr], copy=False),
        )
        valores = obtener_puntuaciones(
            modelo_pliegue,
            _df_vista(x_tr[idx_val], columnas),
        )
        t_oof = time.perf_counter() - t0

        return {
            "tipo": "oof",
            "modelo": nombre,
            "columna": columna,
            "idx_val": idx_val,
            "valores": np.asarray(valores, dtype=np.float64),
            "tiempo_oof": t_oof,
            "tiempo_entrenamiento_final": 0.0,
            "tiempo_prediccion": 0.0,
        }

    # tipo == "modelo" (3 pliegues OOF + entrenamiento final + predicción)
    t0 = time.perf_counter()
    pares_oof = []
    for idx_tr, idx_val in tarea["pliegues"]:
        modelo_pliegue = clone(plantilla)
        modelo_pliegue.fit(
            _df_vista(x_tr[idx_tr], columnas),
            pd.Series(y_tr[idx_tr], copy=False),
        )
        pares_oof.append(
            (
                idx_val,
                np.asarray(
                    obtener_puntuaciones(
                        modelo_pliegue,
                        _df_vista(x_tr[idx_val], columnas),
                    ),
                    dtype=np.float64,
                ),
            )
        )
    t_oof = time.perf_counter() - t0

    t1 = time.perf_counter()
    modelo_final = clone(plantilla)
    modelo_final.fit(
        _df_vista(x_tr, columnas),
        pd.Series(y_tr, copy=False),
    )
    t_fit = time.perf_counter() - t1

    t2 = time.perf_counter()
    valores_test = obtener_puntuaciones(modelo_final, _df_vista(x_te, columnas))
    t_pred = time.perf_counter() - t2

    return {
        "tipo": "modelo",
        "modelo": nombre,
        "columna": columna,
        "oof": pares_oof,
        "final": np.asarray(valores_test, dtype=np.float64),
        "tiempo_oof": t_oof,
        "tiempo_entrenamiento_final": t_fit,
        "tiempo_prediccion": t_pred,
    }


def _acumular_resultados(resultados, meta_train, meta_test):
    tiempos_modelos = {
        nombre: {"oof": 0.0, "entrenamiento_final": 0.0, "prediccion": 0.0}
        for nombre in NOMBRES_MODELOS
    }

    for res in resultados:
        tipo = res["tipo"]
        nombre = res["modelo"]
        columna = res["columna"]

        if tipo == "final":
            meta_test[:, columna] = res["valores"]
        elif tipo == "oof":
            meta_train[res["idx_val"], columna] = res["valores"]
        else:
            for idx_val, valores in res["oof"]:
                meta_train[idx_val, columna] = valores
            meta_test[:, columna] = res["final"]

        tiempos_modelos[nombre]["oof"] += res["tiempo_oof"]
        tiempos_modelos[nombre]["entrenamiento_final"] += res[
            "tiempo_entrenamiento_final"
        ]
        tiempos_modelos[nombre]["prediccion"] += res["tiempo_prediccion"]

    return tiempos_modelos


def _difundir_arreglos_mpi(comm, rank, x_tr, x_te, y_tr, columnas):
    """Difunde los arreglos de entrenamiento/prueba con MPI_Bcast sin pickle."""
    if rank == 0:
        metadatos = {
            "x_tr_shape": x_tr.shape,
            "x_tr_dtype": x_tr.dtype.str,
            "x_te_shape": x_te.shape,
            "x_te_dtype": x_te.dtype.str,
            "y_tr_shape": y_tr.shape,
            "y_tr_dtype": y_tr.dtype.str,
            "columnas": columnas,
        }
    else:
        metadatos = None

    metadatos = comm.bcast(metadatos, root=0)

    if rank != 0:
        x_tr = np.empty(
            metadatos["x_tr_shape"],
            dtype=np.dtype(metadatos["x_tr_dtype"]),
        )
        x_te = np.empty(
            metadatos["x_te_shape"],
            dtype=np.dtype(metadatos["x_te_dtype"]),
        )
        y_tr = np.empty(
            metadatos["y_tr_shape"],
            dtype=np.dtype(metadatos["y_tr_dtype"]),
        )
        columnas = metadatos["columnas"]

    comm.Bcast(x_tr, root=0)
    comm.Bcast(x_te, root=0)
    comm.Bcast(y_tr, root=0)

    x_tr.setflags(write=False)
    x_te.setflags(write=False)
    y_tr.setflags(write=False)
    return x_tr, x_te, y_tr, columnas


def _ejecutar_planificacion_estatica(comm, rank, size, tareas, x_tr, x_te, y_tr, columnas):
    """Todos los procesos (0..P-1) ejecutan tareas asignadas en zig-zag LPT."""
    if rank == 0:
        asignacion = asignar_tareas_estaticas_zigzag(tareas, size)
    else:
        asignacion = None

    tareas_locales = comm.scatter(asignacion, root=0)

    t_comp_0 = time.perf_counter()
    resultados_locales = [
        _ejecutar_tarea_local(t, x_tr, x_te, y_tr, columnas)
        for t in tareas_locales
    ]
    t_comp_local = time.perf_counter() - t_comp_0

    recolectados = comm.gather(resultados_locales, root=0)

    if rank == 0:
        resultados = [res for bloque in recolectados for res in bloque]
    else:
        resultados = None

    return resultados, t_comp_local


def _ejecutar_planificacion_dinamica(comm, rank, size, tareas, x_tr, x_te, y_tr, columnas):
    """Patrón Master-Worker dinámico LPT mediante paso de mensajes punto a punto."""
    if size == 1:
        t_comp_0 = time.perf_counter()
        resultados = [
            _ejecutar_tarea_local(t, x_tr, x_te, y_tr, columnas)
            for t in tareas
        ]
        return resultados, time.perf_counter() - t_comp_0

    if rank == 0:
        resultados = []
        siguiente = 0
        en_vuelo = 0
        total_tareas = len(tareas)

        # Despacho inicial: una tarea a cada worker (1..P-1) o señal de fin si sobran.
        for worker_rank in range(1, size):
            if siguiente < total_tareas:
                comm.send(tareas[siguiente], dest=worker_rank, tag=TAG_TAREA)
                siguiente += 1
                en_vuelo += 1
            else:
                comm.send(None, dest=worker_rank, tag=TAG_FIN)

        status = MPI.Status()
        while en_vuelo > 0:
            res = comm.recv(source=MPI.ANY_SOURCE, tag=TAG_RESULTADO, status=status)
            src = status.Get_source()
            resultados.append(res)
            en_vuelo -= 1

            if siguiente < total_tareas:
                comm.send(tareas[siguiente], dest=src, tag=TAG_TAREA)
                siguiente += 1
                en_vuelo += 1
            else:
                comm.send(None, dest=src, tag=TAG_FIN)

        return resultados, 0.0

    # Código de los procesos trabajadores (ranks 1..P-1).
    t_comp_local = 0.0
    status = MPI.Status()
    while True:
        tarea = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
        if status.Get_tag() == TAG_FIN:
            break
        t0 = time.perf_counter()
        res = _ejecutar_tarea_local(tarea, x_tr, x_te, y_tr, columnas)
        t_comp_local += time.perf_counter() - t0
        comm.send(res, dest=0, tag=TAG_RESULTADO)

    return None, t_comp_local


def verificar_contra_referencia_npz(res_v3, ruta_ref_npz, tol=1e-10):
    """Comprueba equivalencia numérica estricta de V3 contra V1 guardada en .npz."""
    with np.load(ruta_ref_npz) as ref:
        diff_meta_train = float(
            np.max(np.abs(ref["meta_train"] - res_v3["meta_train"]))
        )
        diff_meta_test = float(
            np.max(np.abs(ref["meta_test"] - res_v3["meta_test"]))
        )
        diff_prob = float(
            np.max(np.abs(ref["probabilidades"] - res_v3["probabilidades"]))
        )
        diff_auc = abs(float(ref["auc"].item()) - res_v3["auc"])
        diff_acc = abs(float(ref["exactitud"].item()) - res_v3["exactitud"])
        mismos_preds = np.array_equal(ref["predicciones"], res_v3["predicciones"])
        misma_matriz = np.array_equal(ref["matriz"], res_v3["matriz"])

    max_diff = max(diff_meta_train, diff_meta_test, diff_prob, diff_auc, diff_acc)
    if max_diff > tol or not mismos_preds or not misma_matriz:
        raise AssertionError(
            f"Fallo de equivalencia V1 vs V3 MPI: max_diff={max_diff:.3e} "
            f"(tol={tol:.1e}), preds_iguales={mismos_preds}, "
            f"matriz_igual={misma_matriz}"
        )
    return diff_prob


def ejecutar_v3_mpi(
    n_registros=NUM_REGISTROS,
    ruta_datos=ARCHIVO_DATOS,
    agrupacion="tareas",
    planificacion="estatica",
    comm=None,
    verbose=True,
):
    if comm is None:
        comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    with threadpool_limits(limits=1):
        comm.Barrier()
        inicio_total = time.perf_counter()

        tiempo_carga = 0.0
        tiempo_preparacion = 0.0
        total_registros = 0
        registros_utilizados = 0
        n_train = 0
        n_test = 0
        n_features = 0
        x_tr = None
        x_te = None
        y_tr = None
        y_train_series = None
        y_test_series = None
        columnas = None
        tareas = None
        meta_train = None
        meta_test = None

        # 1 y 2. Carga y preparación determinista en rank 0 (idéntica a V1).
        if rank == 0:
            inicio = time.perf_counter()
            ruta_resuelta = resolver_ruta_datos(ruta_datos)
            datos = pd.read_csv(ruta_resuelta)
            tiempo_carga = time.perf_counter() - inicio

            if "target" not in datos.columns or "ID_code" not in datos.columns:
                raise ValueError(
                    "el archivo debe contener las columnas 'target' e 'ID_code'."
                )

            total_registros = len(datos)

            inicio = time.perf_counter()
            if n_registros is not None and 0 < n_registros < total_registros:
                datos_muestra, _ = train_test_split(
                    datos,
                    train_size=n_registros,
                    stratify=datos["target"],
                    random_state=SEMILLA,
                )
            else:
                datos_muestra = datos

            registros_utilizados = len(datos_muestra)
            X = datos_muestra.drop(columns=["target", "ID_code"])
            y = datos_muestra["target"]

            X_train, X_test, y_train_series, y_test_series = train_test_split(
                X,
                y,
                test_size=0.20,
                stratify=y,
                random_state=SEMILLA,
            )

            validacion = StratifiedKFold(
                n_splits=NUM_PLIEGUES,
                shuffle=True,
                random_state=SEMILLA,
            )
            pliegues = list(validacion.split(X_train, y_train_series))

            columnas_modelo = {
                nombre: idx for idx, nombre in enumerate(NOMBRES_MODELOS)
            }
            tareas = construir_tareas(
                agrupacion=agrupacion,
                columnas_modelo=columnas_modelo,
                pliegues=pliegues,
                n_registros=registros_utilizados,
            )

            x_tr = np.ascontiguousarray(X_train.to_numpy(dtype=np.float64))
            x_te = np.ascontiguousarray(X_test.to_numpy(dtype=np.float64))
            y_tr = np.ascontiguousarray(
                y_train_series.to_numpy(dtype=np.int64), dtype=np.int64
            )
            columnas = list(X_train.columns)
            n_train = len(X_train)
            n_test = len(X_test)
            n_features = X.shape[1]

            meta_train = np.zeros((n_train, len(NOMBRES_MODELOS)))
            meta_test = np.zeros((n_test, len(NOMBRES_MODELOS)))
            tiempo_preparacion = time.perf_counter() - inicio

            if verbose:
                print(
                    f"\nV3 MPI (procesos={size}, planificacion={planificacion}, "
                    f"agrupacion={agrupacion})"
                )
                print(f"registros en el archivo: {total_registros}")
                print(f"registros utilizados: {registros_utilizados}")
                print(f"entrenamiento: {n_train}")
                print(f"prueba: {n_test}")
                print(f"variables de entrada: {n_features}")
                print(f"pliegues para stacking: {NUM_PLIEGUES}")
                print(f"tareas distribuidas planificadas: {len(tareas)}\n")

        # 3a. Difusión de datos por memoria distribuida (MPI_Bcast sin pickle).
        comm.Barrier()
        inicio_bcast = time.perf_counter()
        x_tr, x_te, y_tr, columnas = _difundir_arreglos_mpi(
            comm, rank, x_tr, x_te, y_tr, columnas
        )
        comm.Barrier()
        tiempo_broadcast = time.perf_counter() - inicio_bcast

        # 3b. Ejecución distribuida de tareas base y recolección en rank 0.
        inicio_paralelo = time.perf_counter()
        if planificacion == "estatica":
            resultados, t_comp_local = _ejecutar_planificacion_estatica(
                comm, rank, size, tareas, x_tr, x_te, y_tr, columnas
            )
        elif planificacion == "dinamica":
            resultados, t_comp_local = _ejecutar_planificacion_dinamica(
                comm, rank, size, tareas, x_tr, x_te, y_tr, columnas
            )
        else:
            raise ValueError(f"Planificación no soportada: {planificacion}")
        tiempo_fase_ejecucion = time.perf_counter() - inicio_paralelo

        # Acumulación de resultados en rank 0 (medida por separado).
        tiempos_modelos = None
        tiempo_acumulacion = 0.0
        if rank == 0:
            inicio_acumulacion = time.perf_counter()
            tiempos_modelos = _acumular_resultados(
                resultados, meta_train, meta_test
            )
            tiempo_acumulacion = time.perf_counter() - inicio_acumulacion

        # Métricas de balanceo de carga (fuera del tiempo crítico de modelos).
        tiempos_comp_ranks = comm.gather(t_comp_local, root=0)

        if rank != 0:
            return None

        tiempo_modelos_total = (
            tiempo_broadcast + tiempo_fase_ejecucion + tiempo_acumulacion
        )

        # En planificación dinámica con P >= 2, rank 0 solo coordina (t_comp=0).
        activos = (
            tiempos_comp_ranks[1:]
            if (planificacion == "dinamica" and size > 1)
            else tiempos_comp_ranks
        )
        t_comp_max = float(max(activos)) if activos else 0.0
        t_comp_mean = float(np.mean(activos)) if activos else 0.0
        t_comp_min = float(min(activos)) if activos else 0.0
        desbalance_carga = (
            (t_comp_max - t_comp_min) / t_comp_max if t_comp_max > 0 else 0.0
        )
        # Estimación de comunicación + espera/coordinación MPI (excluye acumulación local):
        # incluye recolección (gather/recv) y espera de barrera/despacho del master.
        tiempo_comunicacion_recoleccion = max(
            0.0, tiempo_fase_ejecucion - t_comp_max
        )
        tiempo_comunicacion_total = (
            tiempo_broadcast + tiempo_comunicacion_recoleccion
        )

        # 4. Entrenamiento del meta-aprendiz en rank 0 (barrera ya cumplida).
        inicio = time.perf_counter()
        meta_aprendiz = LogisticRegression(
            max_iter=1000,
            random_state=SEMILLA,
        )
        meta_aprendiz.fit(meta_train, y_train_series)
        tiempo_meta = time.perf_counter() - inicio

        # 5. Evaluación final en rank 0.
        inicio = time.perf_counter()
        probabilidades = meta_aprendiz.predict_proba(meta_test)[:, 1]
        predicciones = meta_aprendiz.predict(meta_test)

        auc = float(roc_auc_score(y_test_series, probabilidades))
        exactitud = float(accuracy_score(y_test_series, predicciones))
        matriz = confusion_matrix(y_test_series, predicciones)
        tiempo_evaluacion = time.perf_counter() - inicio

        # Tiempo total de extremo a extremo excluyendo el gather diagnóstico.
        tiempo_total = (
            tiempo_carga
            + tiempo_preparacion
            + tiempo_modelos_total
            + tiempo_meta
            + tiempo_evaluacion
        )
        tiempo_sin_carga = tiempo_total - tiempo_carga
        _ = inicio_total  # Marca de inicio sincronizada entre ranks.

        if verbose:
            print("resultados")
            print(f"ROC-AUC: {auc:.4f}")
            print(f"exactitud: {exactitud:.4f}")
            print("matriz de confusión:")
            print(matriz)

            print("\ntiempos")
            print(f" carga de datos: {tiempo_carga:.2f} segundos")
            print(f"preparación de datos: {tiempo_preparacion:.2f} segundos")
            print(f"broadcast MPI (Bcast): {tiempo_broadcast:.4f} segundos")
            print(
                f"fase distribuida de modelos base (pared): "
                f"{tiempo_modelos_total:.2f} segundos"
            )
            print(
                f"  cómputo máximo en worker: {t_comp_max:.2f} s "
                f"(media={t_comp_mean:.2f} s, desbalance={desbalance_carga*100:.1f}%)"
            )
            print(
                f"  comunicación y coordinación MPI estimada (Bcast + rec./espera): "
                f"{tiempo_comunicacion_total:.4f} segundos"
            )

            for nombre in NOMBRES_MODELOS:
                t_mod = tiempos_modelos[nombre]
                print(f"\n{nombre} (tiempo CPU acumulado en ranks):")
                print(
                    "  validación OOF "
                    f"(entrenamiento y predicción): {t_mod['oof']:.2f} segundos"
                )
                print(
                    "  entrenamiento final: "
                    f"{t_mod['entrenamiento_final']:.2f} segundos"
                )
                print(
                    "  predicción en prueba: "
                    f"{t_mod['prediccion']:.2f} segundos"
                )

            print(
                f"\nentrenamiento del meta-aprendiz: {tiempo_meta:.4f} segundos"
            )
            print(f"evaluación final: {tiempo_evaluacion:.4f} segundos")
            print(f"tiempo sin carga: {tiempo_sin_carga:.2f} segundos")
            print(f"tiempo total: {tiempo_total:.2f} segundos")

        return {
            "procesos": size,
            "planificacion": planificacion,
            "agrupacion": agrupacion,
            "auc": auc,
            "exactitud": exactitud,
            "matriz": matriz,
            "meta_train": meta_train,
            "meta_test": meta_test,
            "probabilidades": probabilidades,
            "predicciones": predicciones,
            "tiempo_carga": tiempo_carga,
            "tiempo_preparacion": tiempo_preparacion,
            "tiempo_broadcast": tiempo_broadcast,
            "tiempo_paralelo": tiempo_modelos_total,
            "tiempo_computo_max": t_comp_max,
            "tiempo_computo_mean": t_comp_mean,
            "tiempo_comunicacion": tiempo_comunicacion_total,
            "desbalance_carga": desbalance_carga,
            "tiempo_meta": tiempo_meta,
            "tiempo_evaluacion": tiempo_evaluacion,
            "tiempo_sin_carga": tiempo_sin_carga,
            "tiempo_total": tiempo_total,
            "tiempos_modelos": tiempos_modelos,
            "registros_utilizados": registros_utilizados,
        }


def construir_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Hito 3: Stacking distribuido con MPI (mpi4py) manteniendo "
            "equivalencia numérica estricta con V1_secuencial.py."
        )
    )
    parser.add_argument(
        "--n-registros",
        type=int,
        default=NUM_REGISTROS,
        help="Subconjunto estratificado de registros a usar; 0 usa el dataset completo (default: 3000).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=ARCHIVO_DATOS,
        help="Ruta al archivo train.csv (default: busca train.csv o dataset/train.csv).",
    )
    parser.add_argument(
        "--agrupacion",
        choices=("tareas", "modelos"),
        default="tareas",
        help="Granularidad de Foster: 12 tareas finas (default) o 3 modelos.",
    )
    parser.add_argument(
        "--planificacion",
        choices=("estatica", "dinamica"),
        default="estatica",
        help=(
            "Política de distribución MPI: 'estatica' (zig-zag LPT con todos "
            "los ranks) o 'dinamica' (Master-Worker punto a punto)."
        ),
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=0,
        help="Corridas de calentamiento no registradas antes de medir (default: 0).",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="Repeticiones medidas dentro de la misma sesión MPI (default: 1).",
    )
    parser.add_argument(
        "--ref-v1-npz",
        type=str,
        default=None,
        help="Archivo .npz de referencia V1 para verificación estricta en rank 0.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-10,
        help="Tolerancia numérica máxima permitida contra V1 (default: 1e-10).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Ruta JSON donde rank 0 guarda las repeticiones medidas (uso de bench_h3.py).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suprime la salida detallada en consola.",
    )
    return parser


def main():
    args = construir_parser().parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    if args.reps < 1:
        raise ValueError("El parámetro --reps debe ser al menos 1.")
    if args.warmups < 0:
        raise ValueError("El parámetro --warmups no puede ser negativo.")

    for _ in range(args.warmups):
        res_warm = ejecutar_v3_mpi(
            n_registros=args.n_registros,
            ruta_datos=args.data,
            agrupacion=args.agrupacion,
            planificacion=args.planificacion,
            comm=comm,
            verbose=False,
        )
        err_msg = None
        if rank == 0 and args.ref_v1_npz:
            try:
                verificar_contra_referencia_npz(
                    res_warm, args.ref_v1_npz, tol=args.tol
                )
            except Exception as exc:
                err_msg = f"Fallo de verificación en warmup: {exc}"
        err_msg = comm.bcast(err_msg, root=0)
        if err_msg is not None:
            raise RuntimeError(err_msg)

    registros_reps = []
    for rep in range(1, args.reps + 1):
        res = ejecutar_v3_mpi(
            n_registros=args.n_registros,
            ruta_datos=args.data,
            agrupacion=args.agrupacion,
            planificacion=args.planificacion,
            comm=comm,
            verbose=(not args.quiet and args.reps == 1),
        )
        err_msg = None
        max_diff_prob = 0.0
        verificado = False
        if rank == 0 and args.ref_v1_npz:
            try:
                max_diff_prob = verificar_contra_referencia_npz(
                    res, args.ref_v1_npz, tol=args.tol
                )
                verificado = True
            except Exception as exc:
                err_msg = f"Fallo de verificación en rep {rep}: {exc}"
        err_msg = comm.bcast(err_msg, root=0)
        if err_msg is not None:
            raise RuntimeError(err_msg)

        if rank == 0:
            registros_reps.append(
                {
                    "rep": rep,
                    "procesos": res["procesos"],
                    "planificacion": res["planificacion"],
                    "agrupacion": res["agrupacion"],
                    "n_registros": res["registros_utilizados"],
                    "tiempo_total_s": res["tiempo_total"],
                    "tiempo_sin_carga_s": res["tiempo_sin_carga"],
                    "tiempo_carga_s": res["tiempo_carga"],
                    "tiempo_preparacion_s": res["tiempo_preparacion"],
                    "tiempo_broadcast_s": res["tiempo_broadcast"],
                    "tiempo_modelos_s": res["tiempo_paralelo"],
                    "tiempo_computo_max_s": res["tiempo_computo_max"],
                    "tiempo_comunicacion_s": res["tiempo_comunicacion"],
                    "desbalance_carga": res["desbalance_carga"],
                    "tiempo_meta_s": res["tiempo_meta"],
                    "tiempo_evaluacion_s": res["tiempo_evaluacion"],
                    "roc_auc": res["auc"],
                    "exactitud": res["exactitud"],
                    "max_diff_prob": max_diff_prob,
                    "verificado_v1": verificado,
                }
            )

    if rank == 0 and args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(registros_reps, fh, indent=2)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        if (
            MPI.Is_initialized()
            and not MPI.Is_finalized()
            and MPI.COMM_WORLD.Get_size() > 1
        ):
            MPI.COMM_WORLD.Abort(1)
        raise
