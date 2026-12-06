# Limitar los hilos ANTES de importar NumPy y las bibliotecas de modelos
# para evitar oversubscription dentro de cada worker en CPU.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import atexit
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory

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

# Estado compartido de solo lectura por worker (proceso o hilo).
_X_TRAIN_ARR = None
_X_TEST_ARR = None
_Y_TRAIN_ARR = None
_COLUMNAS = None
_SHM_REFERENCIAS = []
_LIMITADOR_WORKER = None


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
        "Indique la ruta con --data (por ejemplo, ../dataset/train.csv)."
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
        # ordenadas de mayor a menor carga estimada (LPT) para reducir desbalance.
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


def _df_vista(arreglo_2d):
    return pd.DataFrame(arreglo_2d, columns=_COLUMNAS, copy=False)


def _ejecutar_tarea(tarea):
    tipo = tarea["tipo"]
    nombre = tarea["modelo"]
    columna = tarea["columna"]
    plantilla = crear_modelo_base(nombre)

    if tipo == "final":
        t0 = time.perf_counter()
        modelo_final = clone(plantilla)
        modelo_final.fit(
            _df_vista(_X_TRAIN_ARR),
            pd.Series(_Y_TRAIN_ARR, copy=False),
        )
        t_fit = time.perf_counter() - t0

        t1 = time.perf_counter()
        valores = obtener_puntuaciones(modelo_final, _df_vista(_X_TEST_ARR))
        t_pred = time.perf_counter() - t1

        return {
            "tipo": "final",
            "modelo": nombre,
            "columna": columna,
            "valores": valores,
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
            _df_vista(_X_TRAIN_ARR[idx_tr]),
            pd.Series(_Y_TRAIN_ARR[idx_tr], copy=False),
        )
        valores = obtener_puntuaciones(
            modelo_pliegue,
            _df_vista(_X_TRAIN_ARR[idx_val]),
        )
        t_oof = time.perf_counter() - t0

        return {
            "tipo": "oof",
            "modelo": nombre,
            "columna": columna,
            "idx_val": idx_val,
            "valores": valores,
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
            _df_vista(_X_TRAIN_ARR[idx_tr]),
            pd.Series(_Y_TRAIN_ARR[idx_tr], copy=False),
        )
        pares_oof.append(
            (
                idx_val,
                obtener_puntuaciones(
                    modelo_pliegue, _df_vista(_X_TRAIN_ARR[idx_val])
                ),
            )
        )
    t_oof = time.perf_counter() - t0

    t1 = time.perf_counter()
    modelo_final = clone(plantilla)
    modelo_final.fit(
        _df_vista(_X_TRAIN_ARR),
        pd.Series(_Y_TRAIN_ARR, copy=False),
    )
    t_fit = time.perf_counter() - t1

    t2 = time.perf_counter()
    valores_test = obtener_puntuaciones(modelo_final, _df_vista(_X_TEST_ARR))
    t_pred = time.perf_counter() - t2

    return {
        "tipo": "modelo",
        "modelo": nombre,
        "columna": columna,
        "oof": pares_oof,
        "final": valores_test,
        "tiempo_oof": t_oof,
        "tiempo_entrenamiento_final": t_fit,
        "tiempo_prediccion": t_pred,
    }


def _crear_bloque_shm(arreglo):
    shm = SharedMemory(create=True, size=arreglo.nbytes)
    vista = np.ndarray(arreglo.shape, dtype=arreglo.dtype, buffer=shm.buf)
    vista[:] = arreglo
    return shm


def _cerrar_shm_worker():
    global _SHM_REFERENCIAS, _LIMITADOR_WORKER
    if _LIMITADOR_WORKER is not None:
        try:
            _LIMITADOR_WORKER.__exit__(None, None, None)
        except Exception:
            pass
        _LIMITADOR_WORKER = None
    while _SHM_REFERENCIAS:
        shm = _SHM_REFERENCIAS.pop()
        try:
            shm.close()
        except Exception:
            pass


def _inicializar_worker_proceso(metadatos_shm, columnas, metodo_inicio):
    global _X_TRAIN_ARR, _X_TEST_ARR, _Y_TRAIN_ARR, _COLUMNAS
    global _SHM_REFERENCIAS, _LIMITADOR_WORKER

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    _cerrar_shm_worker()
    _LIMITADOR_WORKER = threadpool_limits(limits=1)
    _LIMITADOR_WORKER.__enter__()

    arreglos = {}
    for clave, info in metadatos_shm.items():
        try:
            shm = SharedMemory(name=info["name"], create=False, track=False)
        except TypeError:
            shm = SharedMemory(name=info["name"], create=False)
            # Bajo fork los hijos comparten el resource_tracker del padre;
            # desregistrar en múltiples hijos provocaría KeyError. Solo en
            # spawn/forkserver cada hijo tiene un tracker independiente.
            if metodo_inicio != "fork":
                try:
                    resource_tracker.unregister(shm._name, "shared_memory")
                except Exception:
                    pass
        _SHM_REFERENCIAS.append(shm)
        vista = np.ndarray(
            tuple(info["shape"]),
            dtype=np.dtype(info["dtype"]),
            buffer=shm.buf,
        )
        vista.setflags(write=False)
        arreglos[clave] = vista

    atexit.register(_cerrar_shm_worker)
    _X_TRAIN_ARR = arreglos["X_train"]
    _X_TEST_ARR = arreglos["X_test"]
    _Y_TRAIN_ARR = arreglos["y_train"]
    _COLUMNAS = list(columnas)


def _ejecutar_en_procesos(tareas, X_train, X_test, y_train, workers):
    import multiprocessing as mp

    arreglos_fuente = {
        "X_train": np.ascontiguousarray(X_train.to_numpy(dtype=np.float64)),
        "X_test": np.ascontiguousarray(X_test.to_numpy(dtype=np.float64)),
        "y_train": np.ascontiguousarray(y_train.to_numpy()),
    }
    columnas = list(X_train.columns)
    metodo_inicio = mp.get_start_method(allow_none=True) or "fork"
    bloques_shm = []
    metadatos_shm = {}

    try:
        for clave, arr in arreglos_fuente.items():
            shm = _crear_bloque_shm(arr)
            bloques_shm.append(shm)
            metadatos_shm[clave] = {
                "name": shm.name,
                "shape": arr.shape,
                "dtype": arr.dtype.str,
            }

        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_inicializar_worker_proceso,
            initargs=(metadatos_shm, columnas, metodo_inicio),
        ) as ejecutor:
            futuros = [ejecutor.submit(_ejecutar_tarea, t) for t in tareas]
            return [futuro.result() for futuro in futuros]
    finally:
        for shm in bloques_shm:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


def _ejecutar_en_hilos(tareas, X_train, X_test, y_train, workers):
    global _X_TRAIN_ARR, _X_TEST_ARR, _Y_TRAIN_ARR, _COLUMNAS
    x_tr = np.ascontiguousarray(X_train.to_numpy(dtype=np.float64))
    x_te = np.ascontiguousarray(X_test.to_numpy(dtype=np.float64))
    y_tr = np.ascontiguousarray(y_train.to_numpy())
    x_tr.setflags(write=False)
    x_te.setflags(write=False)
    y_tr.setflags(write=False)

    _X_TRAIN_ARR = x_tr
    _X_TEST_ARR = x_te
    _Y_TRAIN_ARR = y_tr
    _COLUMNAS = list(X_train.columns)

    # El contexto threadpool_limits(limits=1) ya está activo una sola vez
    # en el hilo principal durante ejecutar_v2, evitando carreras entre hilos.
    with ThreadPoolExecutor(max_workers=workers) as ejecutor:
        futuros = [ejecutor.submit(_ejecutar_tarea, t) for t in tareas]
        return [futuro.result() for futuro in futuros]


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


def ejecutar_v2(
    modo="processes",
    workers=6,
    n_registros=NUM_REGISTROS,
    ruta_datos=ARCHIVO_DATOS,
    agrupacion="tareas",
    datos_precargados=None,
    verbose=True,
):
    if workers < 1:
        raise ValueError("El parámetro --workers debe ser al menos 1.")

    with threadpool_limits(limits=1):
        inicio_total = time.perf_counter()

        # 1. Carga de datos.
        inicio = time.perf_counter()
        if datos_precargados is not None:
            datos = datos_precargados
        else:
            ruta_resuelta = resolver_ruta_datos(ruta_datos)
            datos = pd.read_csv(ruta_resuelta)
        tiempo_carga = time.perf_counter() - inicio

        if "target" not in datos.columns or "ID_code" not in datos.columns:
            raise ValueError(
                "el archivo debe contener las columnas 'target' e 'ID_code'."
            )

        total_registros = len(datos)

        # 2. Preparación y partición estratificada (idéntica a V1_secuencial.py).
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

        X = datos_muestra.drop(columns=["target", "ID_code"])
        y = datos_muestra["target"]

        X_train, X_test, y_train, y_test = train_test_split(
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
        pliegues = list(validacion.split(X_train, y_train))

        columnas_modelo = {
            nombre: idx for idx, nombre in enumerate(NOMBRES_MODELOS)
        }
        tareas = construir_tareas(
            agrupacion=agrupacion,
            columnas_modelo=columnas_modelo,
            pliegues=pliegues,
            n_registros=len(datos_muestra),
        )

        meta_train = np.zeros((len(X_train), len(NOMBRES_MODELOS)))
        meta_test = np.zeros((len(X_test), len(NOMBRES_MODELOS)))
        tiempo_preparacion = time.perf_counter() - inicio

        if verbose:
            print(f"\nV2 ({modo}, workers={workers}, agrupacion={agrupacion})")
            print(f"registros en el archivo: {total_registros}")
            print(f"registros utilizados: {len(datos_muestra)}")
            print(f"entrenamiento: {len(X_train)}")
            print(f"prueba: {len(X_test)}")
            print(f"variables de entrada: {X.shape[1]}")
            print(f"pliegues para stacking: {NUM_PLIEGUES}")
            print(f"tareas paralelas planificadas: {len(tareas)}\n")

        # 3. Entrenamiento OOF, reentrenamiento final y predicción en paralelo.
        inicio = time.perf_counter()
        if modo == "processes":
            resultados = _ejecutar_en_procesos(
                tareas, X_train, X_test, y_train, workers
            )
        elif modo == "threads":
            resultados = _ejecutar_en_hilos(
                tareas, X_train, X_test, y_train, workers
            )
        else:
            raise ValueError(f"Modo no soportado: {modo}")

        tiempos_modelos = _acumular_resultados(
            resultados, meta_train, meta_test
        )
        tiempo_paralelo = time.perf_counter() - inicio

        # 4. Entrenamiento del meta-aprendiz (secuencial, barrera ya cumplida).
        inicio = time.perf_counter()
        meta_aprendiz = LogisticRegression(
            max_iter=1000,
            random_state=SEMILLA,
        )
        meta_aprendiz.fit(meta_train, y_train)
        tiempo_meta = time.perf_counter() - inicio

        # 5. Evaluación final.
        inicio = time.perf_counter()
        probabilidades = meta_aprendiz.predict_proba(meta_test)[:, 1]
        predicciones = meta_aprendiz.predict(meta_test)

        auc = float(roc_auc_score(y_test, probabilidades))
        exactitud = float(accuracy_score(y_test, predicciones))
        matriz = confusion_matrix(y_test, predicciones)
        tiempo_evaluacion = time.perf_counter() - inicio

        tiempo_total = time.perf_counter() - inicio_total
        tiempo_sin_carga = tiempo_total - tiempo_carga

        if verbose:
            print("resultados")
            print(f"ROC-AUC: {auc:.4f}")
            print(f"exactitud: {exactitud:.4f}")
            print("matriz de confusión:")
            print(matriz)

            print("\ntiempos")
            print(f" carga de datos: {tiempo_carga:.2f} segundos")
            print(f"preparación de datos: {tiempo_preparacion:.2f} segundos")
            print(
                f"fase paralela de modelos base (pared): "
                f"{tiempo_paralelo:.2f} segundos"
            )

            for nombre in NOMBRES_MODELOS:
                t_mod = tiempos_modelos[nombre]
                print(f"\n{nombre} (tiempo CPU acumulado en workers):")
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
            "auc": auc,
            "exactitud": exactitud,
            "matriz": matriz,
            "meta_train": meta_train,
            "meta_test": meta_test,
            "probabilidades": probabilidades,
            "predicciones": predicciones,
            "tiempo_carga": tiempo_carga,
            "tiempo_preparacion": tiempo_preparacion,
            "tiempo_paralelo": tiempo_paralelo,
            "tiempo_meta": tiempo_meta,
            "tiempo_evaluacion": tiempo_evaluacion,
            "tiempo_sin_carga": tiempo_sin_carga,
            "tiempo_total": tiempo_total,
            "tiempos_modelos": tiempos_modelos,
            "registros_utilizados": len(datos_muestra),
        }


def construir_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Hito 2: Stacking paralelo en memoria compartida (procesos POSIX "
            "SharedMemory o hilos) manteniendo equivalencia con V1_secuencial.py."
        )
    )
    parser.add_argument(
        "--modo",
        choices=("processes", "threads"),
        default="processes",
        help="Backend de memoria compartida en CPU (default: processes).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Cantidad de procesos o hilos trabajadores (default: 6).",
    )
    parser.add_argument(
        "--n-registros",
        type=int,
        default=NUM_REGISTROS,
        help="Subconjunto estratificado de registros a usar (default: 3000).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=ARCHIVO_DATOS,
        help="Ruta al archivo train.csv (default: busca train.csv o ../dataset/train.csv).",
    )
    parser.add_argument(
        "--agrupacion",
        choices=("tareas", "modelos"),
        default="tareas",
        help="Granularidad de Foster: 12 tareas finas (default) o 3 modelos.",
    )
    return parser


def main():
    args = construir_parser().parse_args()
    ejecutar_v2(
        modo=args.modo,
        workers=args.workers,
        n_registros=args.n_registros,
        ruta_datos=args.data,
        agrupacion=args.agrupacion,
        verbose=True,
    )


if __name__ == "__main__":
    main()
