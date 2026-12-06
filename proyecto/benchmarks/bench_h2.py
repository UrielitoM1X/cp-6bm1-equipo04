# Script reproducible de benchmarking y verificación numérica para el Hito 2.
# Limitar hilos de BLAS/OpenMP ANTES de importar bibliotecas numéricas.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

DIR_SCRIPTS = Path(__file__).resolve().parent
DIR_PROYECTO = DIR_SCRIPTS.parent
DIR_SRC = DIR_PROYECTO / "src"
if str(DIR_SRC) not in sys.path:
    sys.path.insert(0, str(DIR_SRC))

import V2_memoria_compartida as v2  # noqa: E402


def ejecutar_v1_secuencial_en_memoria(
    n_registros=v2.NUM_REGISTROS,
    ruta_datos=v2.ARCHIVO_DATOS,
):
    """Ejecuta exactamente el flujo secuencial de V1_secuencial.py sin pools ni IPC."""
    with threadpool_limits(limits=1):
        inicio_total = time.perf_counter()

        inicio = time.perf_counter()
        ruta_resuelta = v2.resolver_ruta_datos(ruta_datos)
        datos = pd.read_csv(ruta_resuelta)
        tiempo_carga = time.perf_counter() - inicio

        if "target" not in datos.columns or "ID_code" not in datos.columns:
            raise ValueError(
                "el archivo debe contener las columnas 'target' e 'ID_code'."
            )

        total_registros = len(datos)

        inicio = time.perf_counter()
        if n_registros is not None and 0 < n_registros < total_registros:
            datos, _ = train_test_split(
                datos,
                train_size=n_registros,
                stratify=datos["target"],
                random_state=v2.SEMILLA,
            )

        X = datos.drop(columns=["target", "ID_code"])
        y = datos["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            stratify=y,
            random_state=v2.SEMILLA,
        )
        tiempo_preparacion = time.perf_counter() - inicio

        modelos = {
            nombre: v2.crear_modelo_base(nombre)
            for nombre in v2.NOMBRES_MODELOS
        }

        validacion = StratifiedKFold(
            n_splits=v2.NUM_PLIEGUES,
            shuffle=True,
            random_state=v2.SEMILLA,
        )

        meta_train = np.zeros((len(X_train), len(modelos)))
        meta_test = np.zeros((len(X_test), len(modelos)))

        inicio_modelos = time.perf_counter()
        for columna, (nombre, modelo) in enumerate(modelos.items()):
            for indices_train, indices_val in validacion.split(X_train, y_train):
                modelo_pliegue = clone(modelo)
                modelo_pliegue.fit(
                    X_train.iloc[indices_train],
                    y_train.iloc[indices_train],
                )
                meta_train[indices_val, columna] = v2.obtener_puntuaciones(
                    modelo_pliegue,
                    X_train.iloc[indices_val],
                )

            modelo_final = clone(modelo)
            modelo_final.fit(X_train, y_train)
            meta_test[:, columna] = v2.obtener_puntuaciones(
                modelo_final,
                X_test,
            )
        tiempo_modelos = time.perf_counter() - inicio_modelos

        inicio = time.perf_counter()
        meta_aprendiz = LogisticRegression(
            max_iter=1000,
            random_state=v2.SEMILLA,
        )
        meta_aprendiz.fit(meta_train, y_train)
        tiempo_meta = time.perf_counter() - inicio

        inicio = time.perf_counter()
        probabilidades = meta_aprendiz.predict_proba(meta_test)[:, 1]
        predicciones = meta_aprendiz.predict(meta_test)

        auc = float(roc_auc_score(y_test, probabilidades))
        exactitud = float(accuracy_score(y_test, predicciones))
        matriz = confusion_matrix(y_test, predicciones)
        tiempo_evaluacion = time.perf_counter() - inicio

        tiempo_total = time.perf_counter() - inicio_total
        tiempo_sin_carga = tiempo_total - tiempo_carga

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
            "tiempo_paralelo": tiempo_modelos,
            "tiempo_meta": tiempo_meta,
            "tiempo_evaluacion": tiempo_evaluacion,
            "tiempo_sin_carga": tiempo_sin_carga,
            "tiempo_total": tiempo_total,
        }


def verificar_contra_script_v1(ruta_datos):
    """Ejecuta proyecto/src/V1_secuencial.py intacto (n=3000) y contrasta métricas."""
    script_v1 = DIR_SRC / "V1_secuencial.py"
    if not script_v1.is_file():
        raise FileNotFoundError(f"No se encontró {script_v1}")

    ruta_abs = Path(v2.resolver_ruta_datos(ruta_datos)).resolve()
    ref_3000 = ejecutar_v1_secuencial_en_memoria(3000, str(ruta_abs))

    with tempfile.TemporaryDirectory() as tmpdir:
        enlace = Path(tmpdir) / "train.csv"
        enlace.symlink_to(ruta_abs)

        env = os.environ.copy()
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[var] = "1"

        proc = subprocess.run(
            [sys.executable, str(script_v1)],
            cwd=tmpdir,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )

    m_auc = re.search(r"ROC-AUC:\s*([0-9.]+)", proc.stdout)
    m_acc = re.search(r"exactitud:\s*([0-9.]+)", proc.stdout)
    if not m_auc or not m_acc:
        raise RuntimeError(
            "No fue posible extraer métricas de la salida de V1_secuencial.py:\n"
            + proc.stdout
        )

    auc_cli = float(m_auc.group(1))
    acc_cli = float(m_acc.group(1))

    # V1_secuencial.py imprime métricas redondeadas a 4 decimales (:.4f).
    if abs(auc_cli - round(ref_3000["auc"], 4)) > 1e-6 or abs(
        acc_cli - round(ref_3000["exactitud"], 4)
    ) > 1e-6:
        raise AssertionError(
            f"Discrepancia con V1_secuencial.py: CLI=({auc_cli}, {acc_cli}) "
            f"vs ref=({ref_3000['auc']:.6f}, {ref_3000['exactitud']:.6f})"
        )
    return ref_3000


def verificar_equivalencia_estricta(ref_v1, res_v2, tol=1e-10):
    """Verifica equivalencia numérica estricta entre V1 secuencial y V2 paralela."""
    diff_meta_train = float(
        np.max(np.abs(ref_v1["meta_train"] - res_v2["meta_train"]))
    )
    diff_meta_test = float(
        np.max(np.abs(ref_v1["meta_test"] - res_v2["meta_test"]))
    )
    diff_prob = float(
        np.max(np.abs(ref_v1["probabilidades"] - res_v2["probabilidades"]))
    )
    diff_auc = abs(ref_v1["auc"] - res_v2["auc"])
    diff_acc = abs(ref_v1["exactitud"] - res_v2["exactitud"])

    mismos_preds = np.array_equal(
        ref_v1["predicciones"], res_v2["predicciones"]
    )
    misma_matriz = np.array_equal(ref_v1["matriz"], res_v2["matriz"])

    max_diff = max(diff_meta_train, diff_meta_test, diff_prob, diff_auc, diff_acc)
    if max_diff > tol or not mismos_preds or not misma_matriz:
        raise AssertionError(
            f"Fallo de equivalencia V1 vs V2: max_diff={max_diff:.3e} "
            f"(tol={tol:.1e}), preds_iguales={mismos_preds}, "
            f"matriz_igual={misma_matriz}"
        )
    return diff_prob


def _parse_enteros(cadena):
    return [int(x.strip()) for x in cadena.split(",") if x.strip()]


def _media_std(valores):
    arr = np.asarray(valores, dtype=float)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), std


def _construir_fila(
    variante,
    modo,
    agrupacion,
    n_registros,
    workers,
    rep,
    res,
    max_diff_prob,
    verificado_v1,
):
    return {
        "variante": variante,
        "modo": modo,
        "agrupacion": agrupacion,
        "n_registros": n_registros,
        "workers": workers,
        "rep": rep,
        "tiempo_total_s": f"{res['tiempo_total']:.6f}",
        "tiempo_sin_carga_s": f"{res['tiempo_sin_carga']:.6f}",
        "tiempo_carga_s": f"{res['tiempo_carga']:.6f}",
        "tiempo_preparacion_s": f"{res['tiempo_preparacion']:.6f}",
        "tiempo_modelos_s": f"{res['tiempo_paralelo']:.6f}",
        "tiempo_meta_s": f"{res['tiempo_meta']:.6f}",
        "tiempo_evaluacion_s": f"{res['tiempo_evaluacion']:.6f}",
        "roc_auc": f"{res['auc']:.6f}",
        "exactitud": f"{res['exactitud']:.6f}",
        "max_diff_prob": f"{max_diff_prob:.3e}",
        "verificado_v1": verificado_v1,
    }


def construir_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark reproducible Hito 2 (calentamiento + >=5 repeticiones + "
            "verificación estricta contra V1_secuencial.py)."
        )
    )
    parser.add_argument(
        "--data",
        default="train.csv",
        help="Ruta al archivo train.csv.",
    )
    parser.add_argument(
        "--tamanos",
        default="1000,2000,3000",
        help="Lista de valores de --n-registros separados por comas (default: 1000,2000,3000).",
    )
    parser.add_argument(
        "--workers-list",
        default="1,2,3,4,6,12",
        help="Lista de workers a evaluar separados por comas (default: 1,2,3,4,6,12).",
    )
    parser.add_argument(
        "--modos",
        default="processes,threads",
        help="Modos de V2 separados por comas (default: processes,threads).",
    )
    parser.add_argument(
        "--agrupacion",
        choices=("tareas", "modelos"),
        default="tareas",
        help="Agrupación de tareas paralelas en V2 (default: tareas).",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=5,
        help="Repeticiones medidas por configuración tras calentamiento (mínimo recomendado: 5).",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=1,
        help="Corridas de calentamiento por configuración antes de medir (default: 1).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-10,
        help="Tolerancia numérica máxima permitida entre V1 y V2 (default: 1e-10).",
    )
    parser.add_argument(
        "--out",
        default=str(DIR_PROYECTO / "results" / "h2" / "h2_mediciones.csv"),
        help="Ruta del archivo CSV de salida.",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="Permite ejecutar menos de 5 repeticiones sólo para pruebas rápidas de humo.",
    )
    parser.add_argument(
        "--skip-v1-cli-check",
        action="store_true",
        help="Omite la invocación por subproceso de V1_secuencial.py.",
    )
    return parser


def main():
    args = construir_parser().parse_args()
    if args.reps < 5 and not args.allow_short:
        raise ValueError(
            "La rúbrica exige al menos 5 repeticiones (--reps >= 5). "
            "Use --allow-short únicamente para pruebas rápidas."
        )
    if args.warmups < 1 and not args.allow_short:
        raise ValueError("Se requiere al menos 1 corrida de calentamiento (--warmups >= 1).")

    ruta_datos = v2.resolver_ruta_datos(args.data)
    tamanos = _parse_enteros(args.tamanos)
    workers_list = _parse_enteros(args.workers_list)
    modos = [m.strip() for m in args.modos.split(",") if m.strip()]

    print("Version 2 - Benchmark Reproducible y Verificación Numérica (V1 vs V2)")
    print()
    print(f"Datos:        {ruta_datos}")
    print(f"Size (N):  {tamanos}")
    print(f"Modos V2:     {modos} (agrupacion={args.agrupacion})")
    print(f"Workers:      {workers_list}")
    print(f"Protocolo:    {args.warmups} calentamiento(s) + {args.reps} repeticiones")

    if not args.skip_v1_cli_check:
        ref_cli = verificar_contra_script_v1(ruta_datos)
        print(
            f"  OK -> V1_secuencial.py coincide exactamente "
            f"(ROC-AUC={ref_cli['auc']:.4f}, exactitud={ref_cli['exactitud']:.4f})"
        )

    ruta_salida = Path(args.out)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    campos = [
        "variante",
        "modo",
        "agrupacion",
        "n_registros",
        "workers",
        "rep",
        "tiempo_total_s",
        "tiempo_sin_carga_s",
        "tiempo_carga_s",
        "tiempo_preparacion_s",
        "tiempo_modelos_s",
        "tiempo_meta_s",
        "tiempo_evaluacion_s",
        "roc_auc",
        "exactitud",
        "max_diff_prob",
        "verificado_v1",
    ]

    with ruta_salida.open("w", newline="", encoding="utf-8") as archivo_csv:
        writer = csv.DictWriter(archivo_csv, fieldnames=campos)
        writer.writeheader()

        for n in tamanos:
            print(f"Tamano del problema: n_registros = {n}")

            # 1. Línea base V1 secuencial (calentamiento + repeticiones).
            ref_v1 = None
            for _ in range(args.warmups):
                ref_v1 = ejecutar_v1_secuencial_en_memoria(n, ruta_datos)

            tiempos_v1 = []
            tiempos_v1_sin_carga = []
            for rep in range(1, args.reps + 1):
                res_v1 = ejecutar_v1_secuencial_en_memoria(n, ruta_datos)
                if ref_v1 is None:
                    ref_v1 = res_v1
                writer.writerow(
                    _construir_fila(
                        variante="V1",
                        modo="sequential",
                        agrupacion="secuencial",
                        n_registros=n,
                        workers=1,
                        rep=rep,
                        res=res_v1,
                        max_diff_prob=0.0,
                        verificado_v1=True,
                    )
                )
                archivo_csv.flush()
                tiempos_v1.append(res_v1["tiempo_total"])
                tiempos_v1_sin_carga.append(res_v1["tiempo_sin_carga"])

            m_v1, s_v1 = _media_std(tiempos_v1)
            ms_v1, ss_v1 = _media_std(tiempos_v1_sin_carga)
            print(
                f"  [V1 sequential | w= 1] total = {m_v1:6.3f} +- {s_v1:5.3f} s | "
                f"sin_carga = {ms_v1:6.3f} +- {ss_v1:5.3f} s | "
                f"AUC = {ref_v1['auc']:.4f}"
            )

            # 2. Configuraciones paralelas V2.
            for modo in modos:
                for w in workers_list:
                    for _ in range(args.warmups):
                        res_warm = v2.ejecutar_v2(
                            modo=modo,
                            workers=w,
                            n_registros=n,
                            ruta_datos=ruta_datos,
                            agrupacion=args.agrupacion,
                            verbose=False,
                        )
                        verificar_equivalencia_estricta(
                            ref_v1, res_warm, tol=args.tol
                        )

                    tiempos_v2 = []
                    tiempos_v2_sin_carga = []
                    diffs = []

                    for rep in range(1, args.reps + 1):
                        res_v2 = v2.ejecutar_v2(
                            modo=modo,
                            workers=w,
                            n_registros=n,
                            ruta_datos=ruta_datos,
                            agrupacion=args.agrupacion,
                            verbose=False,
                        )
                        diff_prob = verificar_equivalencia_estricta(
                            ref_v1, res_v2, tol=args.tol
                        )
                        writer.writerow(
                            _construir_fila(
                                variante="V2",
                                modo=modo,
                                agrupacion=args.agrupacion,
                                n_registros=n,
                                workers=w,
                                rep=rep,
                                res=res_v2,
                                max_diff_prob=diff_prob,
                                verificado_v1=True,
                            )
                        )
                        archivo_csv.flush()
                        tiempos_v2.append(res_v2["tiempo_total"])
                        tiempos_v2_sin_carga.append(res_v2["tiempo_sin_carga"])
                        diffs.append(diff_prob)

                    m_v2, s_v2 = _media_std(tiempos_v2)
                    ms_v2, ss_v2 = _media_std(tiempos_v2_sin_carga)
                    sp = m_v1 / m_v2 if m_v2 > 0 else float("nan")
                    print(
                        f"  [V2 {modo:<9} | w={w:2d}] total = {m_v2:6.3f} +- {s_v2:5.3f} s | "
                        f"sin_carga = {ms_v2:6.3f} +- {ss_v2:5.3f} s | "
                        f"S_p = {sp:4.2f}x | max_diff = {max(diffs):.2e}"
                    )


if __name__ == "__main__":
    main()
