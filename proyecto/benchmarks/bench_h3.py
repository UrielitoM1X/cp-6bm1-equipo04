# Script reproducible de benchmarking y verificación numérica para el Hito 3 (V3 MPI).
# Limitar hilos de BLAS/OpenMP ANTES de importar bibliotecas numéricas.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

DIR_SCRIPTS = Path(__file__).resolve().parent
DIR_PROYECTO = DIR_SCRIPTS.parent
DIR_SRC = DIR_PROYECTO / "src"
for ruta_dir in (DIR_SCRIPTS, DIR_SRC):
    if str(ruta_dir) not in sys.path:
        sys.path.insert(0, str(ruta_dir))

import V2_memoria_compartida as v2  # noqa: E402
import bench_h2 as bh2  # noqa: E402


def _parse_enteros(cadena):
    return [int(x.strip()) for x in cadena.split(",") if x.strip()]


def _media_std(valores):
    arr = np.asarray(valores, dtype=float)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), std


def _soporta_oversubscribe(launcher):
    """Detecta si el lanzador MPI (ej. OpenMPI 4.x/5.x) admite --oversubscribe."""
    for flag in ("--help", "--version"):
        try:
            proc = subprocess.run(
                [launcher, flag],
                text=True,
                capture_output=True,
                check=False,
            )
            salida = ((proc.stdout or "") + "\n" + (proc.stderr or "")).lower()
            if "--oversubscribe" in salida or "open mpi" in salida:
                return True
        except OSError:
            return False
    return False


def _guardar_referencia_v1(ref_v1, ruta_npz):
    np.savez(
        ruta_npz,
        meta_train=ref_v1["meta_train"],
        meta_test=ref_v1["meta_test"],
        probabilidades=ref_v1["probabilidades"],
        predicciones=ref_v1["predicciones"],
        matriz=ref_v1["matriz"],
        auc=np.array(ref_v1["auc"], dtype=np.float64),
        exactitud=np.array(ref_v1["exactitud"], dtype=np.float64),
    )


def _construir_fila_v1(n_registros, rep, res):
    n_efectivo = len(res["meta_train"]) + len(res["meta_test"])
    return {
        "variante": "V1",
        "modo": "sequential",
        "agrupacion": "secuencial",
        "n_registros": n_efectivo if n_efectivo > 0 else n_registros,
        "workers": 1,
        "rep": rep,
        "tiempo_total_s": f"{res['tiempo_total']:.6f}",
        "tiempo_sin_carga_s": f"{res['tiempo_sin_carga']:.6f}",
        "tiempo_carga_s": f"{res['tiempo_carga']:.6f}",
        "tiempo_preparacion_s": f"{res['tiempo_preparacion']:.6f}",
        "tiempo_broadcast_s": f"{0.0:.6f}",
        "tiempo_modelos_s": f"{res['tiempo_paralelo']:.6f}",
        "tiempo_computo_max_s": f"{res['tiempo_paralelo']:.6f}",
        "tiempo_comunicacion_s": f"{0.0:.6f}",
        "desbalance_carga": f"{0.0:.6f}",
        "tiempo_meta_s": f"{res['tiempo_meta']:.6f}",
        "tiempo_evaluacion_s": f"{res['tiempo_evaluacion']:.6f}",
        "roc_auc": f"{res['auc']:.6f}",
        "exactitud": f"{res['exactitud']:.6f}",
        "max_diff_prob": f"{0.0:.3e}",
        "verificado_v1": True,
    }


def _construir_fila_v3(registro):
    return {
        "variante": "V3",
        "modo": f"mpi_{registro['planificacion']}",
        "agrupacion": registro["agrupacion"],
        "n_registros": registro["n_registros"],
        "workers": registro["procesos"],
        "rep": registro["rep"],
        "tiempo_total_s": f"{registro['tiempo_total_s']:.6f}",
        "tiempo_sin_carga_s": f"{registro['tiempo_sin_carga_s']:.6f}",
        "tiempo_carga_s": f"{registro['tiempo_carga_s']:.6f}",
        "tiempo_preparacion_s": f"{registro['tiempo_preparacion_s']:.6f}",
        "tiempo_broadcast_s": f"{registro['tiempo_broadcast_s']:.6f}",
        "tiempo_modelos_s": f"{registro['tiempo_modelos_s']:.6f}",
        "tiempo_computo_max_s": f"{registro['tiempo_computo_max_s']:.6f}",
        "tiempo_comunicacion_s": f"{registro['tiempo_comunicacion_s']:.6f}",
        "desbalance_carga": f"{registro['desbalance_carga']:.6f}",
        "tiempo_meta_s": f"{registro['tiempo_meta_s']:.6f}",
        "tiempo_evaluacion_s": f"{registro['tiempo_evaluacion_s']:.6f}",
        "roc_auc": f"{registro['roc_auc']:.6f}",
        "exactitud": f"{registro['exactitud']:.6f}",
        "max_diff_prob": f"{registro['max_diff_prob']:.3e}",
        "verificado_v1": bool(registro["verificado_v1"]),
    }


def ejecutar_bloque_v3_mpi(
    launcher,
    usar_oversubscribe,
    extra_args,
    hostfile,
    procesos,
    n_registros,
    ruta_datos,
    agrupacion,
    planificacion,
    warmups,
    reps,
    ruta_ref_npz,
    tol,
):
    script_v3 = DIR_SRC / "V3_distribuida_mpi.py"
    if not script_v3.is_file():
        raise FileNotFoundError(f"No se encontró {script_v3}")

    with tempfile.TemporaryDirectory() as tmpdir:
        ruta_json = Path(tmpdir) / "v3_reps.json"
        cmd = [launcher]
        if usar_oversubscribe:
            cmd.append("--oversubscribe")
        if hostfile:
            cmd.extend(["--hostfile", str(hostfile)])
        if extra_args:
            cmd.extend(shlex.split(extra_args))

        cmd.extend(
            [
                "-np",
                str(procesos),
                sys.executable,
                str(script_v3),
                "--n-registros",
                str(n_registros),
                "--data",
                str(ruta_datos),
                "--agrupacion",
                agrupacion,
                "--planificacion",
                planificacion,
                "--warmups",
                str(warmups),
                "--reps",
                str(reps),
                "--ref-v1-npz",
                str(ruta_ref_npz),
                "--tol",
                str(tol),
                "--json-out",
                str(ruta_json),
                "--quiet",
            ]
        )

        env = os.environ.copy()
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[var] = "1"

        proc = subprocess.run(
            cmd,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Falló V3 MPI (P={procesos}, planificacion={planificacion}, N={n_registros}).\n"
                f"Comando: {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\n"
                f"STDERR:\n{proc.stderr}"
            )

        with ruta_json.open("r", encoding="utf-8") as fh:
            return json.load(fh)


def construir_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark reproducible Hito 3 (V1 secuencial vs V3 distribuida MPI, "
            "con calentamiento, >=5 repeticiones y verificación estricta contra V1)."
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
        help="Lista de valores de --n-registros separados por comas; 0 usa el dataset completo (default: 1000,2000,3000).",
    )
    parser.add_argument(
        "--procesos-list",
        default="1,2,3,4,6,12",
        help="Lista de procesos MPI (-np) a evaluar separados por comas (default: 1,2,3,4,6,12).",
    )
    parser.add_argument(
        "--planificaciones",
        default="estatica,dinamica",
        help="Políticas MPI a evaluar separadas por comas (default: estatica,dinamica).",
    )
    parser.add_argument(
        "--agrupacion",
        choices=("tareas", "modelos"),
        default="tareas",
        help="Agrupación de tareas distribuidas en V3 (default: tareas).",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=5,
        help="Repeticiones medidas por configuración tras calentamiento (mínimo: 5).",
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
        help="Tolerancia numérica máxima permitida entre V1 y V3 (default: 1e-10).",
    )
    parser.add_argument(
        "--mpi-launcher",
        default="mpirun",
        help="Ejecutable lanzador de MPI (default: mpirun).",
    )
    parser.add_argument(
        "--hostfile",
        default=None,
        help="Archivo hostfile opcional para ejecución distribuida en múltiples nodos.",
    )
    parser.add_argument(
        "--mpirun-extra-args",
        default="",
        help="Argumentos extra para mpirun entre comillas (opcional).",
    )
    parser.add_argument(
        "--out",
        default=str(DIR_PROYECTO / "results" / "h3" / "h3_mediciones.csv"),
        help="Ruta del archivo CSV de salida.",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="Permite ejecutar menos de 5 repeticiones sólo para pruebas rápidas.",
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
        raise ValueError(
            "Se requiere al menos 1 corrida de calentamiento (--warmups >= 1)."
        )

    launcher = shutil.which(args.mpi_launcher)
    if not launcher:
        raise FileNotFoundError(
            f"No se encontró el lanzador MPI '{args.mpi_launcher}' en PATH. "
            "Instale OpenMPI con: sudo apt install -y openmpi-bin libopenmpi-dev"
        )

    usar_oversubscribe = _soporta_oversubscribe(launcher)
    ruta_datos = v2.resolver_ruta_datos(args.data)
    tamanos = _parse_enteros(args.tamanos)
    procesos_list = _parse_enteros(args.procesos_list)
    planificaciones = [
        p.strip() for p in args.planificaciones.split(",") if p.strip()
    ]
    planificaciones_validas = {"estatica", "dinamica"}
    invalidas = [p for p in planificaciones if p not in planificaciones_validas]
    if invalidas or not planificaciones:
        raise ValueError(
            f"Planificaciones no soportadas: {invalidas}. "
            f"Valores permitidos: {sorted(planificaciones_validas)}."
        )

    print("Version 3 (MPI) - Benchmark Reproducible y Verificación Numérica (V1 vs V3)")
    print()
    print(f"Lanzador MPI:    {launcher} (oversubscribe={usar_oversubscribe})")
    print(f"Datos:           {ruta_datos}")
    print(f"Tamaños (N):     {tamanos}")
    print(f"Planificaciones: {planificaciones} (agrupacion={args.agrupacion})")
    print(f"Procesos (-np):  {procesos_list}")
    print(f"Protocolo:       {args.warmups} calentamiento(s) + {args.reps} repeticiones")

    if not args.skip_v1_cli_check:
        ref_cli = bh2.verificar_contra_script_v1(ruta_datos)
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
        "tiempo_broadcast_s",
        "tiempo_modelos_s",
        "tiempo_computo_max_s",
        "tiempo_comunicacion_s",
        "desbalance_carga",
        "tiempo_meta_s",
        "tiempo_evaluacion_s",
        "roc_auc",
        "exactitud",
        "max_diff_prob",
        "verificado_v1",
    ]

    with tempfile.TemporaryDirectory() as tmp_ref_dir:
        with ruta_salida.open("w", newline="", encoding="utf-8") as archivo_csv:
            writer = csv.DictWriter(archivo_csv, fieldnames=campos)
            writer.writeheader()

            for n in tamanos:
                etiqueta_n = "completo (0)" if n <= 0 else str(n)
                print(f"\nTamaño del problema: n_registros = {etiqueta_n}")

                # 1. Línea base V1 secuencial (calentamiento + repeticiones).
                ref_v1 = None
                for _ in range(args.warmups):
                    ref_v1 = bh2.ejecutar_v1_secuencial_en_memoria(n, ruta_datos)

                tiempos_v1 = []
                tiempos_v1_sin_carga = []
                for rep in range(1, args.reps + 1):
                    res_v1 = bh2.ejecutar_v1_secuencial_en_memoria(n, ruta_datos)
                    if ref_v1 is None:
                        ref_v1 = res_v1
                    writer.writerow(_construir_fila_v1(n, rep, res_v1))
                    archivo_csv.flush()
                    tiempos_v1.append(res_v1["tiempo_total"])
                    tiempos_v1_sin_carga.append(res_v1["tiempo_sin_carga"])

                m_v1, s_v1 = _media_std(tiempos_v1)
                ms_v1, ss_v1 = _media_std(tiempos_v1_sin_carga)
                print(
                    f"  [V1 sequential   | P= 1] total = {m_v1:6.3f} +- {s_v1:5.3f} s | "
                    f"sin_carga = {ms_v1:6.3f} +- {ss_v1:5.3f} s | "
                    f"AUC = {ref_v1['auc']:.4f}"
                )

                ruta_ref_npz = Path(tmp_ref_dir) / f"ref_v1_n{n}.npz"
                _guardar_referencia_v1(ref_v1, ruta_ref_npz)

                # 2. Configuraciones distribuidas V3 MPI.
                for planificacion in planificaciones:
                    for p in procesos_list:
                        registros = ejecutar_bloque_v3_mpi(
                            launcher=launcher,
                            usar_oversubscribe=usar_oversubscribe,
                            extra_args=args.mpirun_extra_args,
                            hostfile=args.hostfile,
                            procesos=p,
                            n_registros=n,
                            ruta_datos=ruta_datos,
                            agrupacion=args.agrupacion,
                            planificacion=planificacion,
                            warmups=args.warmups,
                            reps=args.reps,
                            ruta_ref_npz=ruta_ref_npz,
                            tol=args.tol,
                        )

                        for reg in registros:
                            writer.writerow(_construir_fila_v3(reg))
                        archivo_csv.flush()

                        tiempos_v3 = [r["tiempo_total_s"] for r in registros]
                        tiempos_v3_sc = [r["tiempo_sin_carga_s"] for r in registros]
                        tiempos_comm = [r["tiempo_comunicacion_s"] for r in registros]
                        diffs = [r["max_diff_prob"] for r in registros]

                        m_v3, s_v3 = _media_std(tiempos_v3)
                        ms_v3, ss_v3 = _media_std(tiempos_v3_sc)
                        m_comm, _ = _media_std(tiempos_comm)
                        sp = m_v1 / m_v3 if m_v3 > 0 else float("nan")

                        print(
                            f"  [V3 mpi_{planificacion:<8} | P={p:2d}] "
                            f"total = {m_v3:6.3f} +- {s_v3:5.3f} s | "
                            f"sin_carga = {ms_v3:6.3f} +- {ss_v3:5.3f} s | "
                            f"comm = {m_comm:5.3f} s | S_p = {sp:4.2f}x | "
                            f"max_diff = {max(diffs):.2e}"
                        )

    print(f"\nMediciones guardadas en: {ruta_salida}")


if __name__ == "__main__":
    main()
