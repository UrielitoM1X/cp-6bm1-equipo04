# Cálculo de métricas paralelas distribuidas (Amdahl, Gustafson-Barsis, Karp-Flatt)
# y generación de gráficas para la versión 3 (MPI) y comparativa V1 vs V2 vs V3.
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICAS_TIEMPO = ("tiempo_total_s", "tiempo_sin_carga_s")
COLUMNAS_GRUPO = ["variante", "modo", "agrupacion", "n_registros", "workers"]


def cargar_y_agregar(ruta_csv: Path, metrica: str):
    df = pd.read_csv(ruta_csv)
    requeridas = set(COLUMNAS_GRUPO) | {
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
    }
    faltantes = requeridas - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas en {ruta_csv}: {sorted(faltantes)}")

    agrupado = df.groupby(COLUMNAS_GRUPO, as_index=False).agg(
        reps=("tiempo_total_s", "count"),
        tt_mean=("tiempo_total_s", "mean"),
        tt_std=(
            "tiempo_total_s",
            lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        ),
        ts_mean=("tiempo_sin_carga_s", "mean"),
        ts_std=(
            "tiempo_sin_carga_s",
            lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        ),
        carga_mean=("tiempo_carga_s", "mean"),
        prep_mean=("tiempo_preparacion_s", "mean"),
        broadcast_mean=("tiempo_broadcast_s", "mean"),
        modelos_mean=("tiempo_modelos_s", "mean"),
        computo_max_mean=("tiempo_computo_max_s", "mean"),
        comunicacion_mean=("tiempo_comunicacion_s", "mean"),
        desbalance_mean=("desbalance_carga", "mean"),
        meta_mean=("tiempo_meta_s", "mean"),
        eval_mean=("tiempo_evaluacion_s", "mean"),
        auc_mean=("roc_auc", "mean"),
        exactitud_mean=("exactitud", "mean"),
        max_diff_prob=("max_diff_prob", "max"),
    )

    if metrica == "tiempo_total_s":
        agrupado["t_mean"] = agrupado["tt_mean"]
        agrupado["t_std"] = agrupado["tt_std"]
    else:
        agrupado["t_mean"] = agrupado["ts_mean"]
        agrupado["t_std"] = agrupado["ts_std"]

    return df, agrupado


def obtener_referencia_v1(agrupado: pd.DataFrame) -> pd.DataFrame:
    v1 = agrupado[agrupado["variante"] == "V1"].copy()
    if v1.empty:
        raise ValueError(
            "El archivo CSV no contiene filas de referencia con variante == 'V1'."
        )
    return v1.groupby("n_registros", as_index=False).agg(
        T_V1=("t_mean", "mean"),
        T_V1_std=("t_std", "mean"),
        T_modelos_V1=("modelos_mean", "mean"),
    )


def construir_resumen(
    agrupado: pd.DataFrame, v1_stats: pd.DataFrame
) -> pd.DataFrame:
    v3 = agrupado[agrupado["variante"] == "V3"].merge(
        v1_stats, on="n_registros", how="left"
    )
    if v3.empty:
        raise ValueError(
            "El archivo CSV no contiene mediciones con variante == 'V3'."
        )
    v3["T_V1_std"] = v3["T_V1_std"].fillna(0.0)

    # Speedup S_p = T_V1 / T_V3(p) y propagación de incertidumbre de primer orden.
    v3["speedup"] = v3["T_V1"] / v3["t_mean"]
    rel_v3 = np.where(v3["t_mean"] > 0, v3["t_std"] / v3["t_mean"], 0.0)
    rel_v1 = np.where(v3["T_V1"] > 0, v3["T_V1_std"] / v3["T_V1"], 0.0)
    v3["speedup_std"] = v3["speedup"] * np.sqrt(rel_v3**2 + rel_v1**2)

    # Eficiencia E_p = S_p / p.
    v3["eficiencia"] = v3["speedup"] / v3["workers"]

    # Fracción paralelizable empírica f_emp medida en V1.
    v3["f_paralela_emp"] = np.clip(v3["T_modelos_V1"] / v3["T_V1"], 0.0, 1.0)
    v3["s_serial_emp"] = 1.0 - v3["f_paralela_emp"]

    # Ajuste por mínimos cuadrados sin intercepto para Ley de Amdahl.
    v3["f_paralela_amdahl"] = np.nan
    for (_, _, _), indices in v3.groupby(
        ["modo", "agrupacion", "n_registros"]
    ).groups.items():
        sub = v3.loc[indices]
        mascara = (
            (sub["workers"] > 1)
            & np.isfinite(sub["speedup"])
            & (sub["speedup"] > 0)
        )
        if mascara.any():
            p = sub.loc[mascara, "workers"].to_numpy(dtype=float)
            x = 1.0 - 1.0 / p
            y = 1.0 - 1.0 / sub.loc[mascara, "speedup"].to_numpy(dtype=float)
            denom = float(np.sum(x * x))
            if denom > 0:
                f_par = float(np.clip(np.sum(x * y) / denom, 0.0, 1.0))
                v3.loc[indices, "f_paralela_amdahl"] = f_par

    v3["s_serial_amdahl"] = 1.0 - v3["f_paralela_amdahl"]
    v3["speedup_amdahl_emp"] = 1.0 / (
        (1.0 - v3["f_paralela_emp"]) + v3["f_paralela_emp"] / v3["workers"]
    )
    v3["speedup_amdahl_fit"] = 1.0 / (
        (1.0 - v3["f_paralela_amdahl"])
        + v3["f_paralela_amdahl"] / v3["workers"]
    )

    # Ley de Gustafson-Barsis (escalamiento débil): S_G(p) = p - s*(p - 1).
    v3["speedup_gustafson_emp"] = v3["workers"] - v3["s_serial_emp"] * (
        v3["workers"] - 1.0
    )

    # Métrica experimental de Karp-Flatt para p >= 2.
    p = v3["workers"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        karp_flatt = (1.0 / v3["speedup"].to_numpy(dtype=float) - 1.0 / p) / (
            1.0 - 1.0 / p
        )
    v3["karp_flatt"] = np.where(p > 1.0, karp_flatt, np.nan)

    # Fracción de comunicación respecto al tiempo total de la métrica evaluada.
    v3["fraccion_comunicacion"] = np.where(
        v3["t_mean"] > 0, v3["comunicacion_mean"] / v3["t_mean"], 0.0
    )

    columnas_orden = [
        "variante",
        "modo",
        "agrupacion",
        "n_registros",
        "workers",
        "reps",
        "t_mean",
        "t_std",
        "T_V1",
        "T_V1_std",
        "speedup",
        "speedup_std",
        "eficiencia",
        "f_paralela_emp",
        "s_serial_emp",
        "speedup_amdahl_emp",
        "f_paralela_amdahl",
        "s_serial_amdahl",
        "speedup_amdahl_fit",
        "speedup_gustafson_emp",
        "karp_flatt",
        "carga_mean",
        "prep_mean",
        "broadcast_mean",
        "computo_max_mean",
        "comunicacion_mean",
        "fraccion_comunicacion",
        "desbalance_mean",
        "meta_mean",
        "eval_mean",
        "auc_mean",
        "exactitud_mean",
        "max_diff_prob",
    ]
    return (
        v3[columnas_orden]
        .sort_values(["agrupacion", "n_registros", "modo", "workers"])
        .reset_index(drop=True)
    )


def _mapa_estilos(modos):
    paleta = {
        "mpi_estatica": ("#2ca02c", "o"),
        "mpi_dinamica": ("#9467bd", "D"),
        "processes": ("#1f77b4", "s"),
        "threads": ("#d62728", "^"),
    }
    respaldo = plt.get_cmap("tab10")
    estilos = {}
    for idx, m in enumerate(modos):
        estilos[m] = paleta.get(m, (respaldo(idx % 10), "v"))
    return estilos


def _etiqueta_modo(modo):
    etiquetas = {
        "mpi_estatica": "V3 MPI estática (zig-zag LPT)",
        "mpi_dinamica": "V3 MPI dinámica (Master-Worker)",
        "processes": "V2 procesos (SharedMemory)",
        "threads": "V2 hilos (ThreadPool)",
    }
    return etiquetas.get(modo, modo)


def graficar_tiempos(
    res: pd.DataFrame,
    v1_stats: pd.DataFrame,
    metrica: str,
    physical_cores: int,
    outdir: Path,
):
    tamanos = sorted(res["n_registros"].unique())
    modos = sorted(res["modo"].unique())
    estilos = _mapa_estilos(modos)

    fig, axes = plt.subplots(
        1,
        len(tamanos),
        figsize=(4.9 * len(tamanos), 4.5),
        squeeze=False,
    )
    axes = axes.ravel()

    etiqueta_y = (
        "Tiempo total de pared [s]"
        if metrica == "tiempo_total_s"
        else "Tiempo sin carga de CSV [s]"
    )

    for ax, nreg in zip(axes, tamanos):
        sub_n = res[res["n_registros"] == nreg]
        fila_v1 = v1_stats[v1_stats["n_registros"] == nreg]
        if not fila_v1.empty:
            t_v1 = float(fila_v1["T_V1"].iloc[0])
            s_v1 = float(fila_v1["T_V1_std"].iloc[0])
            ax.axhline(
                t_v1,
                color="#222222",
                linestyle="--",
                linewidth=1.4,
                label=f"V1 secuencial ({t_v1:.2f}±{s_v1:.2f}s)",
            )

        for modo in modos:
            sub = sub_n[sub_n["modo"] == modo].sort_values("workers")
            if sub.empty:
                continue
            color, marcador = estilos[modo]
            ax.errorbar(
                sub["workers"],
                sub["t_mean"],
                yerr=sub["t_std"],
                color=color,
                marker=marcador,
                capsize=4,
                linewidth=1.8,
                label=_etiqueta_modo(modo),
            )

        if physical_cores > 0:
            ax.axvline(
                physical_cores,
                color="#666666",
                linestyle=":",
                linewidth=1.1,
                label=f"{physical_cores} núcleos físicos",
            )
        ax.set_title(f"N = {nreg} registros")
        ax.set_xlabel("Procesos MPI (-np)")
        ax.set_xticks(sorted(res["workers"].unique()))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8)

    axes[0].set_ylabel(etiqueta_y)
    fig.suptitle(
        "Hito 3 (V3 MPI): Tiempo de ejecución (μ ± σ) vs. procesos MPI y tamaño de muestra",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "h3_tiempos.png", dpi=180)
    plt.close(fig)


def graficar_speedup_eficiencia(
    res: pd.DataFrame, physical_cores: int, outdir: Path
):
    tamanos = sorted(res["n_registros"].unique())
    modos = sorted(res["modo"].unique())
    workers_unicos = sorted(res["workers"].unique())
    p_max = max(workers_unicos)
    p_grid = np.linspace(1, p_max, 100)

    cmap = plt.get_cmap("tab10")
    fig, (ax_sp, ax_ef) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    ax_sp.plot(
        p_grid,
        p_grid,
        "k--",
        linewidth=1.2,
        alpha=0.7,
        label="Lineal ideal ($S_p = p$)",
    )

    idx_color = 0
    for nreg in tamanos:
        for modo in modos:
            sub = res[
                (res["n_registros"] == nreg) & (res["modo"] == modo)
            ].sort_values("workers")
            if sub.empty:
                continue
            color = cmap(idx_color % 10)
            idx_color += 1
            marcador = "o" if modo == "mpi_estatica" else "D"
            etiqueta = f"{modo} (N={nreg})"

            ax_sp.errorbar(
                sub["workers"],
                sub["speedup"],
                yerr=sub["speedup_std"],
                color=color,
                marker=marcador,
                capsize=3,
                linewidth=1.8,
                label=etiqueta,
            )
            ax_ef.plot(
                sub["workers"],
                sub["eficiencia"],
                color=color,
                marker=marcador,
                linewidth=1.8,
                label=etiqueta,
            )

    ax_ef.axhline(1.0, color="k", linestyle="--", linewidth=1.0, alpha=0.6)
    for ax in (ax_sp, ax_ef):
        if physical_cores > 0:
            ax.axvline(
                physical_cores,
                color="#444444",
                linestyle=":",
                linewidth=1.3,
                label=f"{physical_cores} núcleos físicos",
            )
        ax.set_xlabel("Procesos MPI ($p$)")
        ax.set_xticks(workers_unicos)
        ax.grid(True, alpha=0.3)

    ax_sp.set_ylim(0, max(float(res["speedup"].max()) * 1.25, 4.5))
    ax_sp.set_ylabel("Speedup ($S_p = T_{V1} / T_{V3}(p)$)")
    ax_sp.set_title("Speedup vs. Procesos MPI")
    ax_sp.legend(fontsize=8, ncol=2)

    ax_ef.set_ylim(0, max(1.15, float(res["eficiencia"].max()) * 1.1))
    ax_ef.set_ylabel("Eficiencia ($E_p = S_p / p$)")
    ax_ef.set_title("Eficiencia Paralela vs. Procesos MPI")
    ax_ef.legend(fontsize=8, ncol=2)

    fig.suptitle(
        "Hito 3 (V3 MPI): Escalabilidad fuerte y comparación por tamaño de problema",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "h3_speedup_eficiencia.png", dpi=180)
    plt.close(fig)


def graficar_amdahl_gustafson_karp_flatt(
    res: pd.DataFrame, physical_cores: int, outdir: Path
):
    tamanos = sorted(res["n_registros"].unique())
    modos = sorted(res["modo"].unique())
    workers_unicos = sorted(res["workers"].unique())
    p_max = max(workers_unicos)
    p_cont = np.linspace(1, p_max, 120)

    cmap = plt.get_cmap("tab10")
    fig, (ax_am, ax_kf) = plt.subplots(1, 2, figsize=(13.6, 5.3))

    n_mayor = max(tamanos)
    estilos = _mapa_estilos(modos)
    f_emp_ref = None

    for modo in modos:
        sub_m = res[
            (res["n_registros"] == n_mayor) & (res["modo"] == modo)
        ].sort_values("workers")
        if sub_m.empty:
            continue
        color, marcador = estilos[modo]
        f_emp = float(sub_m["f_paralela_emp"].iloc[0])
        if f_emp_ref is None:
            f_emp_ref = f_emp
        f_fit = (
            float(sub_m["f_paralela_amdahl"].dropna().iloc[0])
            if sub_m["f_paralela_amdahl"].notna().any()
            else np.nan
        )

        ax_am.errorbar(
            sub_m["workers"],
            sub_m["speedup"],
            yerr=sub_m["speedup_std"],
            color=color,
            marker=marcador,
            capsize=3,
            linewidth=2.0,
            label=f"Medido {modo} (N={n_mayor})",
        )
        if np.isfinite(f_fit):
            curva_fit = 1.0 / ((1.0 - f_fit) + f_fit / p_cont)
            ax_am.plot(
                p_cont,
                curva_fit,
                color=color,
                linestyle="--",
                linewidth=1.5,
                label=f"Amdahl ajustado {modo} ($\\hat{{f}}={f_fit:.3f}$)",
            )

    if f_emp_ref is not None:
        curva_emp = 1.0 / ((1.0 - f_emp_ref) + f_emp_ref / p_cont)
        curva_gus = p_cont - (1.0 - f_emp_ref) * (p_cont - 1.0)
        ax_am.plot(
            p_cont,
            curva_emp,
            color="#1f77b4",
            linestyle="-.",
            linewidth=1.4,
            alpha=0.85,
            label=f"Amdahl ideal V1 ($f_{{emp}}={f_emp_ref:.3f}$)",
        )
        ax_am.plot(
            p_cont,
            curva_gus,
            color="#ff7f0e",
            linestyle=":",
            linewidth=1.6,
            alpha=0.9,
            label=f"Gustafson-Barsis ($s={1.0 - f_emp_ref:.3f}$)",
        )

    idx_color = 0
    for nreg in tamanos:
        for modo in modos:
            sub_k = res[
                (res["n_registros"] == nreg)
                & (res["modo"] == modo)
                & (res["workers"] > 1)
            ].sort_values("workers")
            if sub_k.empty:
                continue
            color = cmap(idx_color % 10)
            idx_color += 1
            marcador = "o" if modo == "mpi_estatica" else "D"
            ax_kf.plot(
                sub_k["workers"],
                sub_k["karp_flatt"],
                color=color,
                marker=marcador,
                linewidth=1.8,
                label=f"{modo} (N={nreg})",
            )

    for ax in (ax_am, ax_kf):
        if physical_cores > 0:
            ax.axvline(
                physical_cores,
                color="#444444",
                linestyle=":",
                linewidth=1.2,
                label=f"{physical_cores} núcleos físicos",
            )
        ax.set_xlabel("Procesos MPI ($p$)")
        ax.grid(True, alpha=0.3)

    ax_am.set_xticks(workers_unicos)
    ax_am.set_ylim(0, max(float(res["speedup"].max()) * 1.4, 6.0))
    ax_am.set_ylabel("Speedup ($S_p$)")
    ax_am.set_title(f"Leyes de Amdahl y Gustafson-Barsis vs. Medido (N={n_mayor})")
    ax_am.legend(fontsize=7.8)

    workers_kf = [w for w in workers_unicos if w > 1]
    if workers_kf:
        ax_kf.set_xticks(workers_kf)
    ax_kf.set_ylabel("Fracción serial experimental $e_p$ (Karp-Flatt)")
    ax_kf.set_title("Métrica de Karp-Flatt ($p \\geq 2$): Comunicación y Desbalance")
    ax_kf.legend(fontsize=8, ncol=2)

    fig.suptitle(
        "Hito 3 (V3 MPI): Leyes de Rendimiento (Amdahl / Gustafson-Barsis) y Karp-Flatt",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "h3_amdahl_gustafson_karp_flatt.png", dpi=180)
    plt.close(fig)


def graficar_comunicacion_vs_computo(
    res: pd.DataFrame, metrica: str, outdir: Path
):
    """Desglose apilado de cómputo paralelo vs. comunicación MPI por tamaño N."""
    modos = sorted(res["modo"].unique())
    tamanos = sorted(res["n_registros"].unique())
    incluir_carga = metrica != "tiempo_sin_carga_s"

    fig, axes = plt.subplots(
        len(modos),
        len(tamanos),
        figsize=(4.9 * len(tamanos), 4.2 * len(modos)),
        squeeze=False,
    )

    handles, labels = [], []
    for fila, modo in enumerate(modos):
        sub_modo = res[res["modo"] == modo]
        for col, nreg in enumerate(tamanos):
            ax = axes[fila, col]
            sub = sub_modo[sub_modo["n_registros"] == nreg].sort_values("workers")
            if sub.empty:
                ax.set_visible(False)
                continue

            x = np.arange(len(sub))
            etiquetas = [str(int(w)) for w in sub["workers"]]

            if incluir_carga:
                serial_io = sub["carga_mean"].to_numpy() + sub["prep_mean"].to_numpy()
                etiqueta_serial = "Carga + Preparación"
            else:
                serial_io = sub["prep_mean"].to_numpy()
                etiqueta_serial = "Preparación"
            computo = sub["computo_max_mean"].to_numpy()
            comm = sub["comunicacion_mean"].to_numpy()
            meta_eval = sub["meta_mean"].to_numpy() + sub["eval_mean"].to_numpy()

            ax.bar(x, serial_io, label=etiqueta_serial, color="#7f7f7f")
            ax.bar(
                x,
                computo,
                bottom=serial_io,
                label="Cómputo paralelo (ruta crítica)",
                color="#2ca02c",
            )
            ax.bar(
                x,
                comm,
                bottom=serial_io + computo,
                label="Comunicación MPI (Bcast + rec.)",
                color="#ff7f0e",
            )
            ax.bar(
                x,
                meta_eval,
                bottom=serial_io + computo + comm,
                label="Meta-aprendiz + Evaluación",
                color="#1f77b4",
            )

            ax.set_xticks(x)
            ax.set_xticklabels(etiquetas)
            ax.set_xlabel("Procesos MPI (-np)")
            ax.set_title(f"{modo} — N = {nreg} registros")
            ax.grid(True, axis="y", alpha=0.3)
            if not handles:
                handles, labels = ax.get_legend_handles_labels()

        axes[fila, 0].set_ylabel("Tiempo promedio de pared [s]")

    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5)
    fig.suptitle(
        "Hito 3: Desglose de Cómputo Paralelo vs. Comunicación MPI",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(outdir / "h3_comunicacion_vs_computo.png", dpi=180)
    plt.close(fig)


def graficar_comparativa_v1_v2_v3(
    res_v3: pd.DataFrame,
    v1_stats: pd.DataFrame,
    ruta_h2: Path,
    metrica: str,
    physical_cores: int,
    outdir: Path,
):
    """Compara directamente V1 secuencial, V2 memoria compartida y V3 MPI."""
    if not ruta_h2 or not ruta_h2.is_file():
        return

    df_h2 = pd.read_csv(ruta_h2)
    if "variante" not in df_h2.columns or metrica not in df_h2.columns:
        return

    h2_v1 = (
        df_h2[df_h2["variante"] == "V1"]
        .groupby("n_registros", as_index=False)
        .agg(T_V1_h2=(metrica, "mean"))
    )
    h2_agg = (
        df_h2[df_h2["variante"] == "V2"]
        .groupby(["modo", "n_registros", "workers"], as_index=False)
        .agg(
            t_mean=(metrica, "mean"),
            t_std=(
                metrica,
                lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            ),
        )
        .merge(v1_stats[["n_registros", "T_V1"]], on="n_registros", how="inner")
    )
    if h2_agg.empty:
        return
    if not h2_v1.empty:
        h2_agg = h2_agg.merge(h2_v1, on="n_registros", how="left")
        t_v1_ref_h2 = h2_agg["T_V1_h2"].fillna(h2_agg["T_V1"])
    else:
        t_v1_ref_h2 = h2_agg["T_V1"]
    h2_agg["speedup"] = t_v1_ref_h2 / h2_agg["t_mean"]

    tamanos_comunes = sorted(
        set(h2_agg["n_registros"].unique())
        & set(res_v3["n_registros"].unique())
    )
    if not tamanos_comunes:
        return

    n_obj = max(tamanos_comunes)
    t_v1 = float(v1_stats[v1_stats["n_registros"] == n_obj]["T_V1"].iloc[0])

    modos_todos = sorted(h2_agg["modo"].unique()) + sorted(
        res_v3["modo"].unique()
    )
    estilos = _mapa_estilos(modos_todos)
    workers_unicos = sorted(
        set(h2_agg["workers"].unique()) | set(res_v3["workers"].unique())
    )

    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    ax_t.axhline(
        t_v1,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label=f"V1 secuencial ({t_v1:.2f} s)",
    )
    p_grid = np.linspace(1, max(workers_unicos), 100)
    ax_s.plot(
        p_grid,
        p_grid,
        "k--",
        linewidth=1.2,
        alpha=0.65,
        label="Lineal ideal ($S_p = p$)",
    )

    for modo in sorted(h2_agg["modo"].unique()):
        sub = h2_agg[
            (h2_agg["n_registros"] == n_obj) & (h2_agg["modo"] == modo)
        ].sort_values("workers")
        color, marcador = estilos[modo]
        ax_t.errorbar(
            sub["workers"],
            sub["t_mean"],
            yerr=sub["t_std"],
            color=color,
            marker=marcador,
            linestyle="--",
            capsize=3,
            linewidth=1.7,
            label=_etiqueta_modo(modo),
        )
        ax_s.plot(
            sub["workers"],
            sub["speedup"],
            color=color,
            marker=marcador,
            linestyle="--",
            linewidth=1.7,
            label=_etiqueta_modo(modo),
        )

    for modo in sorted(res_v3["modo"].unique()):
        sub = res_v3[
            (res_v3["n_registros"] == n_obj) & (res_v3["modo"] == modo)
        ].sort_values("workers")
        color, marcador = estilos[modo]
        ax_t.errorbar(
            sub["workers"],
            sub["t_mean"],
            yerr=sub["t_std"],
            color=color,
            marker=marcador,
            capsize=3,
            linewidth=2.0,
            label=_etiqueta_modo(modo),
        )
        ax_s.plot(
            sub["workers"],
            sub["speedup"],
            color=color,
            marker=marcador,
            linewidth=2.0,
            label=_etiqueta_modo(modo),
        )

    for ax in (ax_t, ax_s):
        if physical_cores > 0:
            ax.axvline(
                physical_cores,
                color="#444444",
                linestyle=":",
                linewidth=1.2,
                label=f"{physical_cores} núcleos físicos",
            )
        ax.set_xlabel("Workers / Procesos MPI ($p$)")
        ax.set_xticks(workers_unicos)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    etiqueta_y = (
        "Tiempo total de pared [s]"
        if metrica == "tiempo_total_s"
        else "Tiempo sin carga de CSV [s]"
    )
    ax_t.set_ylabel(etiqueta_y)
    ax_t.set_title(f"Tiempo de ejecución (N={n_obj})")

    max_sp = max(
        float(h2_agg[h2_agg["n_registros"] == n_obj]["speedup"].max()),
        float(res_v3[res_v3["n_registros"] == n_obj]["speedup"].max()),
    )
    ax_s.set_ylim(0, max(max_sp * 1.25, 4.5))
    ax_s.set_ylabel("Speedup respecto a V1 ($S_p$)")
    ax_s.set_title(f"Speedup Comparativo (N={n_obj})")

    fig.suptitle(
        "Comparativa Global: V1 (Secuencial) vs. V2 (Memoria Compartida) vs. V3 (Distribuida MPI)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "comparativa_v1_v2_v3.png", dpi=180)
    plt.close(fig)


def construir_parser():
    dir_proyecto = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Cálculo de métricas paralelas y generación de gráficas del Hito 3 (V3 MPI)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=dir_proyecto / "results" / "h3" / "h3_mediciones.csv",
        help="CSV de mediciones generado por bench_h3.py.",
    )
    parser.add_argument(
        "--h2-input",
        type=Path,
        default=dir_proyecto / "results" / "h2" / "h2_mediciones.csv",
        help="CSV de mediciones de Hito 2 para generar la comparativa V1 vs V2 vs V3.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=dir_proyecto / "results" / "h3",
        help="Directorio donde se guardan el resumen CSV y las gráficas PNG.",
    )
    parser.add_argument(
        "--metrica-tiempo",
        choices=METRICAS_TIEMPO,
        default="tiempo_total_s",
        help="Columna de tiempo usada para Speedup/Eficiencia/Amdahl (default: tiempo_total_s).",
    )
    parser.add_argument(
        "--physical-cores",
        type=int,
        default=6,
        help="Número de núcleos físicos para la línea vertical de referencia (0 desactiva).",
    )
    return parser


def main():
    args = construir_parser().parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    _, agrupado = cargar_y_agregar(args.input, args.metrica_tiempo)
    v1_stats = obtener_referencia_v1(agrupado)
    resumen = construir_resumen(agrupado, v1_stats)
    resumen.insert(0, "metrica_tiempo", args.metrica_tiempo)

    ruta_resumen = args.outdir / "h3_resumen.csv"
    resumen.to_csv(ruta_resumen, index=False)

    columnas_consola = [
        "modo",
        "n_registros",
        "workers",
        "t_mean",
        "t_std",
        "T_V1",
        "speedup",
        "eficiencia",
        "f_paralela_amdahl",
        "karp_flatt",
        "comunicacion_mean",
    ]
    print("\nResumen Hito 3 (" + args.metrica_tiempo + "):")
    print(
        resumen[columnas_consola].to_string(
            index=False,
            float_format=lambda x: f"{x:8.4f}",
        )
    )

    graficar_tiempos(
        resumen, v1_stats, args.metrica_tiempo, args.physical_cores, args.outdir
    )
    graficar_speedup_eficiencia(resumen, args.physical_cores, args.outdir)
    graficar_amdahl_gustafson_karp_flatt(
        resumen, args.physical_cores, args.outdir
    )
    graficar_comunicacion_vs_computo(resumen, args.metrica_tiempo, args.outdir)
    graficar_comparativa_v1_v2_v3(
        resumen,
        v1_stats,
        args.h2_input,
        args.metrica_tiempo,
        args.physical_cores,
        args.outdir,
    )


if __name__ == "__main__":
    main()
