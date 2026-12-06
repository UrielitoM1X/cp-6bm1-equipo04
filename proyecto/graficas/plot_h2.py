# y generación de gráficas para la version 2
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
        "tiempo_modelos_s",
    }
    faltantes = requeridas - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas en {ruta_csv}: {sorted(faltantes)}")

    agrupado = df.groupby(COLUMNAS_GRUPO, as_index=False).agg(
        reps=("tiempo_total_s", "count"),
        tt_mean=("tiempo_total_s", "mean"),
        tt_std=("tiempo_total_s", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        ts_mean=("tiempo_sin_carga_s", "mean"),
        ts_std=("tiempo_sin_carga_s", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        modelos_mean=("tiempo_modelos_s", "mean"),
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


def construir_resumen(agrupado: pd.DataFrame, v1_stats: pd.DataFrame) -> pd.DataFrame:
    v2 = agrupado[agrupado["variante"] == "V2"].merge(
        v1_stats, on="n_registros", how="left"
    )
    v2["T_V1_std"] = v2["T_V1_std"].fillna(0.0)

    # Speedup S_p = T_V1 / T_V2(p) y propagación de incertidumbre de primer orden.
    v2["speedup"] = v2["T_V1"] / v2["t_mean"]
    rel_v2 = np.where(v2["t_mean"] > 0, v2["t_std"] / v2["t_mean"], 0.0)
    rel_v1 = np.where(v2["T_V1"] > 0, v2["T_V1_std"] / v2["T_V1"], 0.0)
    v2["speedup_std"] = v2["speedup"] * np.sqrt(rel_v2**2 + rel_v1**2)

    # Eficiencia E_p = S_p / p.
    v2["eficiencia"] = v2["speedup"] / v2["workers"]

    # Fracción paralelizable empírica f_emp de V1
    v2["f_paralela_emp"] = np.clip(
        v2["T_modelos_V1"] / v2["T_V1"], 0.0, 1.0
    )
    v2["s_serial_emp"] = 1.0 - v2["f_paralela_emp"]

    # Ajuste por mínimos cuadrados sin intercepto para Ley de Amdahl  
    for (_, _), indices in v2.groupby(["modo", "n_registros"]).groups.items():
        sub = v2.loc[indices]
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
                v2.loc[indices, "f_paralela_amdahl"] = f_par

    v2["s_serial_amdahl"] = 1.0 - v2["f_paralela_amdahl"]

    v2["speedup_amdahl_emp"] = 1.0 / (
        (1.0 - v2["f_paralela_emp"]) + v2["f_paralela_emp"] / v2["workers"]
    )
    v2["speedup_amdahl_fit"] = 1.0 / (
        (1.0 - v2["f_paralela_amdahl"])
        + v2["f_paralela_amdahl"] / v2["workers"]
    )

    # Métrica experimental de Karp-Flatt para p >= 2:
    p = v2["workers"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        karp_flatt = (1.0 / v2["speedup"].to_numpy(dtype=float) - 1.0 / p) / (
            1.0 - 1.0 / p
        )
    v2["karp_flatt"] = np.where(p > 1.0, karp_flatt, np.nan)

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
        "karp_flatt",
        "auc_mean",
        "exactitud_mean",
        "max_diff_prob",
    ]
    return (
        v2[columnas_orden]
        .sort_values(["n_registros", "modo", "workers"])
        .reset_index(drop=True)
    )


def _mapa_estilos(modos):
    paleta = {
        "processes": ("#1f77b4", "o"),
        "threads": ("#d62728", "s"),
    }
    respaldo = plt.get_cmap("tab10")
    estilos = {}
    for idx, m in enumerate(modos):
        estilos[m] = paleta.get(m, (respaldo(idx % 10), "^"))
    return estilos


def graficar_tiempos(
    res: pd.DataFrame, v1_stats: pd.DataFrame, metrica: str, outdir: Path
):
    tamanos = sorted(res["n_registros"].unique())
    modos = sorted(res["modo"].unique())
    estilos = _mapa_estilos(modos)

    fig, axes = plt.subplots(
        1,
        len(tamanos),
        figsize=(4.8 * len(tamanos), 4.4),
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
                label=f"V2 ({modo})",
            )

        ax.axvline(6, color="#666666", linestyle=":", linewidth=1.1, label="6 núcleos físicos")
        ax.set_title(f"N = {nreg} registros")
        ax.set_xlabel("Workers (procesos / hilos)")
        ax.set_xticks(sorted(res["workers"].unique()))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel(etiqueta_y)
    fig.suptitle(
        "Hito 2: Tiempo de ejecución (μ ± σ) vs. número de workers y tamaño de muestra",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "h2_tiempos.png", dpi=180)
    plt.close(fig)


def graficar_speedup_eficiencia(res: pd.DataFrame, outdir: Path):
    tamanos = sorted(res["n_registros"].unique())
    modos = sorted(res["modo"].unique())
    workers_unicos = sorted(res["workers"].unique())
    p_max = max(workers_unicos)
    p_grid = np.linspace(1, p_max, 100)

    cmap = plt.get_cmap("tab10")
    fig, (ax_sp, ax_ef) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    ax_sp.plot(p_grid, p_grid, "k--", linewidth=1.2, alpha=0.7, label="Lineal ideal ($S_p = p$)")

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
            marcador = "o" if modo == "processes" else "s"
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
        ax.axvline(
            6,
            color="#444444",
            linestyle=":",
            linewidth=1.3,
            label="Límite 6 núcleos físicos (Ryzen 5 3600)",
        )
        ax.set_xlabel("Workers ($p$)")
        ax.set_xticks(workers_unicos)
        ax.grid(True, alpha=0.3)

    ax_sp.set_ylim(0, max(float(res["speedup"].max()) * 1.25, 4.5))
    ax_sp.set_ylabel("Speedup ($S_p = T_{V1} / T_{V2}(p)$)")
    ax_sp.set_title("Speedup vs. Workers")
    ax_sp.legend(fontsize=8, ncol=2)

    ax_ef.set_ylim(0, max(1.15, float(res["eficiencia"].max()) * 1.1))
    ax_ef.set_ylabel("Eficiencia ($E_p = S_p / p$)")
    ax_ef.set_title("Eficiencia Paralela vs. Workers")
    ax_ef.legend(fontsize=8, ncol=2)

    fig.suptitle(
        "Hito 2: Escalabilidad fuerte y comparación por tamaño de problema (AMD Ryzen 5 3600)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "h2_speedup_eficiencia.png", dpi=180)
    plt.close(fig)


def graficar_amdahl_karp_flatt(res: pd.DataFrame, outdir: Path):
    tamanos = sorted(res["n_registros"].unique())
    modos = sorted(res["modo"].unique())
    workers_unicos = sorted(res["workers"].unique())
    p_max = max(workers_unicos)
    p_cont = np.linspace(1, p_max, 120)

    cmap = plt.get_cmap("tab10")
    fig, (ax_am, ax_kf) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Seleccionar el mayor tamaño medido para mostrar curvas limpias de Amdahl vs medido, y mostrar Karp-Flatt para todas las series.
    n_mayor = max(tamanos)
    estilos = _mapa_estilos(modos)
    for modo in modos:
        sub_m = res[
            (res["n_registros"] == n_mayor) & (res["modo"] == modo)
        ].sort_values("workers")
        if sub_m.empty:
            continue
        color, marcador = estilos[modo]
        f_emp = float(sub_m["f_paralela_emp"].iloc[0])
        f_fit = float(sub_m["f_paralela_amdahl"].dropna().iloc[0]) if sub_m["f_paralela_amdahl"].notna().any() else np.nan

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
        curva_emp = 1.0 / ((1.0 - f_emp) + f_emp / p_cont)
        ax_am.plot(
            p_cont,
            curva_emp,
            color="#2ca02c",
            linestyle="-.",
            linewidth=1.3,
            alpha=0.75,
            label=f"Amdahl ideal V1 ($f_{{emp}}={f_emp:.3f}$)" if modo == modos[0] else None,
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
            marcador = "o" if modo == "processes" else "s"
            ax_kf.plot(
                sub_k["workers"],
                sub_k["karp_flatt"],
                color=color,
                marker=marcador,
                linewidth=1.8,
                label=f"{modo} (N={nreg})",
            )

    for ax in (ax_am, ax_kf):
        ax.axvline(6, color="#444444", linestyle=":", linewidth=1.2, label="6 núcleos físicos")
        ax.set_xlabel("Workers ($p$)")
        ax.grid(True, alpha=0.3)

    ax_am.set_xticks(workers_unicos)
    ax_am.set_ylabel("Speedup ($S_p$)")
    ax_am.set_title(f"Ley de Amdahl vs. Speedup Medido (N={n_mayor})")
    ax_am.legend(fontsize=8)

    workers_kf = [w for w in workers_unicos if w > 1]
    ax_kf.set_xticks(workers_kf)
    ax_kf.set_ylabel("Fracción serial experimental $e_p$ (Karp-Flatt)")
    ax_kf.set_title("Métrica de Karp-Flatt ($p \\geq 2$): Overhead y Desbalance")
    ax_kf.legend(fontsize=8, ncol=2)

    fig.suptitle(
        "Hito 2: Modelado con Ley de Amdahl y Diagnostico de Karp-Flatt",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(outdir / "h2_amdahl_karp_flatt.png", dpi=180)
    plt.close(fig)


def construir_parser():
    dir_proyecto = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Cálculo de métricas paralelas y generación de gráficas del Hito 2."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=dir_proyecto / "results" / "h2" / "h2_mediciones.csv",
        help="CSV de mediciones generado por bench_h2.py.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=dir_proyecto / "results" / "h2",
        help="Directorio donde se guardan el resumen CSV y las gráficas PNG.",
    )
    parser.add_argument(
        "--metrica-tiempo",
        choices=METRICAS_TIEMPO,
        default="tiempo_total_s",
        help="Columna de tiempo usada para Speedup/Eficiencia/Amdahl (default: tiempo_total_s).",
    )
    return parser


def main():
    args = construir_parser().parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    _, agrupado = cargar_y_agregar(args.input, args.metrica_tiempo)
    v1_stats = obtener_referencia_v1(agrupado)
    resumen = construir_resumen(agrupado, v1_stats)
    resumen.insert(0, "metrica_tiempo", args.metrica_tiempo)

    ruta_resumen = args.outdir / "h2_resumen.csv"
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
    ]
    print("\nResumen Hito 2 (" + args.metrica_tiempo + "):")
    print(
        resumen[columnas_consola].to_string(
            index=False,
            float_format=lambda x: f"{x:8.4f}",
        )
    )

    graficar_tiempos(resumen, v1_stats, args.metrica_tiempo, args.outdir)
    graficar_speedup_eficiencia(resumen, args.outdir)
    graficar_amdahl_karp_flatt(resumen, args.outdir)


if __name__ == "__main__":
    main()
