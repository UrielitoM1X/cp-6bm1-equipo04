# Generación de la gráfica del Modelo Roofline para AMD Ryzen 5 3600 (Zen 2)
# vinculando el techo empírico FP64 medido en Práctica 1 (OpenBLAS DGEMM)
# con la caracterización analítica de los núcleos del Stacking Ensemble (V1-V3).
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def construir_grafica_roofline(
    outdir: Path,
    pico_teorico_gflops: float = 384.0,
    pico_emp_allcore_gflops: float = 247.17,
    pico_emp_1hilo_gflops: float = 53.43,
    bw_dram_gbs: float = 40.0,
    bw_l3_gbs: float = 180.0,
):
    """Genera el diagrama Roofline log-log para el servidor AMD Ryzen 5 3600."""
    intensidad = np.logspace(-2, 2.5, 400)

    techo_teo_dram = np.minimum(pico_teorico_gflops, bw_dram_gbs * intensidad)
    techo_emp_dram = np.minimum(pico_emp_allcore_gflops, bw_dram_gbs * intensidad)
    techo_1hilo = np.minimum(pico_emp_1hilo_gflops, bw_dram_gbs * intensidad)
    techo_teo_l3 = np.minimum(pico_teorico_gflops, bw_l3_gbs * intensidad)

    ridge_teo = pico_teorico_gflops / bw_dram_gbs
    ridge_emp = pico_emp_allcore_gflops / bw_dram_gbs

    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    # Techos Roofline (L3, teórico DRAM, empírico 6C DRAM y empírico 1C)
    ax.loglog(
        intensidad,
        techo_teo_l3,
        color="#9467bd",
        linestyle=":",
        linewidth=1.5,
        label=f"Techo L3 estimado ({bw_l3_gbs:.0f} GB/s)",
    )
    ax.loglog(
        intensidad,
        techo_teo_dram,
        color="#1f77b4",
        linestyle="--",
        linewidth=2.0,
        label=(
            f"Techo teórico FP64 AVX2+FMA "
            f"({pico_teorico_gflops:.0f} GFLOP/s @ 4.0 GHz, {bw_dram_gbs:.0f} GB/s DRAM)"
        ),
    )
    ax.loglog(
        intensidad,
        techo_emp_dram,
        color="#2ca02c",
        linewidth=2.3,
        label=(
            f"Techo empírico 6C OpenBLAS P1 "
            f"({pico_emp_allcore_gflops:.1f} GFLOP/s)"
        ),
    )
    ax.loglog(
        intensidad,
        techo_1hilo,
        color="#7f7f7f",
        linestyle="-.",
        linewidth=1.5,
        label=f"Techo empírico 1 hilo OpenBLAS P1 ({pico_emp_1hilo_gflops:.1f} GFLOP/s)",
    )

    # Líneas verticales de puntos de quiebre (ridge points)
    ax.axvline(ridge_emp, color="#2ca02c", linestyle=":", alpha=0.65, linewidth=1.2)
    ax.axvline(ridge_teo, color="#1f77b4", linestyle=":", alpha=0.55, linewidth=1.2)
    ax.text(
        ridge_emp * 0.92,
        0.55,
        f"$I^*_{{emp}} = {ridge_emp:.2f}$",
        rotation=90,
        va="bottom",
        ha="right",
        fontsize=8.5,
        color="#2ca02c",
    )
    ax.text(
        ridge_teo * 1.08,
        0.55,
        f"$I^*_{{teo}} = {ridge_teo:.1f}$",
        rotation=90,
        va="bottom",
        ha="left",
        fontsize=8.5,
        color="#1f77b4",
    )

    # Puntos de referencia: medido en Práctica 1 + zonas analíticas de los núcleos del Stacking
    puntos = [
        ("Carga CSV (I/O + parseo)", 0.04, 0.8, "#555555", "v", (8, 8)),
        ("Random Forest (Cython, ramas)", 0.22, 2.4, "#d62728", "o", (8, -14)),
        ("XGBoost hist (histogramas)", 0.80, 9.5, "#ff7f0e", "s", (8, -12)),
        ("SVM RBF (libsvm SMO)", 3.20, 26.0, "#8c564b", "D", (8, -14)),
        (
            "DGEMM OpenBLAS 1 hilo (P1, n=2048)",
            170.7,
            pico_emp_1hilo_gflops,
            "#7f7f7f",
            "^",
            (-165, -16),
        ),
        (
            "DGEMM OpenBLAS 6C (P1, n=2048)",
            170.7,
            pico_emp_allcore_gflops,
            "#1b7837",
            "*",
            (-175, -18),
        ),
    ]

    for nombre, oi, perf, color, marcador, offset in puntos:
        tam = 130 if marcador == "*" else 65
        ax.scatter([oi], [perf], color=color, marker=marcador, s=tam, zorder=5)
        ax.annotate(
            nombre,
            xy=(oi, perf),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            color=color,
            fontweight="bold" if "DGEMM" in nombre else "normal",
            arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.6, "lw": 0.8},
        )

    ax.axvspan(0.01, ridge_emp, color="#fee8c8", alpha=0.18)
    ax.axvspan(ridge_emp, 320, color="#e5f5e0", alpha=0.18)
    ax.text(0.015, 360, "Región Memory / Latency-Bound", fontsize=9, color="#b35806", fontweight="bold")
    ax.text(14.0, 420, "Región Compute-Bound", fontsize=9, color="#1b7837", fontweight="bold")

    ax.set_xlim(0.01, 320)
    ax.set_ylim(0.4, 650)
    ax.set_xlabel("Intensidad aritmética $I$ [FLOP / Byte]")
    ax.set_ylabel("Rendimiento alcanzado $P$ [GFLOP/s FP64]")
    ax.set_title(
        "Modelo Roofline — AMD Ryzen 5 3600 (6C/12T, Zen 2 AVX2+FMA, L3 32 MiB)\n"
        "Referencia empírica DGEMM (Práctica 1) vs. núcleos del Stacking Ensemble (V1–V3)",
        fontsize=10.5,
    )
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    ruta = outdir / "roofline_ryzen5_3600.png"
    fig.savefig(ruta, dpi=180)
    plt.close(fig)
    return ruta


def main():
    dir_proyecto = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Genera la gráfica del Modelo Roofline para AMD Ryzen 5 3600."
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=dir_proyecto / "results" / "h3",
        help="Directorio de salida para roofline_ryzen5_3600.png.",
    )
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    ruta = construir_grafica_roofline(args.outdir)
    print(f"Gráfica Roofline generada en: {ruta}")


if __name__ == "__main__":
    main()
