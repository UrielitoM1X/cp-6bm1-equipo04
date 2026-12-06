#!/usr/bin/env python3
import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ARCHIVO_DATOS = "train.csv"
SEMILLA = 42
NUM_PLIEGUES = 3
LIMITE_VRAM_MIB = 8 * 1024


def resolver_ruta_datos(ruta):
    """Resuelve la ubicación del archivo CSV siguiendo la convención de V2/V3."""
    candidatos = []
    if ruta:
        candidatos.append(ruta)
    dir_proyecto = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raiz_repo = os.path.dirname(dir_proyecto)
    nombre_base = os.path.basename(ruta) if ruta else ARCHIVO_DATOS

    candidatos.extend(
        [
            os.path.join(".", nombre_base),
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


def sincronizar_y_tiempo(device):
    """Sincroniza explícitamente los kernels CUDA pendientes antes de leer el reloj."""
    torch.cuda.synchronize(device)
    return time.perf_counter()


def _mib(num_bytes):
    return num_bytes / (1024.0 * 1024.0)


def _vram_driver_usada_mib(device):
    """Consulta cuMemGetInfo para capturar memoria usada por PyTorch + XGBoost + contexto CUDA."""
    libre_b, total_b = torch.cuda.mem_get_info(device)
    return _mib(total_b - libre_b)


def _formatear_matriz(matriz):
    lineas = []
    for fila in matriz:
        lineas.append("  " + "  ".join(f"{int(valor):>8,d}" for valor in fila))
    return "\n".join(lineas)


class MLPTabular(nn.Module):
    """Perceptrón multicapa regularizado para datos tabulares continuos."""

    def __init__(self, n_features):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.red(x).squeeze(-1)


class FeatureResNet(nn.Module):
    """Red residual con submódulos independientes por variable (groups=n_features)."""

    def __init__(self, n_features):
        super().__init__()
        self.bloque_por_variable = nn.Sequential(
            nn.Conv1d(n_features, n_features * 8, kernel_size=1, groups=n_features),
            nn.SiLU(),
            nn.Conv1d(n_features * 8, n_features, kernel_size=1, groups=n_features),
        )
        self.norm = nn.BatchNorm1d(n_features)
        self.drop = nn.Dropout(0.20)
        self.cabeza = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        residual = self.bloque_por_variable(x.unsqueeze(-1)).squeeze(-1)
        h = self.drop(self.norm(x + residual))
        return self.cabeza(h).squeeze(-1)


class MetaLogisticoGPU(nn.Module):
    """Combinador lineal logístico entrenado en GPU sobre logits fuera de muestra."""

    def __init__(self, n_modelos):
        super().__init__()
        self.lineal = nn.Linear(n_modelos, 1)

    def forward(self, x):
        return self.lineal(x).squeeze(-1)


def _estandarizar_en_gpu(X_base, X_objetivo):
    """Calcula media y desviación estándar únicamente sobre X_base (sin fuga de datos)."""
    media = X_base.mean(dim=0, keepdim=True)
    desv = X_base.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (X_base - media) / desv, (X_objetivo - media) / desv


def _entrenar_red_gpu(
    modelo,
    X_tr,
    y_tr,
    device,
    epochs,
    batch_size,
    lr,
    weight_decay,
    generador,
):
    modelo.train()
    optimizador = torch.optim.AdamW(
        modelo.parameters(), lr=lr, weight_decay=weight_decay
    )
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizador, T_max=max(1, epochs)
    )
    criterio = nn.BCEWithLogitsLoss()
    n_muestras = X_tr.shape[0]

    for _ in range(epochs):
        perm = torch.randperm(n_muestras, generator=generador, device=device)
        for inicio in range(0, n_muestras, batch_size):
            idx = perm[inicio : inicio + batch_size]
            if idx.numel() < 2:
                continue
            optimizador.zero_grad(set_to_none=True)
            logits = modelo(X_tr[idx])
            perdida = criterio(logits, y_tr[idx])
            perdida.backward()
            optimizador.step()
        planificador.step()

    modelo.eval()
    return modelo


@torch.no_grad()
def _predecir_red_gpu(modelo, X_eval, device, batch_size):
    modelo.eval()
    n_muestras = X_eval.shape[0]
    salida = torch.empty(n_muestras, dtype=torch.float32, device=device)
    for inicio in range(0, n_muestras, batch_size):
        fin = min(inicio + batch_size, n_muestras)
        salida[inicio:fin] = torch.sigmoid(modelo(X_eval[inicio:fin]))
    return salida


def _generar_grafica_defensa(
    ruta_salida,
    y_test,
    meta_test_np,
    nombres_base,
    aucs_base,
    prob_ensamble,
    auc_ensamble,
    exactitud,
    matriz,
    nombre_gpu,
    n_total,
    tiempo_entrenamiento_gpu,
    pico_vram_mib,
):
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    colores_base = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    fig, (ax_roc, ax_cm) = plt.subplots(1, 2, figsize=(13.8, 5.8))

    # Panel 1: Curvas ROC comparando modelos base vs. ensamble OOF
    for idx, nombre in enumerate(nombres_base):
        fpr, tpr, _ = roc_curve(y_test, meta_test_np[:, idx])
        ax_roc.plot(
            fpr,
            tpr,
            color=colores_base[idx % len(colores_base)],
            linewidth=1.7,
            alpha=0.9,
            label=f"{nombre} (AUC = {aucs_base[nombre]:.4f})",
        )

    fpr_ens, tpr_ens, _ = roc_curve(y_test, prob_ensamble)
    ax_roc.plot(
        fpr_ens,
        tpr_ens,
        color="#d62728",
        linewidth=2.5,
        label=f"Ensamble Stacking GPU (AUC = {auc_ensamble:.4f})",
    )
    ax_roc.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#444444",
        linewidth=1.1,
        label="Clasificador aleatorio (AUC = 0.5000)",
    )

    ax_roc.set_xlim(-0.01, 1.01)
    ax_roc.set_ylim(-0.01, 1.02)
    ax_roc.set_xlabel("Tasa de falsos positivos (FPR)", fontsize=10)
    ax_roc.set_ylabel("Tasa de verdaderos positivos (TPR)", fontsize=10)
    ax_roc.set_title(
        f"Curvas ROC en prueba (N_test = {len(y_test):,})", fontsize=11
    )
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    resumen_hw = (
        f"Dispositivo: {nombre_gpu}\n"
        f"Registros procesados: {n_total:,}\n"
        f"Entrenamiento GPU (sync): {tiempo_entrenamiento_gpu:.2f} s\n"
        f"VRAM pico utilizada: {pico_vram_mib:.0f} / {LIMITE_VRAM_MIB} MiB"
    )
    ax_roc.text(
        0.97,
        0.27,
        resumen_hw,
        transform=ax_roc.transAxes,
        fontsize=8.3,
        va="bottom",
        ha="right",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="white",
            alpha=0.92,
            edgecolor="#888888",
        ),
    )

    # Panel 2: Matriz de confusión sobre los registros de prueba
    im = ax_cm.imshow(matriz, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5)

    total_prueba = int(matriz.sum())
    umbral_color = matriz.max() / 2.0
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            conteo = int(matriz[i, j])
            porcentaje = 100.0 * conteo / max(1, total_prueba)
            color_txt = "white" if conteo > umbral_color else "#111111"
            ax_cm.text(
                j,
                i,
                f"{conteo:,}\n({porcentaje:.2f}%)",
                ha="center",
                va="center",
                color=color_txt,
                fontsize=10,
                fontweight="bold",
            )

    etiquetas = ["0: Sin transacción", "1: Transacción"]
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(etiquetas, fontsize=9.5)
    ax_cm.set_yticklabels(etiquetas, fontsize=9.5)
    ax_cm.set_xlabel("Clase predicha por el ensamble", fontsize=10)
    ax_cm.set_ylabel("Clase real (target)", fontsize=10)
    ax_cm.set_title(
        f"Matriz de confusión (Exactitud = {exactitud:.4f} | AUC = {auc_ensamble:.4f})",
        fontsize=11,
    )

    fig.suptitle(
        "Proyecto Integrador Cómputo Paralelo — Stacking OOF en GPU (Santander 200,000 registros)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    fig.savefig(ruta_salida, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return Path(os.path.abspath(str(ruta_salida)))


def parsear_argumentos():
    dir_proyecto = Path(os.path.dirname(os.path.abspath(__file__))).parent
    ruta_plot_defecto = dir_proyecto / "results" / "demo" / "demo.png"

    parser = argparse.ArgumentParser(
        description="Demostración de entrenamiento GPU"
    )
    parser.add_argument(
        "--data",
        default=ARCHIVO_DATOS,
        help="Ruta al archivo train.csv (por defecto busca en dataset/train.csv).",
    )
    parser.add_argument(
        "--n-registros",
        type=int,
        default=200000,
        help="Cantidad de registros a procesar (0 o >=200000 usa el dataset completo).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Tamaño de lote en GPU para los modelos PyTorch.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=14,
        help="Épocas de entrenamiento para cada modelo neuronal en GPU.",
    )
    parser.add_argument(
        "--xgb-estimators",
        type=int,
        default=300,
        help="Número de árboles para XGBoost en GPU (tree_method='hist').",
    )
    parser.add_argument(
        "--out-plot",
        default=str(ruta_plot_defecto),
        help="Ruta de salida para la figura PNG de resultados.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEMILLA,
        help="Semilla global de reproducibilidad.",
    )
    return parser.parse_args()


def main():
    args = parsear_argumentos()
    if args.batch_size < 2:
        raise ValueError("--batch-size debe ser al menos 2 para BatchNorm1d.")
    if args.epochs < 1 or args.xgb_estimators < 1:
        raise ValueError("--epochs y --xgb-estimators deben ser enteros positivos.")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detectó soporte CUDA activo. Ejecute dentro de .cp-env sobre un nodo con GPU NVIDIA."
        )

    inicio_extremo = time.perf_counter()
    device = torch.device("cuda:0")
    propiedades = torch.cuda.get_device_properties(device)
    nombre_gpu = propiedades.name
    vram_total_mib = _mib(propiedades.total_memory)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Inicialización del contexto CUDA antes de medir transferencias y kernels
    _ = torch.ones((512, 512), device=device) @ torch.ones((512, 512), device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    pico_driver_mib = _vram_driver_usada_mib(device)

    # 1. Carga de datos en CPU
    ruta_datos = resolver_ruta_datos(args.data)
    t0 = time.perf_counter()
    datos = pd.read_csv(ruta_datos)
    tiempo_carga_csv = time.perf_counter() - t0

    if "target" not in datos.columns or "ID_code" not in datos.columns:
        raise ValueError("El dataset debe incluir las columnas 'ID_code' y 'target'.")

    registros_archivo = len(datos)

    # 2. Preparación y partición estratificada 80/20 (semilla fija = 42)
    t0 = time.perf_counter()
    if 0 < args.n_registros < registros_archivo:
        datos, _ = train_test_split(
            datos,
            train_size=args.n_registros,
            stratify=datos["target"],
            random_state=args.seed,
        )

    registros_usados = len(datos)
    X_np = np.ascontiguousarray(
        datos.drop(columns=["target", "ID_code"]).to_numpy(dtype=np.float32)
    )
    y_np = np.ascontiguousarray(datos["target"].to_numpy(dtype=np.int64))
    del datos
    gc.collect()

    X_train, X_test, y_train, y_test = train_test_split(
        X_np,
        y_np,
        test_size=0.20,
        stratify=y_np,
        random_state=args.seed,
    )
    del X_np, y_np
    gc.collect()

    validacion = StratifiedKFold(
        n_splits=NUM_PLIEGUES, shuffle=True, random_state=args.seed
    )
    pliegues = list(validacion.split(X_train, y_train))
    tiempo_prep_cpu = time.perf_counter() - t0

    n_train, n_features = X_train.shape
    n_test = X_test.shape[0]

    # 3. Transferencia Host-to-Device (H2D) sincronizada
    t_h2d_ini = sincronizar_y_tiempo(device)
    X_train_gpu = torch.from_numpy(X_train).to(device=device, dtype=torch.float32)
    X_test_gpu = torch.from_numpy(X_test).to(device=device, dtype=torch.float32)
    y_train_gpu = torch.from_numpy(y_train).to(device=device, dtype=torch.float32)
    meta_train_gpu = torch.zeros((n_train, 3), dtype=torch.float32, device=device)
    meta_test_gpu = torch.zeros((n_test, 3), dtype=torch.float32, device=device)
    t_h2d_fin = sincronizar_y_tiempo(device)
    tiempo_h2d = t_h2d_fin - t_h2d_ini
    pico_driver_mib = max(pico_driver_mib, _vram_driver_usada_mib(device))

    print(f"partición estratificada (80/20): entrenamiento = {n_train:,} | prueba = {n_test:,}")
    print(f"variables de entrada: {n_features}\n")
    print(f"validación cruzada OOF: StratifiedKFold(n_splits={NUM_PLIEGUES})\n")

    aucs_base = {}
    tiempos_base = {}

    # 4. Modelo Base 1: XGBoost en GPU (tree_method="hist", device="cuda")
    nombre_xgb = "XGBoost GPU (hist)"
    print(f"[1/4] Entrenando {nombre_xgb}")

    t_oof_ini = sincronizar_y_tiempo(device)
    for num_pliegue, (idx_tr, idx_val) in enumerate(pliegues, start=1):
        X_tr_np = np.ascontiguousarray(X_train[idx_tr], dtype=np.float32)
        y_tr_np = np.ascontiguousarray(y_train[idx_tr], dtype=np.int64)
        X_val_np = np.ascontiguousarray(X_train[idx_val], dtype=np.float32)

        modelo_xgb = XGBClassifier(
            n_estimators=args.xgb_estimators,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cuda",
            random_state=args.seed + num_pliegue,
            eval_metric="logloss",
        )
        modelo_xgb.fit(X_tr_np, y_tr_np)
        prob_val = np.asarray(
            modelo_xgb.get_booster().predict(xgb.DMatrix(X_val_np)),
            dtype=np.float32,
        )
        idx_val_t = torch.as_tensor(idx_val, dtype=torch.long, device=device)
        meta_train_gpu[idx_val_t, 0] = torch.from_numpy(prob_val).to(device)
        print(f"  pliegue {num_pliegue}/{NUM_PLIEGUES} completado")

        del X_tr_np, y_tr_np, X_val_np, idx_val_t, modelo_xgb
    t_oof_fin = sincronizar_y_tiempo(device)
    tiempo_oof_xgb = t_oof_fin - t_oof_ini
    pico_driver_mib = max(pico_driver_mib, _vram_driver_usada_mib(device))

    t_fit_ini = sincronizar_y_tiempo(device)
    modelo_xgb_final = XGBClassifier(
        n_estimators=args.xgb_estimators,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cuda",
        random_state=args.seed,
        eval_metric="logloss",
    )
    modelo_xgb_final.fit(X_train, y_train)
    t_fit_fin = sincronizar_y_tiempo(device)
    tiempo_fit_xgb = t_fit_fin - t_fit_ini
    pico_driver_mib = max(pico_driver_mib, _vram_driver_usada_mib(device))

    t_pred_ini = sincronizar_y_tiempo(device)
    prob_test_xgb = np.asarray(
        modelo_xgb_final.get_booster().predict(xgb.DMatrix(X_test)),
        dtype=np.float32,
    )
    meta_test_gpu[:, 0] = torch.from_numpy(prob_test_xgb).to(device)
    t_pred_fin = sincronizar_y_tiempo(device)
    tiempo_pred_xgb = t_pred_fin - t_pred_ini

    subtotal_xgb = tiempo_oof_xgb + tiempo_fit_xgb + tiempo_pred_xgb
    auc_xgb = roc_auc_score(y_test, prob_test_xgb)
    aucs_base[nombre_xgb] = auc_xgb
    tiempos_base[nombre_xgb] = {
        "oof": tiempo_oof_xgb,
        "entrenamiento_final": tiempo_fit_xgb,
        "prediccion": tiempo_pred_xgb,
        "subtotal": subtotal_xgb,
    }
    print(f"  ROC-AUC en prueba: {auc_xgb:.4f} | tiempo GPU sincronizado: {subtotal_xgb:.2f} s\n")

    del modelo_xgb_final
    gc.collect()
    torch.cuda.empty_cache()

    # Función auxiliar para modelos neuronales en PyTorch CUDA
    def _ejecutar_red_oof(orden_paso, nombre, constructor, col_idx, lr, weight_decay):
        nonlocal pico_driver_mib
        print(f"[{orden_paso}/4] Entrenando {nombre}...")

        t_oof_i = sincronizar_y_tiempo(device)
        for num_pliegue, (idx_tr, idx_val) in enumerate(pliegues, start=1):
            semilla_modelo = args.seed + col_idx * 100 + num_pliegue
            torch.manual_seed(semilla_modelo)
            gen_gpu = torch.Generator(device=device).manual_seed(semilla_modelo)

            idx_tr_t = torch.as_tensor(idx_tr, dtype=torch.long, device=device)
            idx_val_t = torch.as_tensor(idx_val, dtype=torch.long, device=device)

            X_tr_n, X_val_n = _estandarizar_en_gpu(
                X_train_gpu[idx_tr_t], X_train_gpu[idx_val_t]
            )
            y_tr_t = y_train_gpu[idx_tr_t]

            red = constructor(n_features).to(device)
            _entrenar_red_gpu(
                red,
                X_tr_n,
                y_tr_t,
                device,
                args.epochs,
                args.batch_size,
                lr,
                weight_decay,
                gen_gpu,
            )
            meta_train_gpu[idx_val_t, col_idx] = _predecir_red_gpu(
                red, X_val_n, device, args.batch_size
            )
            print(f"  pliegue {num_pliegue}/{NUM_PLIEGUES} completado")

            del idx_tr_t, idx_val_t, X_tr_n, X_val_n, y_tr_t, red
        t_oof_f = sincronizar_y_tiempo(device)
        pico_driver_mib = max(pico_driver_mib, _vram_driver_usada_mib(device))

        t_fit_i = sincronizar_y_tiempo(device)
        semilla_final = args.seed + col_idx * 100
        torch.manual_seed(semilla_final)
        gen_final = torch.Generator(device=device).manual_seed(semilla_final)

        X_tr_full_n, X_te_full_n = _estandarizar_en_gpu(X_train_gpu, X_test_gpu)
        red_final = constructor(n_features).to(device)
        _entrenar_red_gpu(
            red_final,
            X_tr_full_n,
            y_train_gpu,
            device,
            args.epochs,
            args.batch_size,
            lr,
            weight_decay,
            gen_final,
        )
        t_fit_f = sincronizar_y_tiempo(device)
        pico_driver_mib = max(pico_driver_mib, _vram_driver_usada_mib(device))

        t_pred_i = sincronizar_y_tiempo(device)
        prob_test_t = _predecir_red_gpu(
            red_final, X_te_full_n, device, args.batch_size
        )
        meta_test_gpu[:, col_idx] = prob_test_t
        t_pred_f = sincronizar_y_tiempo(device)

        tiempo_oof_m = t_oof_f - t_oof_i
        tiempo_fit_m = t_fit_f - t_fit_i
        tiempo_pred_m = t_pred_f - t_pred_i
        subtotal = tiempo_oof_m + tiempo_fit_m + tiempo_pred_m
        auc_val = roc_auc_score(y_test, prob_test_t.detach().cpu().numpy())
        aucs_base[nombre] = auc_val
        tiempos_base[nombre] = {
            "oof": tiempo_oof_m,
            "entrenamiento_final": tiempo_fit_m,
            "prediccion": tiempo_pred_m,
            "subtotal": subtotal,
        }
        print(f"  ROC-AUC en prueba: {auc_val:.4f} | tiempo GPU sincronizado: {subtotal:.2f} s\n")

        del X_tr_full_n, X_te_full_n, red_final, prob_test_t
        torch.cuda.empty_cache()

    # 5. Modelo Base 2: MLP Tabular (PyTorch CUDA)
    _ejecutar_red_oof(
        orden_paso=2,
        nombre="MLP Tabular (PyTorch CUDA)",
        constructor=MLPTabular,
        col_idx=1,
        lr=3e-3,
        weight_decay=1e-4,
    )

    # 6. Modelo Base 3: FeatureResNet (PyTorch CUDA)
    _ejecutar_red_oof(
        orden_paso=3,
        nombre="FeatureResNet (PyTorch CUDA)",
        constructor=FeatureResNet,
        col_idx=2,
        lr=4e-3,
        weight_decay=1e-4,
    )

    # 7. Meta-Aprendiz Logístico en GPU sobre predicciones OOF (escala logit)
    print("[4/4] Entrenando Meta-Aprendiz Logístico en GPU...")
    t_meta_ini = sincronizar_y_tiempo(device)
    torch.manual_seed(args.seed)

    meta_train_logit = torch.logit(meta_train_gpu.clamp(1e-6, 1.0 - 1e-6))
    meta_test_logit = torch.logit(meta_test_gpu.clamp(1e-6, 1.0 - 1e-6))

    meta_modelo = MetaLogisticoGPU(n_modelos=3).to(device)
    opt_meta = torch.optim.AdamW(meta_modelo.parameters(), lr=0.05, weight_decay=1e-4)
    crit_meta = nn.BCEWithLogitsLoss()

    meta_modelo.train()
    for _ in range(350):
        opt_meta.zero_grad(set_to_none=True)
        perdida_meta = crit_meta(meta_modelo(meta_train_logit), y_train_gpu)
        perdida_meta.backward()
        opt_meta.step()

    meta_modelo.eval()
    with torch.no_grad():
        prob_ensamble_gpu = torch.sigmoid(meta_modelo(meta_test_logit))
    t_meta_fin = sincronizar_y_tiempo(device)
    tiempo_meta_gpu = t_meta_fin - t_meta_ini
    pico_driver_mib = max(pico_driver_mib, _vram_driver_usada_mib(device))

    # 8. Transferencia Device-to-Host (D2H) y evaluación final
    t_eval_ini = sincronizar_y_tiempo(device)
    prob_ensamble = prob_ensamble_gpu.detach().cpu().numpy()
    meta_test_np = meta_test_gpu.detach().cpu().numpy()
    pesos_meta = meta_modelo.lineal.weight.detach().cpu().numpy().ravel()
    sesgo_meta = float(meta_modelo.lineal.bias.detach().cpu().item())
    t_eval_fin = sincronizar_y_tiempo(device)
    tiempo_d2h = t_eval_fin - t_eval_ini

    t_metricas_ini = time.perf_counter()
    predicciones = (prob_ensamble >= 0.5).astype(np.int64)
    roc_auc = roc_auc_score(y_test, prob_ensamble)
    exactitud = accuracy_score(y_test, predicciones)
    matriz = confusion_matrix(y_test, predicciones)
    tiempo_eval_total = tiempo_d2h + (time.perf_counter() - t_metricas_ini)

    pico_torch_alloc_mib = _mib(torch.cuda.max_memory_allocated(device))
    pico_torch_reserv_mib = _mib(torch.cuda.max_memory_reserved(device))
    pico_vram_efectivo_mib = max(pico_driver_mib, pico_torch_reserv_mib)

    tiempo_entrenamiento_gpu = (
        sum(info["subtotal"] for info in tiempos_base.values()) + tiempo_meta_gpu
    )
    tiempo_gpu_total_sync = tiempo_h2d + tiempo_entrenamiento_gpu + tiempo_d2h

    ruta_grafica = _generar_grafica_defensa(
        ruta_salida=args.out_plot,
        y_test=y_test,
        meta_test_np=meta_test_np,
        nombres_base=list(aucs_base.keys()),
        aucs_base=aucs_base,
        prob_ensamble=prob_ensamble,
        auc_ensamble=roc_auc,
        exactitud=exactitud,
        matriz=matriz,
        nombre_gpu=nombre_gpu,
        n_total=registros_usados,
        tiempo_entrenamiento_gpu=tiempo_entrenamiento_gpu,
        pico_vram_mib=pico_vram_efectivo_mib,
    )
    tiempo_extremo_a_extremo = time.perf_counter() - inicio_extremo

    print()
    print("RESULTADOS FINALES")
    print()

    for idx_m, (nombre, auc_m) in enumerate(aucs_base.items()):
        print(f"  modelo base [{idx_m + 1}] {nombre:<30s} -> ROC-AUC: {auc_m:.4f} (peso logit = {pesos_meta[idx_m]:+.3f})")
    print(f"  sesgo del meta-aprendiz: {sesgo_meta:+.3f}")
    print(f"registros procesados: {registros_usados:,}")
    print(f"ROC-AUC (ensamble GPU): {roc_auc:.4f}")
    print(f"exactitud (ensamble GPU): {exactitud:.4f}")
    print("matriz de confusión (filas = real [0, 1], columnas = predicho [0, 1]):")
    print(_formatear_matriz(matriz))

    print("\ntiempos (sincronizados con torch.cuda.synchronize()):")
    print(f"  carga de datos CSV (CPU): {tiempo_carga_csv:.2f} s")
    print(f"  preparación y partición 80/20 (CPU): {tiempo_prep_cpu:.2f} s")
    print(f"  transferencia Host->Device (H2D): {tiempo_h2d:.4f} s")
    for nombre, t_info in tiempos_base.items():
        print(f"  {nombre}:")
        print(f"    oof (3 pliegues): {t_info['oof']:.2f} s")
        print(f"    entrenamiento final (100% train): {t_info['entrenamiento_final']:.2f} s")
        print(f"    predicción en prueba: {t_info['prediccion']:.4f} s")
        print(f"    subtotal GPU: {t_info['subtotal']:.2f} s")
    print(f"  entrenamiento meta-aprendiz (GPU): {tiempo_meta_gpu:.4f} s")
    print(f"  evaluación final + transferencia D2H: {tiempo_eval_total:.4f} s")
    print(f"  tiempo de entrenamiento en GPU: {tiempo_entrenamiento_gpu:.2f} s")
    print(f"  tiempo total en GPU (H2D + cómputo + D2H): {tiempo_gpu_total_sync:.2f} s")
    print(f"  tiempo total extremo a extremo (incluye gráfica): {tiempo_extremo_a_extremo:.2f} s")

    print("\nuso de memoria VRAM (límite RTX 3060 Ti = 8,192 MiB):")
    print(f"  pico tensores PyTorch (allocated): {pico_torch_alloc_mib:.1f} MiB")
    print(f"  pico caché PyTorch (reserved): {pico_torch_reserv_mib:.1f} MiB")
    print(
        f"  pico global en dispositivo (driver CUDA): {pico_vram_efectivo_mib:.1f} MiB "
        f"({100.0 * pico_vram_efectivo_mib / LIMITE_VRAM_MIB:.1f}% de 8 GiB)"
    )


if __name__ == "__main__":
    main()
