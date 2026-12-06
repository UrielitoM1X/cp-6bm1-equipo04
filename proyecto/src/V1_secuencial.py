# Limitar los hilos ANTES de importar NumPy y las bibliotecas de modelos.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier


# Configuración de la primera prueba.
ARCHIVO_DATOS = "train.csv"
NUM_REGISTROS = 3000
SEMILLA = 42
NUM_PLIEGUES = 3


def obtener_puntuaciones(modelo, datos):

    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(datos)[:, 1]

    return modelo.decision_function(datos)


def main():
    inicio_total = time.perf_counter()

    #cargar los datos.
    inicio = time.perf_counter()
    datos = pd.read_csv(ARCHIVO_DATOS)
    tiempo_carga = time.perf_counter() - inicio

    if "target" not in datos.columns or "ID_code" not in datos.columns:
        raise ValueError(
            "el archivo debe contener las columnas 'target' e 'ID_code'."
        )

    total_registros = len(datos)

    #selecciona la muestra y separamos X y Y
    inicio = time.perf_counter()

    if NUM_REGISTROS < total_registros:
        datos, _ = train_test_split(
            datos,
            train_size=NUM_REGISTROS,
            stratify=datos["target"],
            random_state=SEMILLA,
        )

    # Separar las variables de entrada y la variable objetivo.
    X = datos.drop(columns=["target", "ID_code"])
    y = datos["target"]

    # separamos el 20 para prueba y el 80 para entrenamiento
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=SEMILLA,
    )

    tiempo_preparacion = time.perf_counter() - inicio

    # modelos que se usaran
    modelos = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            n_jobs=1,
            random_state=SEMILLA,
        ),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf"),
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            n_jobs=1,
            tree_method="hist",
            random_state=SEMILLA,
            eval_metric="logloss",
        ),
    }

    # Configuración de la validación cruzada
    validacion = StratifiedKFold(
        n_splits=NUM_PLIEGUES,
        shuffle=True,
        random_state=SEMILLA,
    )

    # Una columna por modelo, tanto para entrenamiento como para prueba.
    meta_train = np.zeros((len(X_train), len(modelos)))
    meta_test = np.zeros((len(X_test), len(modelos)))

    tiempos_modelos = {}

    print("\nV1")
    print(f"registros en el archivo: {total_registros}")
    print(f"registros utilizados: {len(datos)}")
    print(f"entrenamiento: {len(X_train)}")
    print(f"prueba: {len(X_test)}")
    print(f"variables de entrada: {X.shape[1]}")
    print(f"pliegues para stacking: {NUM_PLIEGUES}\n")

    #se entrena cada modelo y se obtienen las predicciones fuera de muestra (OOF) para el meta-aprendiz 
    for columna, (nombre, modelo) in enumerate(modelos.items()):
        print(f"procesando {nombre}...")

        # Predicciones fuera de muestra para entrenar al meta-aprendiz.
        inicio = time.perf_counter()

        for numero, (indices_train, indices_val) in enumerate(
            validacion.split(X_train, y_train), start=1
        ):
            print(f"  pliegue {numero}/{NUM_PLIEGUES}")

            modelo_pliegue = clone(modelo)
            modelo_pliegue.fit(
                X_train.iloc[indices_train],
                y_train.iloc[indices_train],
            )

            meta_train[indices_val, columna] = obtener_puntuaciones(
                modelo_pliegue,
                X_train.iloc[indices_val],
            )

        tiempo_oof = time.perf_counter() - inicio

        # Reentrenar con todo el conjunto de entrenamiento.
        inicio = time.perf_counter()

        modelo_final = clone(modelo)
        modelo_final.fit(X_train, y_train)

        tiempo_entrenamiento_final = time.perf_counter() - inicio

        # Predicciones para la evaluación final.
        inicio = time.perf_counter()

        meta_test[:, columna] = obtener_puntuaciones(
            modelo_final,
            X_test,
        )

        tiempo_prediccion = time.perf_counter() - inicio

        tiempos_modelos[nombre] = {
            "oof": tiempo_oof,
            "entrenamiento_final": tiempo_entrenamiento_final,
            "prediccion": tiempo_prediccion,
        }

        print(f"  terminado: {nombre}\n")

    #entrenar el meta-aprendiz con las predicciones OOF.
    inicio = time.perf_counter()

    meta_aprendiz = LogisticRegression(
        max_iter=1000,
        random_state=SEMILLA,
    )
    meta_aprendiz.fit(meta_train, y_train)

    tiempo_meta = time.perf_counter() - inicio

    #evaluar el ensamble con el conjunto de prueba
    inicio = time.perf_counter()

    probabilidades = meta_aprendiz.predict_proba(meta_test)[:, 1]
    predicciones = meta_aprendiz.predict(meta_test)

    auc = roc_auc_score(y_test, probabilidades)
    exactitud = accuracy_score(y_test, predicciones)
    matriz = confusion_matrix(y_test, predicciones)

    tiempo_evaluacion = time.perf_counter() - inicio
    tiempo_total = time.perf_counter() - inicio_total

    #muestra los resultados y los tiempos de ejecución.
    print("resultados")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"exactitud: {exactitud:.4f}")
    print("matriz de confusión:")
    print(matriz)

    print("\ntiempos")
    print(f" carga de datos: {tiempo_carga:.2f} segundos")
    print(f"preparación de datos: {tiempo_preparacion:.2f} segundos")

    for nombre, tiempos in tiempos_modelos.items():
        print(f"\n{nombre}:")
        print(
            "  validación OOF "
            f"(entrenamiento y predicción): {tiempos['oof']:.2f} segundos"
        )
        print(
            "  entrenamiento final: "
            f"{tiempos['entrenamiento_final']:.2f} segundos"
        )
        print(
            "  predicción en prueba: "
            f"{tiempos['prediccion']:.2f} segundos"
        )

    print(f"\nentrenamiento del meta-aprendiz: {tiempo_meta:.2f} segundos")
    print(f"evaluación final: {tiempo_evaluacion:.2f} segundos")
    print(f"tiempo total: {tiempo_total:.2f} segundos")


if __name__ == "__main__":
    #limita a un hilo las bibliotecas numericas
    with threadpool_limits(limits=1):
        main()