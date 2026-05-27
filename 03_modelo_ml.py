"""
03_modelo_ml.py
===============
Modelo de ML clasico (scikit-learn, SIN Ray): RandomForestClassifier por estado para
predecir 'es_grave', matriz de confusion global y un modelo nacional de referencia.

El computo DISTRIBUIDO del proyecto vive en:
  - 01_preprocesamiento.py  -> ray.data (lectura/limpieza distribuida)
  - 02_analisis_distribuido.py -> @ray.remote (una tarea por estado)
Este paso solo entrena el modelo y guarda metricas; no necesita el cluster.

Lee el parquet limpio y guarda metricas en /data/metricas_modelo.json
"""

import os
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")
PARQUET = os.path.join(RUTA_LOCAL, "atus_limpio_parquet")
SALIDA = os.path.join(RUTA_LOCAL, "metricas_modelo.json")

FEATURES = ["id_municipio", "id_hora", "id_mes", "causaacc_enc", "tipaccid_enc"]
OBJETIVO = "es_grave"
# Nombres legibles de las variables (para la grafica de importancia).
NOMBRES_FEATURES = {
    "id_municipio": "Municipio", "id_hora": "Hora", "id_mes": "Mes",
    "causaacc_enc": "Causa", "tipaccid_enc": "Tipo de accidente",
}
MIN_FILAS_ESTADO = 50      # estados con menos filas se omiten
MUESTRA_NACIONAL = 200000  # tope de filas para el modelo nacional (rapido)


def titulo(texto):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


def preparar(df):
    """Codifica causaacc/tipaccid con LabelEncoder y limpia features numericas."""
    df = df.copy()
    for col in ["id_municipio", "id_hora", "id_mes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)
    df["causaacc_enc"] = LabelEncoder().fit_transform(df["causaacc"].astype(str))
    df["tipaccid_enc"] = LabelEncoder().fit_transform(df["tipaccid"].astype(str))
    df[OBJETIVO] = pd.to_numeric(df[OBJETIVO], errors="coerce").fillna(0).astype(int)
    df["id_entidad"] = df["id_entidad"].astype(int)
    return df


def entrenar_estado(sub):
    """Entrena y evalua un RandomForest para un estado. Devuelve metricas y las
    predicciones del conjunto de prueba (para la matriz de confusion global)."""
    if len(sub) < MIN_FILAS_ESTADO or sub[OBJETIVO].nunique() < 2:
        return None
    X, y = sub[FEATURES], sub[OBJETIVO]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "y_test": [int(v) for v in yte.tolist()],
        "y_pred": [int(v) for v in pred.tolist()],
    }


def entrenar_nacional(df):
    """Un modelo con una muestra nacional (referencia de exactitud global)."""
    muestra = df.sample(min(MUESTRA_NACIONAL, len(df)), random_state=42)
    X, y = muestra[FEATURES], muestra[OBJETIVO]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    importancia = {NOMBRES_FEATURES[f]: float(v)
                   for f, v in zip(FEATURES, clf.feature_importances_)}
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "matriz_confusion": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
        "importancia_variables": importancia,
    }


def main():
    titulo("03 - MODELO ML (RandomForest por estado, scikit-learn, sin Ray)")
    crudo = pd.read_parquet(PARQUET).dropna(subset=["id_entidad"])
    n_total = len(crudo)
    # Filtra a 2018+ por calidad/consistencia de schema en anios recientes.
    crudo = crudo[pd.to_numeric(crudo["anio"], errors="coerce") >= 2018]
    print(f"Registros en parquet: {n_total:,} | usados para ML (anio>=2018): {len(crudo):,}")
    df = preparar(crudo)
    estados = sorted(df["id_entidad"].unique().tolist())
    print(f"Estados: {len(estados)}")

    # ---------- Un modelo por estado ----------
    titulo("Entrenando un RandomForest por estado")
    t0 = time.perf_counter()
    por_estado, y_true, y_pred = [], [], []
    for e in estados:
        r = entrenar_estado(df[df["id_entidad"] == e])
        if not r:
            continue
        por_estado.append({"estado": int(e), "accuracy": r["accuracy"], "f1": r["f1"]})
        y_true.extend(r["y_test"])
        y_pred.extend(r["y_pred"])
    t_estados = time.perf_counter() - t0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    print(f"{len(por_estado)} modelos en {t_estados:.2f}s | matriz de confusion global: {cm}")

    # ---------- Modelo nacional de referencia ----------
    titulo("Modelo nacional de referencia (muestra)")
    nacional = entrenar_nacional(df)
    print(f"Nacional: acc={nacional['accuracy']:.3f} f1={nacional['f1']:.3f}")

    # ---------- Guardado ----------
    metricas = {
        "por_estado": por_estado,
        "matriz_confusion_global": cm,   # 04_dashboard.py lee esta clave
        "modelo_nacional": nacional,
        "importancia_variables": nacional.get("importancia_variables", {}),
        "tiempo_entrenamiento_estados": round(t_estados, 3),
        "n_modelos": len(por_estado),
    }
    with open(SALIDA, "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)
    print(f"\nMetricas guardadas en {SALIDA}")


if __name__ == "__main__":
    main()
