"""
03_modelo_ml.py
===============
Entrena un RandomForestClassifier POR ESTADO en paralelo para predecir 'es_grave',
y optimiza hiperparametros con Ray Tune.

POR QUE ES DISTRIBUIDO:
  - El dataset (ya codificado) se sube una vez con ray.put() y se comparte.
  - Cada @ray.remote entrena el modelo de un estado en un nodo distinto:
    ~32 modelos entrenandose en paralelo a lo largo del cluster.
  - Ray Tune lanza num_samples pruebas de hiperparametros como trials paralelos,
    repartidos entre head + workers (busqueda bayesiana con Optuna).

Sobre las dependencias:
  La imagen base de Ray NO trae scikit-learn ni optuna. Se inyectan a los workers
  con runtime_env={"pip": [...]} para que las tareas remotas puedan importarlos.

Benchmark: entrenamiento por estado secuencial vs distribuido (+ modelo nacional
de referencia). Matriz de confusion global combinando las predicciones de todos
los estados. Metricas en /data/metricas_modelo.json
"""

import os
import json
import time

import numpy as np
import pandas as pd
import ray
from ray import tune, train
from ray.tune.search.optuna import OptunaSearch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

DIRECCION_RAY = "ray://localhost:10001"
RUTA_CLUSTER = "/data"
RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")

PARQUET = f"{RUTA_CLUSTER}/atus_limpio_parquet"
SALIDA = os.path.join(RUTA_LOCAL, "metricas_modelo.json")
ALMACEN_TUNE = f"{RUTA_CLUSTER}/ray_tune"  # storage de Ray Tune (en el volumen)

FEATURES = ["id_municipio", "id_hora", "id_mes", "causaacc_enc", "tipaccid_enc"]
OBJETIVO = "es_grave"

# Paquetes que faltan en la imagen base y se instalan en los workers por job.
RUNTIME_ENV = {"pip": ["scikit-learn==1.3.2", "optuna>=3.4"]}

MIN_FILAS_ESTADO = 50   # estados con menos filas se omiten (no hay senal suficiente)
NUM_SAMPLES_TUNE = 25   # pruebas de hiperparametros (20-30)


def titulo(texto):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


def preparar(df):
    """Codifica causaacc/tipaccid con LabelEncoder y limpia features numericas.
    Se codifica GLOBALMENTE (antes de repartir) para que todos los modelos
    compartan el mismo espacio de categorias."""
    df = df.copy()
    for col in ["id_municipio", "id_hora", "id_mes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)
    df["causaacc_enc"] = LabelEncoder().fit_transform(df["causaacc"].astype(str))
    df["tipaccid_enc"] = LabelEncoder().fit_transform(df["tipaccid"].astype(str))
    df[OBJETIVO] = pd.to_numeric(df[OBJETIVO], errors="coerce").fillna(0).astype(int)
    df["id_entidad"] = df["id_entidad"].astype(int)
    return df


def entrenar_para_estado(df, estado):
    """Entrena y evalua un RandomForest para un estado. Devuelve metricas y las
    predicciones del conjunto de prueba (para la matriz de confusion global)."""
    sub = df[df["id_entidad"] == estado]
    if len(sub) < MIN_FILAS_ESTADO or sub[OBJETIVO].nunique() < 2:
        return None
    X, y = sub[FEATURES], sub[OBJETIVO]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return {
        "estado": int(estado),
        "n": int(len(sub)),
        "accuracy": float(accuracy_score(yte, pred)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "y_test": [int(v) for v in yte.tolist()],
        "y_pred": [int(v) for v in pred.tolist()],
    }


entrenar_para_estado_remoto = ray.remote(entrenar_para_estado)


def entrenar_nacional(df):
    """Un solo modelo con TODO el pais (referencia de exactitud global)."""
    X, y = df[FEATURES], df[OBJETIVO]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "matriz_confusion": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
    }


def entrenar_tune(config, datos=None):
    """Trainable de Ray Tune: entrena con un set de hiperparametros y reporta F1.
    'datos' llega via tune.with_parameters (guardado en el object store)."""
    Xtr, Xte, ytr, yte = datos
    clf = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        min_samples_split=config["min_samples_split"],
        n_jobs=1,
        random_state=42,
    )
    clf.fit(Xtr, ytr)
    f1 = f1_score(yte, clf.predict(Xte), zero_division=0)
    train.report({"f1": float(f1)})


def matriz_confusion_global(resultados):
    """Combina y_test/y_pred de todos los estados en una matriz 2x2."""
    y_true, y_pred = [], []
    for r in resultados:
        y_true.extend(r["y_test"])
        y_pred.extend(r["y_pred"])
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def optimizar_hiperparametros(df):
    """Ray Tune con Optuna sobre una muestra nacional (trials en paralelo)."""
    muestra = df.sample(min(40000, len(df)), random_state=42)
    X, y = muestra[FEATURES].to_numpy(), muestra[OBJETIVO].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    espacio = {
        "n_estimators": tune.choice([50, 100, 200, 300]),
        "max_depth": tune.choice([5, 10, 20, None]),
        "min_samples_split": tune.choice([2, 5, 10]),
    }
    tuner = tune.Tuner(
        tune.with_parameters(entrenar_tune, datos=(Xtr, Xte, ytr, yte)),
        param_space=espacio,
        tune_config=tune.TuneConfig(
            metric="f1", mode="max",
            num_samples=NUM_SAMPLES_TUNE,
            search_alg=OptunaSearch(),
        ),
        run_config=train.RunConfig(name="atus_rf", storage_path=ALMACEN_TUNE),
    )
    resultados = tuner.fit()
    mejor = resultados.get_best_result(metric="f1", mode="max")
    return {"config": mejor.config, "f1": float(mejor.metrics["f1"])}


def main():
    titulo("03 - MODELO ML DISTRIBUIDO (RandomForest por estado + Ray Tune)")
    # runtime_env instala sklearn/optuna en los workers para las tareas remotas.
    ray.init(address=DIRECCION_RAY, runtime_env=RUNTIME_ENV)
    try:
        print(f"Nodos: {len(ray.nodes())} | CPUs: {ray.cluster_resources().get('CPU')}")
        df = preparar(ray.data.read_parquet(PARQUET).to_pandas().dropna(subset=["id_entidad"]))
        estados = sorted(df["id_entidad"].unique().tolist())
        print(f"Registros: {len(df):,} | Estados: {len(estados)}")

        # ---------- Secuencial (un estado tras otro) ----------
        titulo("Entrenamiento por estado SECUENCIAL")
        t0 = time.perf_counter()
        sec = [r for r in (entrenar_para_estado(df, e) for e in estados) if r]
        t_seq = time.perf_counter() - t0
        print(f"Secuencial: {len(sec)} modelos en {t_seq:.2f}s")

        # ---------- Distribuido (@ray.remote en paralelo) ----------
        titulo("Entrenamiento por estado DISTRIBUIDO")
        df_ref = ray.put(df)
        t0 = time.perf_counter()
        futuros = [entrenar_para_estado_remoto.remote(df_ref, e) for e in estados]
        dist = [r for r in ray.get(futuros) if r]
        t_dist = time.perf_counter() - t0
        print(f"Distribuido: {len(dist)} modelos en {t_dist:.2f}s")
        speedup = t_seq / t_dist if t_dist > 0 else float("nan")
        print(f"Speedup (secuencial / distribuido): {speedup:.2f}x")

        # ---------- Modelo nacional de referencia ----------
        titulo("Modelo nacional unico (referencia)")
        t0 = time.perf_counter()
        nacional = entrenar_nacional(df)
        t_nac = time.perf_counter() - t0
        print(f"Nacional: acc={nacional['accuracy']:.3f} f1={nacional['f1']:.3f} "
              f"en {t_nac:.2f}s")

        # ---------- Matriz de confusion global ----------
        cm_global = matriz_confusion_global(dist)
        print(f"Matriz de confusion global (combinando estados): {cm_global}")

        # ---------- Ray Tune ----------
        titulo(f"Optimizacion de hiperparametros con Ray Tune ({NUM_SAMPLES_TUNE} trials)")
        mejor = optimizar_hiperparametros(df)
        print(f"Mejor config: {mejor['config']} | F1={mejor['f1']:.3f}")

        # ---------- Guardado ----------
        metricas = {
            "por_estado": [
                {k: r[k] for k in ("estado", "n", "accuracy", "f1")} for r in dist
            ],
            "matriz_confusion_global": cm_global,
            "modelo_nacional": nacional,
            "tune_mejor": mejor,
            "benchmark": {
                "t_secuencial": round(t_seq, 3),
                "t_distribuido": round(t_dist, 3),
                "t_nacional": round(t_nac, 3),
                "speedup": round(speedup, 3),
                "n_modelos": len(dist),
            },
        }
        with open(SALIDA, "w", encoding="utf-8") as f:
            json.dump(metricas, f, ensure_ascii=False, indent=2)
        print(f"\nMetricas guardadas en {SALIDA}")
    finally:
        ray.shutdown()
        print("Conexion al cluster cerrada.")


if __name__ == "__main__":
    main()
