"""
04_dashboard.py
===============
Genera las graficas finales a partir de los resultados de los pasos 01-03.

Produce en /data/graficas/:
  - dashboard_2x2.png   : top10 estados (con IC del bootstrap), accidentes por hora,
                          top5 causas, proporcion de gravedad.
  - matriz_confusion.png: matriz de confusion global del modelo.
  - speedups.png        : speedups comparativos de las 3 etapas.

Usa Ray Data para leer el Parquet (lectura distribuida) y luego matplotlib/seaborn
en el driver para dibujar. Si hay catalogo de entidades, hace JOIN; si no, usa el
catalogo INEGI embebido (claves 1-32) para mostrar nombres reales.
"""

import os
import json

import matplotlib
matplotlib.use("Agg")  # backend sin pantalla (corre headless)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import ray

DIRECCION_RAY = "ray://localhost:10001"
RUTA_CLUSTER = "/data"
RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")

PARQUET = f"{RUTA_CLUSTER}/atus_limpio_parquet"
DIR_GRAFICAS = os.path.join(RUTA_LOCAL, "graficas")

# Catalogo INEGI de entidades federativas (clave -> nombre).
ENTIDADES = {
    1: "Aguascalientes", 2: "Baja California", 3: "Baja California Sur",
    4: "Campeche", 5: "Coahuila", 6: "Colima", 7: "Chiapas", 8: "Chihuahua",
    9: "Ciudad de Mexico", 10: "Durango", 11: "Guanajuato", 12: "Guerrero",
    13: "Hidalgo", 14: "Jalisco", 15: "Mexico", 16: "Michoacan", 17: "Morelos",
    18: "Nayarit", 19: "Nuevo Leon", 20: "Oaxaca", 21: "Puebla", 22: "Queretaro",
    23: "Quintana Roo", 24: "San Luis Potosi", 25: "Sinaloa", 26: "Sonora",
    27: "Tabasco", 28: "Tamaulipas", 29: "Tlaxcala", 30: "Veracruz",
    31: "Yucatan", 32: "Zacatecas",
}


def titulo(texto):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


def cargar_catalogo():
    """Si existe ./data/catalogo_entidades.csv (cols clave/id + nombre) lo usa;
    si no, devuelve el catalogo INEGI embebido."""
    ruta = os.path.join(RUTA_LOCAL, "catalogo_entidades.csv")
    if os.path.isfile(ruta):
        try:
            cat = pd.read_csv(ruta, encoding="latin1")
            col_id = next(c for c in cat.columns if "ent" in c.lower() or "clave" in c.lower())
            col_nom = next(c for c in cat.columns if "nom" in c.lower())
            return {int(r[col_id]): str(r[col_nom]) for _, r in cat.iterrows()}
        except Exception as e:  # noqa: BLE001
            print(f"  (No se pudo leer catalogo externo: {e}; uso el embebido)")
    return ENTIDADES


def nombre_estado(clave, catalogo):
    return catalogo.get(int(clave), f"Edo {clave}")


def leer_json(nombre):
    ruta = os.path.join(RUTA_LOCAL, nombre)
    if not os.path.isfile(ruta):
        print(f"  AVISO: falta {ruta} (corre el paso previo). Se omite lo que dependa de el.")
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def dashboard_principal(analisis, df, catalogo):
    """Figura 2x2 con seaborn."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Siniestros viales en Mexico (ATUS-INEGI) - Analisis distribuido",
                 fontsize=16, fontweight="bold")

    # (1) Top 10 estados por % graves con barras de error del bootstrap.
    por_estado = analisis["por_estado"]
    boot = analisis.get("bootstrap_top10", {})
    top10 = sorted(por_estado.values(), key=lambda r: r["total_accidentes"], reverse=True)[:10]
    nombres = [nombre_estado(r["estado"], catalogo) for r in top10]
    medias = [boot.get(str(r["estado"]), {}).get("media", r["porcentaje_graves"]) for r in top10]
    err_lo = [m - boot.get(str(r["estado"]), {}).get("lo", m) for m, r in zip(medias, top10)]
    err_hi = [boot.get(str(r["estado"]), {}).get("hi", m) - m for m, r in zip(medias, top10)]
    ax[0, 0].barh(nombres, medias, xerr=[err_lo, err_hi], color="#c0392b",
                  capsize=4, ecolor="#2c3e50")
    ax[0, 0].invert_yaxis()
    ax[0, 0].set_title("Top 10 estados (mas accidentes): % graves con IC95% (bootstrap)")
    ax[0, 0].set_xlabel("% de siniestros graves")

    # (2) Accidentes por hora.
    por_hora = df["id_hora"].dropna().astype(int).value_counts().sort_index()
    sns.barplot(x=por_hora.index, y=por_hora.values, ax=ax[0, 1], color="#2980b9")
    ax[0, 1].set_title("Accidentes por hora del dia")
    ax[0, 1].set_xlabel("Hora")
    ax[0, 1].set_ylabel("Accidentes")

    # (3) Top 5 causas.
    top_causas = df["causaacc"].astype(str).value_counts().head(5)
    sns.barplot(x=top_causas.values, y=top_causas.index, ax=ax[1, 0], color="#27ae60")
    ax[1, 0].set_title("Top 5 causas de accidente (codigo)")
    ax[1, 0].set_xlabel("Accidentes")

    # (4) Proporcion de gravedad.
    graves = int(df["es_grave"].sum())
    no_graves = int(len(df) - graves)
    ax[1, 1].pie([no_graves, graves], labels=["No graves", "Graves"],
                 autopct="%1.1f%%", colors=["#95a5a6", "#e74c3c"], startangle=90)
    ax[1, 1].set_title("Proporcion de gravedad")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    ruta = os.path.join(DIR_GRAFICAS, "dashboard_2x2.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_matriz_confusion(metricas):
    cm = np.array(metricas["matriz_confusion_global"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No grave", "Grave"],
                yticklabels=["No grave", "Grave"], ax=ax)
    ax.set_title("Matriz de confusion global (modelos por estado)")
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "matriz_confusion.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_speedups(bench_pre, analisis, metricas):
    etapas, valores = [], []
    if bench_pre:
        etapas.append("Preproceso\n(01)")
        valores.append(bench_pre["speedup"])
    if analisis:
        etapas.append("Analisis\n(02)")
        valores.append(analisis["benchmark"]["speedup"])
    if metricas:
        etapas.append("ML por estado\n(03)")
        valores.append(metricas["benchmark"]["speedup"])
    if not etapas:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    barras = sns.barplot(x=etapas, y=valores, ax=ax, palette="viridis")
    ax.axhline(1.0, ls="--", color="gray", label="sin aceleracion (1x)")
    for i, v in enumerate(valores):
        ax.text(i, v, f"{v:.2f}x", ha="center", va="bottom", fontweight="bold")
    ax.set_title("Speedup: secuencial vs distribuido por etapa")
    ax.set_ylabel("Speedup (x)")
    ax.legend()
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "speedups.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def main():
    titulo("04 - DASHBOARD DE RESULTADOS")
    os.makedirs(DIR_GRAFICAS, exist_ok=True)
    ray.init(address=DIRECCION_RAY)
    try:
        print(f"Nodos: {len(ray.nodes())}")
        catalogo = cargar_catalogo()
        df = ray.data.read_parquet(PARQUET).to_pandas()  # lectura distribuida
        print(f"Registros leidos: {len(df):,}")

        analisis = leer_json("resultados_analisis.json")
        metricas = leer_json("metricas_modelo.json")
        bench_pre = leer_json("benchmark_preproceso.json")

        titulo("Generando graficas")
        if analisis:
            dashboard_principal(analisis, df, catalogo)
        if metricas:
            grafica_matriz_confusion(metricas)
        grafica_speedups(bench_pre, analisis, metricas)

        print(f"\nGraficas en {DIR_GRAFICAS}")
    finally:
        ray.shutdown()
        print("Conexion al cluster cerrada.")


if __name__ == "__main__":
    main()
