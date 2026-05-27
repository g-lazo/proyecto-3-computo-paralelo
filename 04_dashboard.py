"""
04_dashboard.py
===============
Genera las graficas finales a partir de los resultados de los pasos 01-03.

Produce en /data/graficas/:
  - dashboard_2x2.png   : top10 estados (con IC del bootstrap), accidentes por hora,
                          top5 causas, proporcion de gravedad.
  - matriz_confusion.png: matriz de confusion global del modelo.
  - speedups.png        : speedups comparativos de las 3 etapas.

Lee el Parquet con pandas (SIN Ray; el dashboard solo muestra resultados) y dibuja con
matplotlib/seaborn. Si hay catalogo de entidades, hace JOIN; si no, usa el catalogo
INEGI embebido (claves 1-32) para mostrar nombres reales.
"""

import os
import json

import matplotlib
matplotlib.use("Agg")  # backend sin pantalla (corre headless)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")

PARQUET = os.path.join(RUTA_LOCAL, "atus_limpio_parquet")
DIR_GRAFICAS = os.path.join(RUTA_LOCAL, "graficas")
DIR_CATALOGOS = os.path.join(RUTA_LOCAL, "catalogos")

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


def _buscar_col(columnas, *claves):
    """Encuentra una columna por nombre (sin distinguir mayusculas)."""
    for clave in claves:
        for c in columnas:
            if c.lower() == clave.lower():
                return c
    return None


def cargar_entidades():
    """JOIN id_entidad -> nom_entidad desde catalogos/tc_entidad.csv (utf-8).
    Si el archivo falta, usa el catalogo INEGI embebido."""
    ruta = os.path.join(DIR_CATALOGOS, "tc_entidad.csv")
    if not os.path.isfile(ruta):
        print(f"  AVISO: no se encontro {ruta}; uso catalogo embebido.")
        return dict(ENTIDADES)
    cat = pd.read_csv(ruta, encoding="utf-8")
    col_id = _buscar_col(cat.columns, "id_entidad", "cve_ent", "entidad")
    col_nom = _buscar_col(cat.columns, "nom_entidad", "nom_ent", "nombre")
    mapa = {int(r[col_id]): str(r[col_nom]) for _, r in cat.iterrows()}
    print(f"  Catalogo entidades: {len(mapa)} estados desde tc_entidad.csv")
    return mapa


def cargar_municipios():
    """JOIN id_municipio -> nom_municipio desde catalogos/tc_municipio.csv (utf-8).
    Si el catalogo trae id_entidad, la clave es (id_entidad, id_municipio) para
    desambiguar municipios con el mismo id en distintos estados.
    Devuelve (mapa, usa_clave_compuesta)."""
    ruta = os.path.join(DIR_CATALOGOS, "tc_municipio.csv")
    if not os.path.isfile(ruta):
        print(f"  AVISO: no se encontro {ruta}; los municipios se mostraran por ID.")
        return None, False
    cat = pd.read_csv(ruta, encoding="utf-8")
    col_mun = _buscar_col(cat.columns, "id_municipio", "cve_mun", "municipio")
    col_nom = _buscar_col(cat.columns, "nom_municipio", "nom_mun", "nombre")
    col_ent = _buscar_col(cat.columns, "id_entidad", "cve_ent", "entidad")
    mapa = {}
    for _, r in cat.iterrows():
        nombre = str(r[col_nom])
        if col_ent is not None:
            mapa[(int(r[col_ent]), int(r[col_mun]))] = nombre
        else:
            mapa[int(r[col_mun])] = nombre
    clave = "(id_entidad, id_municipio)" if col_ent is not None else "id_municipio"
    print(f"  Catalogo municipios: {len(mapa)} entradas (clave {clave})")
    return mapa, col_ent is not None


def nombre_estado(clave, entidades):
    return entidades.get(int(clave), f"Edo {clave}")


def nombre_municipio(ent, mun, municipios, compuesta):
    if municipios is None:
        return f"Mun {int(mun)}"
    clave = (int(ent), int(mun)) if compuesta else int(mun)
    return municipios.get(clave, f"Mun {int(mun)}")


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
    fig.suptitle("Siniestros viales en México (ATUS-INEGI) — Análisis distribuido",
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
    ax[0, 0].set_title("Top 10 estados (más accidentes): % graves con IC95% (bootstrap)")
    ax[0, 0].set_xlabel("% de siniestros graves")

    # (2) Accidentes por hora.
    por_hora = df["id_hora"].dropna().astype(int).value_counts().sort_index()
    sns.barplot(x=por_hora.index, y=por_hora.values, ax=ax[0, 1], color="#2980b9")
    ax[0, 1].set_title("Accidentes por hora del día")
    ax[0, 1].set_xlabel("Hora")
    ax[0, 1].set_ylabel("Accidentes")

    # (3) Top 5 causas.
    top_causas = df["causaacc"].astype(str).value_counts().head(5)
    sns.barplot(x=top_causas.values, y=top_causas.index, ax=ax[1, 0], color="#27ae60")
    ax[1, 0].set_title("Top 5 causas de accidente (código)")
    ax[1, 0].set_xlabel("Accidentes")

    # (4) Proporcion por clasificacion oficial (CLASACC).
    conteo_clas = df["clasacc"].astype(str).str.strip().value_counts()
    ax[1, 1].pie(conteo_clas.values, labels=conteo_clas.index, autopct="%1.1f%%",
                 startangle=90, colors=sns.color_palette("Set2", len(conteo_clas)))
    ax[1, 1].set_title("Proporción por clasificación (CLASACC)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    ruta = os.path.join(DIR_GRAFICAS, "analisis_panel_general.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_top_municipios(df, municipios, compuesta, entidades):
    """Top 10 municipios con mas accidentes, con nombres reales (JOIN catalogo)."""
    conteo = (
        df.dropna(subset=["id_entidad", "id_municipio"])
          .groupby(["id_entidad", "id_municipio"]).size()
          .sort_values(ascending=False).head(10)
    )
    etiquetas, valores = [], []
    for (ent, mun), n in conteo.items():
        nom_mun = nombre_municipio(ent, mun, municipios, compuesta)
        nom_ent = nombre_estado(ent, entidades)
        etiquetas.append(f"{nom_mun} ({nom_ent})")
        valores.append(int(n))
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(x=valores, y=etiquetas, ax=ax, color="#8e44ad")
    ax.set_title("Top 10 municipios con más accidentes")
    ax.set_xlabel("Accidentes")
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "analisis_top_municipios.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_top_fatalidad(analisis, entidades):
    """Top 10 estados por TASA de fatalidad (% Fatal), no por volumen.
    Solo estados con volumen suficiente para que el % sea representativo."""
    por_estado = list(analisis["por_estado"].values())
    candidatos = [r for r in por_estado if r.get("total_accidentes", 0) >= 1000]
    if len(candidatos) < 10:
        candidatos = por_estado
    top = sorted(candidatos, key=lambda r: r.get("pct_fatal", 0), reverse=True)[:10]
    nombres = [nombre_estado(r["estado"], entidades) for r in top]
    valores = [r.get("pct_fatal", 0) for r in top]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=valores, y=nombres, ax=ax, color="#922b21")
    ax.invert_yaxis()
    ax.set_title("Top 10 estados por tasa de fatalidad (% accidentes Fatal)")
    ax.set_xlabel("% Fatal")
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "analisis_top_fatalidad.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_tendencia_anual(df):
    """Tendencia 1997-2024: % de accidentes por clasificacion (CLASACC) por anio."""
    d = df.copy()
    d["anio"] = pd.to_numeric(d["anio"], errors="coerce")
    d = d.dropna(subset=["anio"])
    d["anio"] = d["anio"].astype(int)
    d["clasacc"] = d["clasacc"].astype(str).str.strip()
    tabla = d.groupby(["anio", "clasacc"]).size().unstack(fill_value=0)
    prop = tabla.div(tabla.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in prop.columns:
        ax.plot(prop.index, prop[col], marker="o", label=col)
    ax.set_title("Tendencia anual: % por clasificación de gravedad (CLASACC)")
    ax.set_xlabel("Año")
    ax.set_ylabel("% de accidentes")
    ax.legend(title="Clasificación")
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "analisis_tendencia_anual.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_metricas_modelo(metricas, entidades):
    """Muestra los 32 modelos en UNA figura: F1 (barras) y accuracy (puntos) por estado,
    ordenados por F1, con linea de referencia del modelo nacional. Asi se ve de un vistazo
    en que estados el modelo predice mejor o peor."""
    por_estado = metricas.get("por_estado", [])
    if not por_estado:
        return
    pe = sorted(por_estado, key=lambda r: r["f1"], reverse=True)
    nombres = [nombre_estado(r["estado"], entidades) for r in pe]
    f1 = [r["f1"] for r in pe]
    acc = [r["accuracy"] for r in pe]
    nacional = metricas.get("modelo_nacional", {})

    fig, ax = plt.subplots(figsize=(10, 9))
    y = list(range(len(nombres)))
    ax.barh(y, f1, color="#2e86c1", label="F1 (gravedad)")
    ax.scatter(acc, y, color="#e67e22", zorder=3, s=25, label="Accuracy")
    ax.set_yticks(y)
    ax.set_yticklabels(nombres, fontsize=8)
    ax.invert_yaxis()
    if "f1" in nacional:
        ax.axvline(nacional["f1"], ls="--", color="gray",
                   label=f"F1 nacional ({nacional['f1']:.2f})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Puntuación (0–1)")
    ax.set_title(f"Desempeño del modelo por estado ({len(pe)} modelos RandomForest)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "modelo_desempeno_por_estado.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


ORDEN_DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]


def grafica_heatmap_hora(df):
    """Heatmap de accidentes por hora x dia de la semana (si hay 'diasemana'; si no,
    hora x mes). Revela los picos de riesgo (ej. viernes noche)."""
    d = df.copy()
    d["id_hora"] = pd.to_numeric(d["id_hora"], errors="coerce")
    d = d.dropna(subset=["id_hora"])
    d["id_hora"] = d["id_hora"].astype(int)

    tiene_dia = "diasemana" in d.columns and d["diasemana"].astype(str).str.strip().ne("").any() \
        and d["diasemana"].notna().any()
    if tiene_dia:
        d["diasemana"] = d["diasemana"].astype(str).str.strip().str.capitalize()
        tabla = d.pivot_table(index="diasemana", columns="id_hora", aggfunc="size", fill_value=0)
        tabla = tabla.reindex([x for x in ORDEN_DIAS if x in tabla.index])
        ylabel, titulo_fig = "Día de la semana", "Accidentes por hora y día de la semana"
    else:
        d["id_mes"] = pd.to_numeric(d["id_mes"], errors="coerce")
        tabla = d.pivot_table(index="id_mes", columns="id_hora", aggfunc="size", fill_value=0)
        ylabel, titulo_fig = "Mes", "Accidentes por hora y mes"

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(tabla, cmap="rocket_r", ax=ax, cbar_kws={"label": "Nº de accidentes"})
    ax.set_title(titulo_fig)
    ax.set_xlabel("Hora del día")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "analisis_heatmap_hora.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_importancia(metricas):
    """Importancia de cada variable para predecir la gravedad (modelo nacional)."""
    imp = metricas.get("importancia_variables", {})
    if not imp:
        return
    items = sorted(imp.items(), key=lambda kv: kv[1])
    nombres = [k for k, _ in items]
    valores = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=valores, y=nombres, ax=ax, color="#16a085")
    for i, v in enumerate(valores):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
    ax.set_title("Importancia de variables para predecir gravedad")
    ax.set_xlabel("Importancia (suma = 1)")
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "modelo_importancia_variables.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_matriz_confusion(metricas):
    cm = np.array(metricas["matriz_confusion_global"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No grave", "Grave"],
                yticklabels=["No grave", "Grave"], ax=ax)
    ax.set_title("Matriz de confusión global (modelos por estado)")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "modelo_matriz_confusion.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def grafica_rendimiento(bench_pre, analisis):
    """Compara TIEMPOS: Pandas secuencial (referencia) vs Ray distribuido, por etapa.
    Mostrar los segundos deja claro contra que se compara (Pandas) y quien gana."""
    etapas, t_seq, t_dist, speedups = [], [], [], []
    if bench_pre:
        etapas.append("Preproceso\n(01, Ray Data)")
        t_seq.append(bench_pre["t_pandas"])
        t_dist.append(bench_pre["t_ray"])
        speedups.append(bench_pre["speedup"])
    if analisis and "benchmark" in analisis:
        b = analisis["benchmark"]
        etapas.append("Análisis\n(02, @ray.remote)")
        t_seq.append(b["t_secuencial"])
        t_dist.append(b["t_distribuido"])
        speedups.append(b["speedup"])
    if not etapas:
        return

    x = np.arange(len(etapas))
    ancho = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - ancho / 2, t_seq, ancho, label="Pandas secuencial (referencia)", color="#95a5a6")
    ax.bar(x + ancho / 2, t_dist, ancho, label="Ray distribuido", color="#27ae60")
    ax.set_xticks(x)
    ax.set_xticklabels(etapas)
    ax.set_ylabel("Tiempo (segundos) — menos es mejor")
    ax.set_title("Rendimiento: Pandas secuencial (referencia) vs Ray distribuido")
    ax.legend()
    tope = max(max(t_seq), max(t_dist))
    for i in range(len(etapas)):
        ax.text(x[i] - ancho / 2, t_seq[i], f"{t_seq[i]:.1f}s", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + ancho / 2, t_dist[i], f"{t_dist[i]:.1f}s", ha="center", va="bottom", fontsize=8)
        rotulo = f"Ray {speedups[i]:.2f}x" + ("  (más rápido)" if speedups[i] >= 1 else "  (más lento)")
        ax.text(x[i], tope * 1.10, rotulo, ha="center", fontweight="bold",
                color=("#1e8449" if speedups[i] >= 1 else "#c0392b"), fontsize=9)
    ax.set_ylim(0, tope * 1.22)
    fig.tight_layout()
    ruta = os.path.join(DIR_GRAFICAS, "rendimiento_ray_vs_pandas.png")
    fig.savefig(ruta, dpi=120)
    plt.close(fig)
    print(f"  -> {ruta}")


def main():
    titulo("04 - DASHBOARD DE RESULTADOS (sin Ray; solo lectura y graficas)")
    os.makedirs(DIR_GRAFICAS, exist_ok=True)
    entidades = cargar_entidades()
    municipios, mun_compuesta = cargar_municipios()
    df = pd.read_parquet(PARQUET)  # lectura local con pandas (Parquet eficiente)
    for col in ["id_entidad", "id_municipio"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    print(f"Registros leidos: {len(df):,}")

    analisis = leer_json("resultados_analisis.json")
    metricas = leer_json("metricas_modelo.json")
    bench_pre = leer_json("benchmark_preproceso.json")

    titulo("Generando graficas")
    if analisis:
        dashboard_principal(analisis, df, entidades)
        grafica_top_fatalidad(analisis, entidades)
    grafica_top_municipios(df, municipios, mun_compuesta, entidades)
    grafica_tendencia_anual(df)
    grafica_heatmap_hora(df)
    if metricas:
        grafica_metricas_modelo(metricas, entidades)
        grafica_matriz_confusion(metricas)
        grafica_importancia(metricas)
    grafica_rendimiento(bench_pre, analisis)

    print(f"\nGraficas en {DIR_GRAFICAS}")


if __name__ == "__main__":
    main()
