"""
02_analisis_distribuido.py
==========================
Analisis estadistico de siniestros viales, UNA TAREA POR ESTADO en paralelo.

POR QUE ES DISTRIBUIDO:
  - El DataFrame limpio se coloca UNA vez en el object store con ray.put() y se
    pasa por referencia a las tareas. OJO: un DataFrame con columnas de texto NO
    se comparte zero-copy; cada worker DESERIALIZA su propia copia al recibirlo.
    Por eso cargar_datos() lo recorta a 8 columnas + dtypes 'category'
    (964 MB -> ~150 MB): con 6 CPUs hay hasta 6 copias vivas a la vez y a 964 MB
    c/u (~5.8 GB) el OOM killer del kernel mata los workers (SYSTEM_ERROR).
  - Cada @ray.remote analiza un estado distinto; el scheduler de Ray reparte
    esas 32 tareas entre head + workers segun CPUs libres.
  - El bootstrap (re-muestreo con reemplazo) tambien se distribuye: una tarea
    por estado del top 10, cada una calcula su intervalo de confianza.

Por cada estado calcula: total de accidentes, % graves, hora pico, causa top,
mes con mas incidencia. Incluye benchmark secuencial (Pandas) vs Ray remote.
"""

import os
import json
import time

import numpy as np
import pandas as pd
import ray

DIRECCION_RAY = "auto"  # driver corre DENTRO del head (./run.sh) y se une al cluster
RUTA_CLUSTER = "/data"
RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")

PARQUET = f"{RUTA_CLUSTER}/atus_limpio_parquet"
SALIDA = os.path.join(RUTA_LOCAL, "resultados_analisis.json")

N_BOOTSTRAP = 400  # muestras bootstrap por estado (300-500 recomendado)

CLASES_LEVES = {"sólo daños", "solo daños", "sólo danos", "solo danos"}


def titulo(texto):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


def _moda(serie):
    """Valor mas frecuente como escalar de Python (o None si vacio)."""
    s = serie.dropna()
    if s.empty:
        return None
    m = s.mode()
    if m.empty:
        return None
    v = m.iloc[0]
    return v.item() if hasattr(v, "item") else v


def analizar_estado(df, estado):
    """Estadisticas de un estado. Funcion pura: se usa tal cual en el modo
    secuencial y, envuelta con ray.remote, en el modo distribuido."""
    sub = df[df["id_entidad"] == estado]
    n = len(sub)
    if n == 0:
        return None
    clas = sub["clasacc"].astype(str).str.strip().str.lower()
    muertos = float(sub["total_muertos"].sum())
    heridos = float(sub["total_heridos"].sum())
    return {
        "estado": int(estado),
        "total_accidentes": int(n),
        "porcentaje_graves": float(sub["es_grave"].mean() * 100),
        "hora_pico": _moda(sub["id_hora"]),
        "causa_top": _moda(sub["causaacc"]),
        "mes_top": _moda(sub["id_mes"]),
        # Metricas basadas en la clasificacion oficial CLASACC.
        "pct_fatal": float((clas == "fatal").mean() * 100),
        "pct_no_fatal": float((clas == "no fatal").mean() * 100),
        "pct_solo_danos": float(clas.isin(CLASES_LEVES).mean() * 100),
        # Indice de gravedad ponderado: muertos pesan mas que heridos.
        "indice_gravedad": float((muertos + 0.3 * heridos) / n),
    }


def bootstrap_estado(df, estado, n_muestras):
    """Intervalo de confianza al 95% de la proporcion de siniestros graves,
    via bootstrap. Se ejecuta como tarea remota -> distribuido."""
    valores = df.loc[df["id_entidad"] == estado, "es_grave"].to_numpy()
    if valores.size == 0:
        return {"estado": int(estado), "media": None, "lo": None, "hi": None}
    medias = np.array([
        np.random.choice(valores, size=valores.size, replace=True).mean()
        for _ in range(n_muestras)
    ])
    return {
        "estado": int(estado),
        "media": float(medias.mean() * 100),
        "lo": float(np.percentile(medias, 2.5) * 100),
        "hi": float(np.percentile(medias, 97.5) * 100),
    }


# Versiones remotas (mismo codigo, ejecutado en el cluster).
analizar_estado_remoto = ray.remote(analizar_estado)
bootstrap_estado_remoto = ray.remote(bootstrap_estado)


def cargar_datos():
    """Lee el Parquet con Ray Data (lectura distribuida) y lo trae al driver."""
    df = ray.data.read_parquet(PARQUET).to_pandas()
    df = df.dropna(subset=["id_entidad"])
    df["id_entidad"] = df["id_entidad"].astype(int)
    for col in ["id_hora", "id_mes", "total_heridos", "total_muertos"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["es_grave"] = pd.to_numeric(df["es_grave"], errors="coerce").fillna(0).astype(int)
    df["clasacc"] = df["clasacc"].astype(str)
    # Recorte a las columnas que usa el analisis + dtypes 'category' para las de
    # texto. El df pasa de ~964 MB a ~150 MB en memoria; como cada tarea recibe
    # una copia propia del df (no es zero-copy con columnas de texto), esto evita
    # que 6 copias simultaneas (~5.8 GB) saturen la VM y disparen el OOM killer.
    cols = ["id_entidad", "clasacc", "causaacc", "id_hora", "id_mes",
            "total_heridos", "total_muertos", "es_grave"]
    df = df[cols].copy()
    for c in ["clasacc", "causaacc"]:
        df[c] = df[c].astype("category")
    return df


def main():
    titulo("02 - ANALISIS DISTRIBUIDO POR ESTADO")
    ray.init(address=DIRECCION_RAY)
    try:
        print(f"Nodos: {len(ray.nodes())} | CPUs: {ray.cluster_resources().get('CPU')}")
        df = cargar_datos()
        estados = sorted(df["id_entidad"].unique().tolist())
        print(f"Registros: {len(df):,} | Estados: {len(estados)}")

        # ---------- Secuencial (referencia) ----------
        titulo("Analisis secuencial (Pandas, un estado tras otro)")
        t0 = time.perf_counter()
        sec = [r for r in (analizar_estado(df, e) for e in estados) if r]
        t_seq = time.perf_counter() - t0
        print(f"Secuencial: {len(sec)} estados en {t_seq:.2f}s")

        # ---------- Distribuido (Ray remote) ----------
        # CADA tarea recibe SOLO la rebanada de su estado (~n/32 filas), no el df entero:
        # asi un worker nunca carga los 3M de registros (evita OOM en nodos chicos).
        titulo("Analisis distribuido (@ray.remote, una tarea por estado)")
        t0 = time.perf_counter()
        futuros = [analizar_estado_remoto.remote(df[df["id_entidad"] == e], e) for e in estados]
        dist = [r for r in ray.get(futuros) if r]
        t_dist = time.perf_counter() - t0
        print(f"Distribuido: {len(dist)} estados en {t_dist:.2f}s")

        speedup = t_seq / t_dist if t_dist > 0 else float("nan")
        print(f"Speedup (secuencial / distribuido): {speedup:.2f}x")

        # ---------- Bootstrap distribuido del top 10 ----------
        titulo(f"Bootstrap distribuido (top 10 estados, {N_BOOTSTRAP} muestras c/u)")
        top10 = sorted(dist, key=lambda r: r["total_accidentes"], reverse=True)[:10]
        estados_top = [r["estado"] for r in top10]
        futuros_bs = [bootstrap_estado_remoto.remote(df[df["id_entidad"] == e], e, N_BOOTSTRAP)
                      for e in estados_top]
        bs = ray.get(futuros_bs)
        bootstrap_top10 = {str(b["estado"]): b for b in bs}
        for b in bs:
            print(f"  Estado {b['estado']:>2}: graves={b['media']:.1f}% "
                  f"IC95%=[{b['lo']:.1f}, {b['hi']:.1f}]")

        # ---------- Guardado ----------
        resultados = {
            "meta": {
                "registros": int(len(df)),
                "estados": len(estados),
                "n_bootstrap": N_BOOTSTRAP,
            },
            "por_estado": {str(r["estado"]): r for r in dist},
            "bootstrap_top10": bootstrap_top10,
            "benchmark": {
                "t_secuencial": round(t_seq, 3),
                "t_distribuido": round(t_dist, 3),
                "speedup": round(speedup, 3),
            },
        }
        with open(SALIDA, "w", encoding="utf-8") as f:
            json.dump(resultados, f, ensure_ascii=False, indent=2)
        print(f"\nResultados guardados en {SALIDA}")
    finally:
        ray.shutdown()
        print("Conexion al cluster cerrada.")


if __name__ == "__main__":
    main()
