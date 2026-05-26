"""
01_preprocesamiento.py
======================
Limpia y normaliza los CSV anuales de ATUS (INEGI) y los escribe como Parquet.

POR QUE ES DISTRIBUIDO:
  - ray.data.read_csv reparte la lectura de los CSV entre los nodos del cluster.
  - map_batches aplica la normalizacion en PARALELO sobre bloques del dataset,
    cada bloque procesado por un worker distinto (head o workers).
  - El Parquet de salida se escribe en /data, montado en los 3 contenedores.

Decisiones tecnicas:
  - Encoding latin1: se pasa via pyarrow ReadOptions(encoding="latin1").
  - Los nombres de columnas de heridos/muertos cambian entre anios -> se detectan
    dinamicamente (cualquier columna que contenga 'muerto'/'herido').
  - 'es_grave' = 1 si hubo al menos un muerto o herido en el siniestro.
  - Se EVITA el anti-patron de hacer .count() por archivo dentro de un loop:
    se construye un solo pipeline perezoso, se materializa UNA vez y luego se cuenta.

Incluye benchmark: Pandas secuencial vs Ray Data (tiempos + speedup).
"""

import os
import re
import glob
import json
import time
import shutil

import pandas as pd
import ray
from pyarrow import csv as pacsv

DIRECCION_RAY = "ray://localhost:10001"
RUTA_CLUSTER = "/data"                                  # vista por los nodos Ray
RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")  # misma carpeta vista por el Mac

SALIDA_PARQUET_CLUSTER = f"{RUTA_CLUSTER}/atus_limpio_parquet"
SALIDA_PARQUET_LOCAL = os.path.join(RUTA_LOCAL, "atus_limpio_parquet")
SALIDA_BENCH = os.path.join(RUTA_LOCAL, "benchmark_preproceso.json")

# Columnas que queremos conservar (nombres canonicos) y sus posibles alias por anio.
CANONICAS = ["id_entidad", "id_municipio", "id_hora", "id_mes", "causaacc", "tipaccid"]
ALIAS = {
    "id_entidad":   ["id_entidad", "entidad", "cve_ent"],
    "id_municipio": ["id_municipio", "municipio", "cve_mun"],
    "id_hora":      ["id_hora", "hora"],
    "id_mes":       ["id_mes", "mes"],
    "causaacc":     ["causaacc", "causa_acc", "causa"],
    "tipaccid":     ["tipaccid", "tipo_accid", "tipoaccid", "tipacc"],
}


def titulo(texto):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


def descubrir_archivos():
    """Encuentra atus_anual_AAAA.csv en ./data y devuelve (anio, ruta_cluster, ruta_local)."""
    patrones = sorted(glob.glob(os.path.join(RUTA_LOCAL, "atus_anual_*.csv")))
    archivos = []
    for ruta_local in patrones:
        m = re.search(r"atus_anual_(\d{4})\.csv$", os.path.basename(ruta_local))
        if not m:
            continue
        anio = int(m.group(1))
        ruta_cluster = f"{RUTA_CLUSTER}/{os.path.basename(ruta_local)}"
        archivos.append((anio, ruta_cluster, ruta_local))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron CSV 'atus_anual_*.csv' en {RUTA_LOCAL}. "
            "Descarga los datos del INEGI a esa carpeta."
        )
    return archivos


def construir_config(columnas):
    """A partir de los nombres de columna de un anio, arma el mapeo a canonicas
    y detecta las columnas de muertos/heridos (que varian de nombre entre anios)."""
    base_rename = {}
    for canon, posibles in ALIAS.items():
        posibles_lower = [p.lower() for p in posibles]
        encontrado = next((c for c in columnas if c.lower() in posibles_lower), None)
        if encontrado:
            base_rename[encontrado] = canon
    muertos = [c for c in columnas if "muerto" in c.lower()]
    heridos = [c for c in columnas if "herido" in c.lower()]
    return base_rename, muertos, heridos


def normalizar_lote(df, base_rename, muertos, heridos, anio):
    """Funcion de transformacion. Se ejecuta:
       - en PARALELO via ray.data.map_batches (un lote por worker), y
       - de forma secuencial en el benchmark de Pandas.
    Produce siempre el MISMO esquema de salida (columnas canonicas + es_grave + anio)."""
    salida = pd.DataFrame()
    for actual, canon in base_rename.items():
        salida[canon] = df[actual]

    total_muertos = pd.Series(0, index=df.index)
    for c in muertos:
        total_muertos = total_muertos + pd.to_numeric(df[c], errors="coerce").fillna(0)
    total_heridos = pd.Series(0, index=df.index)
    for c in heridos:
        total_heridos = total_heridos + pd.to_numeric(df[c], errors="coerce").fillna(0)

    salida["es_grave"] = ((total_muertos + total_heridos) > 0).astype(int)
    salida["anio"] = anio

    # Garantiza esquema homogeneo aunque a un anio le falte alguna columna.
    for canon in CANONICAS:
        if canon not in salida.columns:
            salida[canon] = pd.NA
    return salida[CANONICAS + ["es_grave", "anio"]]


def procesar_con_ray(archivos):
    """Construye un pipeline Ray Data perezoso (lectura + normalizacion por anio),
    une todos los anios y materializa UNA sola vez."""
    datasets = []
    for anio, ruta_cluster, ruta_local in archivos:
        columnas = list(pd.read_csv(ruta_local, nrows=0, encoding="latin1").columns)
        base_rename, muertos, heridos = construir_config(columnas)
        print(f"  {anio}: {len(columnas)} cols | muertos={len(muertos)} heridos={len(heridos)} "
              f"| base={list(base_rename.values())}")

        ds = ray.data.read_csv(
            ruta_cluster,
            read_options=pacsv.ReadOptions(encoding="latin1"),  # clave para latin1
        )
        ds = ds.map_batches(
            normalizar_lote,
            fn_kwargs=dict(base_rename=base_rename, muertos=muertos,
                           heridos=heridos, anio=anio),
            batch_format="pandas",
        )
        datasets.append(ds)

    ds_final = datasets[0] if len(datasets) == 1 else datasets[0].union(*datasets[1:])
    return ds_final.materialize()  # ejecuta el pipeline distribuido una unica vez


def procesar_con_pandas(archivos):
    """Version secuencial de referencia (todo en el Mac, un archivo a la vez)."""
    partes = []
    for anio, _ruta_cluster, ruta_local in archivos:
        df = pd.read_csv(ruta_local, encoding="latin1", low_memory=False)
        base_rename, muertos, heridos = construir_config(list(df.columns))
        partes.append(normalizar_lote(df, base_rename, muertos, heridos, anio))
    return pd.concat(partes, ignore_index=True)


def main():
    titulo("01 - PREPROCESAMIENTO DISTRIBUIDO (ATUS-INEGI)")
    ray.init(address=DIRECCION_RAY)
    try:
        print(f"Nodos en el cluster: {len(ray.nodes())} | "
              f"CPUs: {ray.cluster_resources().get('CPU')}")
        archivos = descubrir_archivos()
        print(f"Archivos detectados: {[a for a, _, _ in archivos]}")

        # ---------- Ray Data (distribuido) ----------
        titulo("Ejecutando pipeline con Ray Data (distribuido)")
        t0 = time.perf_counter()
        ds = procesar_con_ray(archivos)
        n_ray = ds.count()  # una sola llamada, sobre el dataset ya materializado
        if os.path.isdir(SALIDA_PARQUET_LOCAL):
            shutil.rmtree(SALIDA_PARQUET_LOCAL)  # limpia salida previa (misma carpeta)
        ds.write_parquet(SALIDA_PARQUET_CLUSTER)
        t_ray = time.perf_counter() - t0
        print(f"Ray Data: {n_ray:,} registros en {t_ray:.2f}s")
        print(f"Parquet escrito en {SALIDA_PARQUET_CLUSTER} (= {SALIDA_PARQUET_LOCAL} en tu Mac)")

        # ---------- Pandas (secuencial) ----------
        titulo("Ejecutando version secuencial con Pandas (referencia)")
        t0 = time.perf_counter()
        df_pd = procesar_con_pandas(archivos)
        n_pd = len(df_pd)
        t_pandas = time.perf_counter() - t0
        print(f"Pandas: {n_pd:,} registros en {t_pandas:.2f}s")

        # ---------- Benchmark ----------
        speedup = t_pandas / t_ray if t_ray > 0 else float("nan")
        titulo("BENCHMARK PREPROCESAMIENTO")
        print(f"{'Metodo':<22}{'Tiempo (s)':>14}{'Registros':>16}")
        print("-" * 52)
        print(f"{'Pandas secuencial':<22}{t_pandas:>14.2f}{n_pd:>16,}")
        print(f"{'Ray Data distribuido':<22}{t_ray:>14.2f}{n_ray:>16,}")
        print("-" * 52)
        print(f"Speedup (Pandas / Ray): {speedup:.2f}x")

        bench = {
            "etapa": "preproceso",
            "t_pandas": round(t_pandas, 3),
            "t_ray": round(t_ray, 3),
            "speedup": round(speedup, 3),
            "registros": int(n_ray),
        }
        with open(SALIDA_BENCH, "w", encoding="utf-8") as f:
            json.dump(bench, f, ensure_ascii=False, indent=2)
        print(f"Benchmark guardado en {SALIDA_BENCH}")
    finally:
        ray.shutdown()
        print("\nConexion al cluster cerrada.")


if __name__ == "__main__":
    main()
