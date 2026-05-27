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
  - Encoding utf-8 (verificado contra datos reales): se pasa via
    pyarrow ReadOptions(encoding="utf-8"). latin1 producia mojibake en acentos.
  - Los nombres de columnas de heridos/muertos cambian entre anios -> se detectan
    dinamicamente (cualquier columna que contenga 'muerto'/'herido').
  - Gravedad: fuente principal CLASACC ('Fatal'/'No fatal'/'Sólo daños').
    es_grave = 1 si CLASACC in {Fatal, No fatal}, 0 si 'Sólo daños',
    y si CLASACC es null/desconocido cae a (total_heridos>0 | total_muertos>0).
  - Tambien se conservan total_heridos y total_muertos (suma de las 6+6 columnas).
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

DIRECCION_RAY = "auto"  # driver corre DENTRO del head (./run.sh) y se une al cluster
RUTA_CLUSTER = "/data"                                  # vista por los nodos Ray
RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")  # misma carpeta vista por el Mac

SALIDA_PARQUET_CLUSTER = f"{RUTA_CLUSTER}/atus_limpio_parquet"
SALIDA_PARQUET_LOCAL = os.path.join(RUTA_LOCAL, "atus_limpio_parquet")
SALIDA_BENCH = os.path.join(RUTA_LOCAL, "benchmark_preproceso.json")


def _saltar_fila_invalida(fila):
    """Handler de pyarrow: salta filas sueltas con numero de columnas distinto al
    esperado (filas malformadas aisladas)."""
    return "skip"


def _plan_lectura(ruta_local):
    """Inspecciona el CSV y decide como leerlo.
    Algunos anios viejos de ATUS tienen una COMA FINAL -> las filas de datos traen
    una columna mas que el header. En ese caso se generan nombres '_extra' y se salta
    el header (skip_rows=1) para que pyarrow/pandas parseen TODAS las filas (sin perder
    el anio). Las columnas extra no estan en CANONICAS, asi que se ignoran.
    Devuelve (nombres_header, column_names | None, skip_rows)."""
    nombres = list(pd.read_csv(ruta_local, nrows=0, encoding="utf-8").columns)
    fila = pd.read_csv(ruta_local, skiprows=1, nrows=1, header=None, encoding="utf-8")
    if fila.shape[1] > len(nombres):
        extra = [f"_extra{i}" for i in range(fila.shape[1] - len(nombres))]
        return nombres, nombres + extra, 1
    return nombres, None, 0

# Columnas que queremos conservar (nombres canonicos) y sus posibles alias por anio.
CANONICAS = ["id_entidad", "id_municipio", "id_hora", "id_mes", "causaacc",
             "tipaccid", "diasemana"]
ALIAS = {
    "id_entidad":   ["id_entidad", "entidad", "cve_ent"],
    "id_municipio": ["id_municipio", "municipio", "cve_mun"],
    "id_hora":      ["id_hora", "hora"],
    # En el schema real la columna se llama MES; 'id_mes' queda como fallback.
    "id_mes":       ["mes", "id_mes"],
    # En el schema real 2024 la causa se llama CAUSAACCI; se renombra a 'causaacc'.
    "causaacc":     ["causaacci", "causaacc", "causa_acc", "causa"],
    "tipaccid":     ["tipaccid", "tipo_accid", "tipoaccid", "tipacc"],
    # Dia de la semana (texto: Lunes..Domingo) para el heatmap hora x dia.
    "diasemana":    ["diasemana", "dia_semana"],
}

# Clasificacion oficial de gravedad del INEGI (columna CLASACC).
CLASES_GRAVES = {"fatal", "no fatal"}
CLASES_LEVES = {"sólo daños", "solo daños", "sólo danos", "solo danos"}


def titulo(texto):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


def descubrir_archivos():
    """Encuentra atus_anual_AAAA.csv en ./data y devuelve (anio, ruta_cluster, ruta_local).
    Por defecto procesa 2017-2024 (8 anios): suficiente para el analisis y el modelo
    (que usa 2018+), y entra holgado en memoria. Override: ATUS_ANIO_MIN=1997 para todos."""
    anio_min = int(os.environ.get("ATUS_ANIO_MIN", "2017"))
    patrones = sorted(glob.glob(os.path.join(RUTA_LOCAL, "atus_anual_*.csv")))
    archivos = []
    for ruta_local in patrones:
        m = re.search(r"atus_anual_(\d{4})\.csv$", os.path.basename(ruta_local))
        if not m:
            continue
        anio = int(m.group(1))
        if anio < anio_min:
            continue
        ruta_cluster = f"{RUTA_CLUSTER}/{os.path.basename(ruta_local)}"
        archivos.append((anio, ruta_cluster, ruta_local))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron CSV 'atus_anual_*.csv' en {RUTA_LOCAL} "
            f"(ATUS_ANIO_MIN={anio_min}). Descarga los datos del INEGI a esa carpeta."
        )
    return archivos


def construir_config(columnas):
    """A partir de los nombres de columna de un anio, arma el mapeo a canonicas y
    detecta: columnas de muertos/heridos (varian entre anios), CLASACC y ANIO."""
    # Se respeta el ORDEN de los alias: se toma el primero que exista en el archivo
    # (p.ej. 'mes' antes que 'id_mes'), para no quedarse con una columna equivocada.
    cols_lower = {c.lower(): c for c in columnas}
    base_rename = {}
    for canon, posibles in ALIAS.items():
        for alias in posibles:
            if alias.lower() in cols_lower:
                base_rename[cols_lower[alias.lower()]] = canon
                break
    # 'muert'/'herid' cubren CONDMUERTO..NEMUERTO y CONDHERIDO..NEHERIDO.
    muertos = [c for c in columnas if "muert" in c.lower()]
    heridos = [c for c in columnas if "herid" in c.lower()]
    clasacc_col = next((c for c in columnas if c.lower() == "clasacc"), None)
    anio_col = next((c for c in columnas if c.lower() == "anio"), None)
    return base_rename, muertos, heridos, clasacc_col, anio_col


def normalizar_lote(df, base_rename, muertos, heridos, clasacc_col, anio_col, anio):
    """Funcion de transformacion. Se ejecuta:
       - en PARALELO via ray.data.map_batches (un lote por worker), y
       - de forma secuencial en el benchmark de Pandas.
    Produce siempre el MISMO esquema de salida."""
    salida = pd.DataFrame()
    for actual, canon in base_rename.items():
        salida[canon] = df[actual]

    # Totales de heridos y muertos (6 columnas cada uno en el schema real).
    total_heridos = pd.Series(0, index=df.index, dtype="float64")
    for c in heridos:
        total_heridos = total_heridos + pd.to_numeric(df[c], errors="coerce").fillna(0)
    total_muertos = pd.Series(0, index=df.index, dtype="float64")
    for c in muertos:
        total_muertos = total_muertos + pd.to_numeric(df[c], errors="coerce").fillna(0)
    salida["total_heridos"] = total_heridos.astype(int)
    salida["total_muertos"] = total_muertos.astype(int)

    # CLASACC: clasificacion oficial de gravedad ('Fatal'/'No fatal'/'Sólo daños').
    if clasacc_col is not None:
        clasacc = df[clasacc_col].astype("string").str.strip()
    else:
        clasacc = pd.Series(pd.NA, index=df.index, dtype="string")
    salida["clasacc"] = clasacc

    # es_grave: prioriza CLASACC; si es null/desconocido cae a heridos/muertos.
    clas_lower = clasacc.str.lower()
    es_grave = ((total_heridos > 0) | (total_muertos > 0)).astype(int)   # fallback
    es_grave = es_grave.mask(clas_lower.isin(CLASES_GRAVES), 1)
    es_grave = es_grave.mask(clas_lower.isin(CLASES_LEVES), 0)
    salida["es_grave"] = es_grave.astype(int)

    # anio: de la columna ANIO si existe; si no, del nombre de archivo.
    if anio_col is not None:
        salida["anio"] = (
            pd.to_numeric(df[anio_col], errors="coerce").fillna(anio).astype(int)
        )
    else:
        salida["anio"] = int(anio)

    # Garantiza esquema homogeneo aunque a un anio le falte alguna columna canonica.
    for canon in CANONICAS:
        if canon not in salida.columns:
            salida[canon] = pd.NA
    columnas_finales = CANONICAS + [
        "clasacc", "total_heridos", "total_muertos", "es_grave", "anio"
    ]
    return salida[columnas_finales]


def _columnas_necesarias(base_rename, muertos, heridos, clasacc_col, anio_col):
    """Solo las columnas fuente que realmente usamos. Leer solo estas reduce mucho la
    memoria (ATUS trae ~45 cols de texto; usamos ~20)."""
    cols = list(base_rename.keys()) + list(muertos) + list(heridos)
    if clasacc_col:
        cols.append(clasacc_col)
    if anio_col:
        cols.append(anio_col)
    return list(dict.fromkeys(cols))  # dedup conservando orden


def procesar_con_ray(archivos):
    """Lee, normaliza y ESCRIBE parquet ANIO POR ANIO en SALIDA_PARQUET_CLUSTER.
    NO se usa union() (que en Ray 2.9 materializa todo y satura memoria) ni materialize():
    cada anio se escribe en streaming y libera memoria antes del siguiente.
    El parquet final es el conjunto de archivos de todos los anios en la misma carpeta."""
    total = len(archivos)
    for i, (anio, ruta_cluster, ruta_local) in enumerate(archivos, 1):
        columnas, column_names, skip_rows = _plan_lectura(ruta_local)
        base_rename, muertos, heridos, clasacc_col, anio_col = construir_config(columnas)
        necesarias = _columnas_necesarias(base_rename, muertos, heridos, clasacc_col, anio_col)
        extra = 0 if column_names is None else len(column_names) - len(columnas)

        if column_names is not None:
            read_opts = pacsv.ReadOptions(encoding="utf-8",
                                          column_names=column_names, skip_rows=skip_rows)
        else:
            read_opts = pacsv.ReadOptions(encoding="utf-8")
        ds = ray.data.read_csv(
            ruta_cluster,
            read_options=read_opts,
            # Safety: salta filas sueltas malformadas (conteo de columnas distinto).
            parse_options=pacsv.ParseOptions(invalid_row_handler=_saltar_fila_invalida),
            # Lee SOLO las columnas necesarias -> mucha menos memoria.
            convert_options=pacsv.ConvertOptions(include_columns=necesarias),
        )
        ds = ds.map_batches(
            normalizar_lote,
            fn_kwargs=dict(base_rename=base_rename, muertos=muertos, heridos=heridos,
                           clasacc_col=clasacc_col, anio_col=anio_col, anio=anio),
            batch_format="pandas",
        )
        # Escribe este anio (agrega archivos parquet a la carpeta). Streaming = baja memoria.
        ds.write_parquet(SALIDA_PARQUET_CLUSTER)
        print(f"  [{i}/{total}] {anio}: leo {len(necesarias)} cols (+{extra} extra) | "
              f"muertos={len(muertos)} heridos={len(heridos)} | clasacc={clasacc_col} -> escrito")


def procesar_con_pandas(archivos):
    """Version secuencial de referencia. Procesa archivo por archivo y SOLO acumula el
    conteo (no concatena todo en memoria), para no reventar el head. Devuelve total filas."""
    total = 0
    for anio, _ruta_cluster, ruta_local in archivos:
        columnas, column_names, skip_rows = _plan_lectura(ruta_local)
        base_rename, muertos, heridos, clasacc_col, anio_col = construir_config(columnas)
        necesarias = _columnas_necesarias(base_rename, muertos, heridos, clasacc_col, anio_col)
        if column_names is not None:
            df = pd.read_csv(ruta_local, skiprows=skip_rows, header=None, names=column_names,
                             usecols=necesarias, encoding="utf-8", low_memory=False,
                             on_bad_lines="skip")
        else:
            df = pd.read_csv(ruta_local, encoding="utf-8", usecols=necesarias,
                             low_memory=False, on_bad_lines="skip")
        out = normalizar_lote(df, base_rename, muertos, heridos, clasacc_col, anio_col, anio)
        total += len(out)
        del df, out
    return total


def main():
    titulo("01 - PREPROCESAMIENTO DISTRIBUIDO (ATUS-INEGI)")
    ray.init(address=DIRECCION_RAY)
    try:
        print(f"Nodos en el cluster: {len(ray.nodes())} | "
              f"CPUs: {ray.cluster_resources().get('CPU')}")
        archivos = descubrir_archivos()
        anios = sorted(a for a, _, _ in archivos)
        print(f"Archivos detectados: {len(archivos)} ({anios[0]}-{anios[-1]})")
        print(f"  Anios: {anios}")

        # ---------- Ray Data (distribuido) ----------
        titulo("Ejecutando pipeline con Ray Data (distribuido)")
        if os.path.isdir(SALIDA_PARQUET_LOCAL):
            shutil.rmtree(SALIDA_PARQUET_LOCAL)  # limpia salida previa (misma carpeta)
        t0 = time.perf_counter()
        procesar_con_ray(archivos)               # lee + normaliza + escribe parquet por anio
        t_ray = time.perf_counter() - t0
        # Conteo barato desde metadatos del parquet (no re-materializa todo en memoria).
        n_ray = ray.data.read_parquet(SALIDA_PARQUET_CLUSTER).count()
        print(f"Ray Data: {n_ray:,} registros en {t_ray:.2f}s")
        print(f"TOTAL registros cargados (todos los anios): {n_ray:,}")
        print(f"Parquet escrito en {SALIDA_PARQUET_CLUSTER} (= {SALIDA_PARQUET_LOCAL} en tu Mac)")

        # ---------- Pandas (secuencial) ----------
        titulo("Ejecutando version secuencial con Pandas (referencia)")
        t0 = time.perf_counter()
        n_pd = procesar_con_pandas(archivos)  # devuelve el total de filas (no concatena)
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
