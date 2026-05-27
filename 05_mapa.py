"""
05_mapa.py
==========
Mapa coropletico de Mexico por estado (OPCIONAL, sin Ray; solo visualizacion).
Pinta cada entidad por numero de accidentes y por % de accidentes graves.

Requisitos:
  - geopandas:  uv add geopandas   (ya en pyproject)
  - GeoJSON de entidades en ./data/mexico_estados.geojson. Si no lo tienes, bajalo con:
      curl -sL -o data/mexico_estados.geojson \\
        https://raw.githubusercontent.com/angelnmara/geojson/master/mexicoHigh.json
    (usa el codigo ISO 'MX-XXX' en la propiedad 'id'; aqui mapeamos clave INEGI -> ISO).

Si falta geopandas o el GeoJSON, avisa y termina sin romper nada.
Lee ./data/resultados_analisis.json (lo genera 02) y guarda la imagen en data/graficas/.
"""

import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")
GEOJSON = os.path.join(RUTA_LOCAL, "mexico_estados.geojson")
RESULTADOS = os.path.join(RUTA_LOCAL, "resultados_analisis.json")
DIR_GRAFICAS = os.path.join(RUTA_LOCAL, "graficas")
SALIDA = os.path.join(DIR_GRAFICAS, "analisis_mapa_estados.png")

# Clave INEGI (1-32) -> codigo ISO 3166-2 que usa el GeoJSON en su propiedad 'id'.
INEGI_A_ISO = {
    1: "MX-AGU", 2: "MX-BCN", 3: "MX-BCS", 4: "MX-CAM", 5: "MX-COA", 6: "MX-COL",
    7: "MX-CHP", 8: "MX-CHH", 9: "MX-CMX", 10: "MX-DUR", 11: "MX-GUA", 12: "MX-GRO",
    13: "MX-HID", 14: "MX-JAL", 15: "MX-MEX", 16: "MX-MIC", 17: "MX-MOR", 18: "MX-NAY",
    19: "MX-NLE", 20: "MX-OAX", 21: "MX-PUE", 22: "MX-QUE", 23: "MX-ROO", 24: "MX-SLP",
    25: "MX-SIN", 26: "MX-SON", 27: "MX-TAB", 28: "MX-TAM", 29: "MX-TLA", 30: "MX-VER",
    31: "MX-YUC", 32: "MX-ZAC",
}


def main():
    try:
        import geopandas as gpd
    except ImportError:
        print("[mapa] Falta geopandas. Instala:  uv sync   (ya esta en pyproject)")
        return
    if not os.path.isfile(GEOJSON):
        print(f"[mapa] No encuentro {GEOJSON}. Bajalo con el curl del encabezado de este archivo.")
        return
    if not os.path.isfile(RESULTADOS):
        print(f"[mapa] No encuentro {RESULTADOS}. Corre primero 02_analisis_distribuido.py.")
        return

    with open(RESULTADOS, encoding="utf-8") as f:
        por_estado = json.load(f)["por_estado"]
    # Valores indexados por codigo ISO (para unir con la propiedad 'id' del GeoJSON).
    total_iso, pct_iso = {}, {}
    for clave, datos in por_estado.items():
        iso = INEGI_A_ISO.get(int(clave))
        if iso:
            total_iso[iso] = datos["total_accidentes"]
            pct_iso[iso] = datos["porcentaje_graves"]

    gdf = gpd.read_file(GEOJSON)
    if "id" not in gdf.columns:
        print("[mapa] El GeoJSON no trae la columna 'id'. Columnas:", list(gdf.columns))
        return
    gdf["accidentes"] = gdf["id"].map(total_iso)
    gdf["pct_graves"] = gdf["id"].map(pct_iso)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    gdf.plot(column="accidentes", cmap="OrRd", legend=True, ax=axes[0],
             edgecolor="gray", linewidth=0.4, missing_kwds={"color": "lightgray"})
    axes[0].set_title("Accidentes por estado (2018-2024)", fontsize=14)
    axes[0].axis("off")
    gdf.plot(column="pct_graves", cmap="Reds", legend=True, ax=axes[1],
             edgecolor="gray", linewidth=0.4, missing_kwds={"color": "lightgray"})
    axes[1].set_title("% de accidentes graves por estado", fontsize=14)
    axes[1].axis("off")
    fig.suptitle("Siniestralidad vial por entidad federativa (ATUS-INEGI)",
                 fontsize=16, fontweight="bold")

    os.makedirs(DIR_GRAFICAS, exist_ok=True)
    fig.savefig(SALIDA, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[mapa] Guardado en {SALIDA}")


if __name__ == "__main__":
    main()
