"""
06_reporte.py
=============
Genera un reporte HTML autocontenido (data/reporte.html) que junta los KPIs y TODAS las
graficas del proyecto en un solo documento. Las imagenes se incrustan en base64, asi que
el HTML se puede abrir o compartir solo (no depende de la carpeta graficas).

Sin Ray; solo lee los JSON y los PNG ya generados (01-05). Abre con:  open data/reporte.html
"""

import os
import glob
import json
import base64
from datetime import datetime

RUTA_LOCAL = os.environ.get("ATUS_DATA_DIR", "./data")
DIR_GRAFICAS = os.path.join(RUTA_LOCAL, "graficas")
SALIDA = os.path.join(RUTA_LOCAL, "reporte.html")

# Titulos legibles por nombre de archivo de grafica.
TITULOS = {
    "analisis_panel_general": "Panel general (top estados, hora, causas, gravedad)",
    "analisis_top_fatalidad": "Top 10 estados por tasa de fatalidad",
    "analisis_top_municipios": "Top 10 municipios con mas accidentes",
    "analisis_tendencia_anual": "Tendencia anual por clasificacion",
    "analisis_heatmap_hora": "Mapa de calor: hora vs dia/mes",
    "analisis_mapa_estados": "Mapa coropletico por estado",
    "modelo_desempeno_por_estado": "Desempeno del modelo por estado",
    "modelo_matriz_confusion": "Matriz de confusion global",
    "modelo_importancia_variables": "Importancia de variables",
    "rendimiento_ray_vs_pandas": "Rendimiento: Ray vs Pandas",
}


def _leer_json(nombre):
    ruta = os.path.join(RUTA_LOCAL, nombre)
    if not os.path.isfile(ruta):
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def _img_base64(ruta):
    with open(ruta, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _kpis(analisis, metricas, bench):
    filas = []
    if bench:
        filas.append(("Registros procesados", f"{bench['registros']:,}"))
        filas.append(("Speedup preproceso (Ray vs Pandas)", f"{bench['speedup']:.2f}x"))
    if analisis:
        filas.append(("Estados analizados", analisis["meta"]["estados"]))
        if "benchmark" in analisis:
            filas.append(("Speedup analisis (Ray vs Pandas)",
                          f"{analisis['benchmark']['speedup']:.2f}x"))
    if metricas:
        filas.append(("Modelos entrenados (uno por estado)", metricas.get("n_modelos", "-")))
        nac = metricas.get("modelo_nacional", {})
        if "f1" in nac:
            filas.append(("F1 modelo nacional", f"{nac['f1']:.3f}"))
            filas.append(("Accuracy modelo nacional", f"{nac['accuracy']:.3f}"))
    return filas


def main():
    analisis = _leer_json("resultados_analisis.json")
    metricas = _leer_json("metricas_modelo.json")
    bench = _leer_json("benchmark_preproceso.json")

    kpis = _kpis(analisis, metricas, bench)
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-val">{v}</div>'
        f'<div class="kpi-lbl">{k}</div></div>'
        for k, v in kpis
    )

    secciones = {"analisis": [], "modelo": [], "rendimiento": []}
    for ruta in sorted(glob.glob(os.path.join(DIR_GRAFICAS, "*.png"))):
        base = os.path.splitext(os.path.basename(ruta))[0]
        titulo = TITULOS.get(base, base)
        grupo = base.split("_")[0]
        grupo = grupo if grupo in secciones else "analisis"
        b64 = _img_base64(ruta)
        secciones[grupo].append(
            f'<figure><figcaption>{titulo}</figcaption>'
            f'<img src="data:image/png;base64,{b64}"></figure>'
        )

    nombres_seccion = {
        "analisis": "Analisis distribuido (Ray, fase 02)",
        "modelo": "Modelo de Machine Learning (fase 03)",
        "rendimiento": "Rendimiento del computo distribuido",
    }
    cuerpo = ""
    for grupo in ["rendimiento", "analisis", "modelo"]:
        if secciones[grupo]:
            cuerpo += f"<h2>{nombres_seccion[grupo]}</h2>\n" + "\n".join(secciones[grupo])

    html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Reporte - Analisis distribuido de siniestros viales (ATUS-INEGI)</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0;
          background: #f4f6f8; color: #1c2833; }}
  header {{ background: #1c2833; color: #fff; padding: 28px 40px; }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; }}
  header p {{ margin: 0; color: #aeb6bf; }}
  main {{ max-width: 1100px; margin: 0 auto; padding: 24px 40px 60px; }}
  .kpis {{ display: flex; flex-wrap: wrap; gap: 16px; margin: 24px 0; }}
  .kpi {{ background: #fff; border-radius: 10px; padding: 18px 22px; flex: 1 1 180px;
          box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  .kpi-val {{ font-size: 26px; font-weight: 700; color: #117a65; }}
  .kpi-lbl {{ font-size: 13px; color: #5d6d7e; margin-top: 4px; }}
  h2 {{ border-bottom: 2px solid #117a65; padding-bottom: 6px; margin-top: 40px; }}
  figure {{ background: #fff; border-radius: 10px; padding: 14px; margin: 18px 0;
            box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  figcaption {{ font-weight: 600; margin-bottom: 8px; }}
  img {{ width: 100%; height: auto; border-radius: 6px; }}
</style></head>
<body>
<header>
  <h1>Analisis distribuido de siniestros viales en Mexico</h1>
  <p>Datos abiertos ATUS-INEGI &middot; Python + Ray + Docker &middot;
     generado {datetime.now():%Y-%m-%d %H:%M}</p>
</header>
<main>
  <div class="kpis">{kpi_html}</div>
  {cuerpo}
</main>
</body></html>"""

    with open(SALIDA, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Reporte guardado en {SALIDA}")
    print("Abrelo con:  open data/reporte.html")


if __name__ == "__main__":
    main()
