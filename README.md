# Análisis distribuido de siniestros viales en México (ATUS-INEGI) con Ray + Docker

Proyecto final de **Cómputo Paralelo y Distribuido**. Procesa y analiza millones de
registros de accidentes de tránsito (datos abiertos del INEGI, dataset **ATUS**)
repartiendo el trabajo en un **cluster Ray multi-nodo** sobre Docker, y genera
estadísticas, un modelo de Machine Learning y un dashboard de resultados.

---

## Arquitectura

```
                 TU MAC (driver)
   ┌───────────────────────────────────────────────┐
   │  ./run.sh 01,02   →  docker exec → corre en el  │
   │                      HEAD (ray.init("auto"))    │
   │  python 03,04,05,06 → corren local (sin Ray)    │
   └───────────────────────┬───────────────────────┘
                           │  red Docker  172.28.0.0/24
   ┌───────────────────────┴───────────────────────┐
   │                CLUSTER RAY (Docker)             │
   │  ┌───────────────┐ ┌───────────────┐ ┌───────┐ │
   │  │   ray-head    │ │ ray-worker-1  │ │worker-2│ │
   │  │ .10  GCS+raylet│ │ .11  raylet   │ │.12     │ │
   │  │ dashboard 8265 │ │ 2 CPU         │ │2 CPU   │ │
   │  │ 2 CPU         │ │               │ │        │ │
   │  └───────────────┘ └───────────────┘ └───────┘ │
   └─────────────────────────────────────────────────┘
                           │
                  volumen  ./data  ⇄  /data
```

- **3 contenedores = 3 nodos Ray reales** (raylet + object store + namespace de red
  propios). IPs estáticas para que el registro entre nodos sea determinístico.
- **Imagen nativa arm64** (Apple Silicon) construida desde el `Dockerfile`, con
  `pydantic<2` y las dependencias preinstaladas.

---

## ¿Dónde se usa Ray (lo distribuido)?

| Fase | Script | Ray | Cómo se distribuye |
|---|---|---|---|
| 1. Preprocesamiento | `01_preprocesamiento.py` | **Sí** | `ray.data.read_csv` + `map_batches`: lectura y limpieza repartidas entre nodos |
| 2. Análisis | `02_analisis_distribuido.py` | **Sí** | `@ray.remote`: **una tarea por estado** (32 en paralelo) + bootstrap |
| 3. Modelo ML | `03_modelo_ml.py` | No | scikit-learn (un RandomForest por estado) |
| 4. Dashboard | `04_dashboard.py` | No | pandas + seaborn (solo visualización) |
| 5. Mapa | `05_mapa.py` | No | geopandas (opcional) |
| 6. Reporte | `06_reporte.py` | No | HTML autocontenido |

El cómputo **distribuido** vive en las fases 1 y 2; las demás son procesamiento y
presentación. `verificar_cluster.py` muestra los 3 nodos como prueba de multi-nodo.

---

## Requisitos

1. **Docker Desktop** corriendo (con Rosetta activado en Apple Silicon).
2. **Python 3.11** + [uv](https://docs.astral.sh/uv/) en el Mac.
3. Datos en `./data/`:
   - `atus_anual_1997.csv` … `atus_anual_2024.csv` (utf-8). Por defecto solo se
     procesan **2017-2024** (8 años) para entrar en memoria; ver `ATUS_ANIO_MIN`.
   - `data/catalogos/tc_entidad.csv` y `tc_municipio.csv` (nombres de estados/municipios).
   - *(Opcional, mapa)* `data/mexico_estados.geojson`.

---

## Cómo correr

```bash
# 0) Construir la imagen del cluster (primera vez, ~3-5 min)
docker compose build

# 1) Levantar el cluster (3 nodos)
docker compose up -d
docker exec ray-head ray status        # debe mostrar 3 nodos / 6.0 CPU
#   Dashboard de Ray: http://localhost:8265

# 2) Dependencias del driver en el Mac
uv sync
source .venv/bin/activate

# 3) Fases DISTRIBUIDAS (corren en el cluster via ./run.sh)
./run.sh verificar_cluster.py          # 3 hostnames distintos
./run.sh 01_preprocesamiento.py        # CSV -> Parquet + benchmark Ray vs Pandas
./run.sh 02_analisis_distribuido.py    # @ray.remote por estado + bootstrap

# 4) Fases LOCALES (sin Ray, en el Mac)
python 03_modelo_ml.py                 # RandomForest por estado + matriz confusión
python 04_dashboard.py                 # gráficas en data/graficas/
python 05_mapa.py                      # mapa (si tienes geopandas + geojson)
python 06_reporte.py                   # data/reporte.html con todo

# 5) Ver resultados
open http://localhost:8265             # cluster Ray en vivo
open data/reporte.html                 # reporte final

# 6) Apagar
docker compose down
```

**Procesar los 28 años** (necesita más RAM en Docker):
`ATUS_ANIO_MIN=1997 ./run.sh 01_preprocesamiento.py`

---

## Salidas (en `./data/`)

- `atus_limpio_parquet/` — datos limpios (lo crea 01).
- `benchmark_preproceso.json`, `resultados_analisis.json`, `metricas_modelo.json`.
- `graficas/` — `analisis_*` (fase 2), `modelo_*` (fase 3), `rendimiento_ray_vs_pandas.png`.
- `reporte.html` — reporte autocontenido con KPIs + todas las gráficas.

---

## Esquema del Parquet limpio

| Columna | Origen |
|---|---|
| `id_entidad`, `id_municipio`, `id_hora`, `id_mes` | base ATUS |
| `causaacc` (de `CAUSAACCI`), `tipaccid`, `diasemana` | base ATUS |
| `clasacc` | `CLASACC` (`Fatal`/`No fatal`/`Sólo daños`/`Certificado cero`) |
| `total_heridos`, `total_muertos` | suma de las 6+6 columnas de víctimas |
| `es_grave` | 1 si `CLASACC` ∈ {Fatal, No fatal}; 0 si `Sólo daños`; fallback víctimas>0 |
| `anio` | columna `ANIO` |

---

## Rúbrica: dónde se responde cada pregunta

| Pregunta | Dónde |
|---|---|
| ¿Qué estados concentran más accidentes? | 02 → `analisis_panel_general.png`, mapa |
| ¿Qué municipios? | 02/04 → `analisis_top_municipios.png` |
| ¿En qué horarios? | 04 → `analisis_heatmap_hora.png`, panel general |
| ¿Qué causas? | 04 → panel general (top 5 causas) |
| ¿Qué meses / tendencia? | 04 → `analisis_tendencia_anual.png` |
| ¿Dónde hay más víctimas / gravedad? | 02 → `pct_fatal`, índice de gravedad; mapa |
| ¿Ray vs Pandas? | 01 y 02 → `rendimiento_ray_vs_pandas.png` |
| ¿Es distribuido (multi-nodo)? | `verificar_cluster.py` (`ray.nodes()` = 3) |

---

## Troubleshooting (problemas reales que resolvimos)

| Síntoma | Causa / solución |
|---|---|
| Head raylet muere, cluster baja a 2 nodos | `pydantic 2.x` rompe el dashboard_agent de Ray 2.9. El `Dockerfile` fija `pydantic<2`. Verifica: `docker run --rm proyecto-ray:local pip show pydantic`. |
| `This node has an IP address of X, but Ray expects...` | IPs no determinísticas. Resuelto con **IPs estáticas** + `--node-ip-address` en `docker-compose.yml`. |
| `OutOfMemoryError` al leer/escribir | Es page-cache reclamable, no RAM real. `RAY_memory_monitor_refresh_ms=0` (ya puesto) evita que Ray mate tareas. Alternativa: menos años (`ATUS_ANIO_MIN`) o más RAM a Docker. |
| Workers mueren entrenando (SIGKILL) | No pasar el DataFrame completo a cada tarea; en 02 cada `@ray.remote` recibe solo la rebanada de su estado. |
| `CSV parse error: Expected N columns, got N+1` | Años viejos traen coma final. 01 detecta la columna extra y la ignora. |
| Mojibake en acentos | Los CSV ATUS son **utf-8** (no latin1). |
| Emulación lenta en Apple Silicon | Imagen **nativa arm64** (tag `-aarch64` en el `Dockerfile`), sin `platform`. |

---

## Archivos

```
Dockerfile                  Imagen arm64 + deps + pydantic<2
docker-compose.yml          Cluster: head + 2 workers, IPs estáticas
run.sh                      Ejecuta un script dentro del head
pyproject.toml / uv.lock    Entorno del driver (uv)
verificar_cluster.py        Prueba multi-nodo (ray.nodes())
01_preprocesamiento.py      CSV -> Parquet (Ray Data) + benchmark
02_analisis_distribuido.py  Estadística por estado (@ray.remote) + bootstrap
03_modelo_ml.py             RandomForest por estado (scikit-learn)
04_dashboard.py             Gráficas (pandas + seaborn)
05_mapa.py                  Mapa coroplético (geopandas, opcional)
06_reporte.py               Reporte HTML autocontenido
data/                       CSVs, parquet, catálogos, gráficas, reporte
```
