# Análisis distribuido de siniestros viales en México (ATUS-INEGI) con Ray + Docker

Proyecto final de **Cómputo Paralelo y Distribuido**. Analiza el dataset abierto
**ATUS** (Accidentes de Tránsito en Zonas Urbanas y Suburbanas) del INEGI usando un
**cluster Ray multi-nodo** levantado con Docker: 1 *head* + 2 *workers* = **3 nodos
independientes**. Los *driver scripts* corren en tu Mac y se conectan al cluster por
Ray Client (`ray://localhost:10001`).

---

## Arquitectura

```
                 TU MAC (driver)
        python 01..04 / verificar_cluster.py
                      │
                      │  ray.init("ray://localhost:10001")
                      ▼
   ┌─────────────────────────────────────────────────────┐
   │                  CLUSTER RAY (Docker)                 │
   │                                                       │
   │   ┌─────────────┐   ┌──────────────┐  ┌────────────┐ │
   │   │  ray-head   │   │ ray-worker-1 │  │ray-worker-2│ │
   │   │  raylet     │   │  raylet      │  │  raylet    │ │
   │   │  GCS :6379  │   │  object store│  │ object store│ │
   │   │  dash :8265 │   │  2 CPUs      │  │  2 CPUs    │ │
   │   │  client     │   │              │  │            │ │
   │   │  :10001     │   │              │  │            │ │
   │   │  2 CPUs     │   │              │  │            │ │
   │   └──────┬──────┘   └──────┬───────┘  └─────┬──────┘ │
   │          └─────────────────┴────────────────┘        │
   │              red interna de Docker compose            │
   └─────────────────────────────────────────────────────┘
                      │
              volumen ./data  ⇄  /data  (montado en los 3 nodos)
```

Cada contenedor es un **nodo Ray real**: su propio `raylet`, su propio *object store*
(memoria compartida en `/dev/shm`) y su propio *network namespace*. El *scheduler* de
Ray reparte tareas (`@ray.remote`) y bloques de datos (`ray.data`) entre los 3 nodos.

---

## Requisitos previos

1. **Docker Desktop** instalado y corriendo.
   - Asignar memoria suficiente: *Settings → Resources → Memory ≥ 8 GB* (recomendado).
   - En **Apple Silicon (M1/M2/M3)**: habilitar *Use Rosetta for x86/amd64 emulation*
     (*Settings → General*). La imagen de Ray es amd64 y se emula.
2. **Python 3.11** en el Mac (para empatar con la imagen `rayproject/ray:2.9.0-py311`).
3. Datos del INEGI descargados en `./data/`:
   - `atus_anual_2018.csv` … `atus_anual_2024.csv` (encoding latin1).
   - Fuente: catálogo de datos abiertos del INEGI (dataset ATUS).
   - *(Opcional)* `catalogo_entidades.csv` para nombres de estados; si no está, se usa
     el catálogo INEGI embebido (claves 1–32).

---

## Cómo correr (paso a paso)

```bash
# 1) Entorno del driver (en tu Mac)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2) Levantar el cluster Ray (3 nodos)
docker compose up -d
docker compose ps                 # los 3 servicios deben estar "Up"/"healthy"
#   Dashboard:  http://localhost:8265

# 3) Verificar que es multi-nodo (mostrar al profe)
python verificar_cluster.py       # debe listar 3 hostnames distintos

# 4) Pipeline completo (en orden)
python 01_preprocesamiento.py     # CSV -> Parquet limpio + benchmark
python 02_analisis_distribuido.py # estadística por estado + bootstrap
python 03_modelo_ml.py            # RandomForest por estado + Ray Tune
python 04_dashboard.py            # gráficas en ./data/graficas/

# 5) Apagar el cluster al terminar
docker compose down
```

Salidas (en `./data/`, que es el mismo `/data` de los contenedores):
`atus_limpio_parquet/`, `resultados_analisis.json`, `metricas_modelo.json`,
`benchmark_preproceso.json`, `graficas/*.png`.

---

## ¿Por qué esto es distribuido (y no solo paralelo)?

| Característica | Paralelo (1 máquina) | **Este proyecto (distribuido)** |
|---|---|---|
| Procesos | Hilos/procesos en un SO | **3 contenedores = 3 nodos** |
| Memoria | Un solo espacio | **Object store por nodo**, compartido vía red |
| Scheduler | Local | **GCS del head** coordina los 3 nodos |
| Red | N/A | Cada nodo con su **network namespace** |
| Evidencia | — | `ray.nodes()` muestra **3 hostnames** |

- `ray.data.read_csv` / `read_parquet`: la **lectura se reparte** entre nodos.
- `map_batches`: cada **bloque** se normaliza en un nodo distinto.
- `@ray.remote` (análisis y ML): **una tarea por estado**, distribuidas por el scheduler.
- `ray.put`: el DataFrame vive **una vez** en el object store y se comparte *zero-copy*.
- **Ray Tune**: cada *trial* de hiperparámetros es un trabajo paralelo en el cluster.

Demostración en vivo: `python verificar_cluster.py` → 3 hostnames
(`ray-head`, `ray-worker-1`, `ray-worker-2`) + recursos agregados del cluster.

---

## Rúbrica: dónde se responde cada pregunta

| Pregunta de la rúbrica | Dónde se responde |
|---|---|
| ¿El cómputo es distribuido (multi-nodo)? | `docker-compose.yml` (3 nodos) + `verificar_cluster.py` (`ray.nodes()`) |
| Limpieza/normalización a escala | `01_preprocesamiento.py` (`ray.data`, `map_batches`, latin1) |
| Manejo de columnas que cambian entre años | `01_preprocesamiento.py` → `construir_config()` |
| Análisis estadístico paralelo | `02_analisis_distribuido.py` (`@ray.remote` por estado) |
| Intervalos de confianza (bootstrap) | `02_analisis_distribuido.py` → `bootstrap_estado()` |
| Machine Learning distribuido | `03_modelo_ml.py` (RandomForest por estado en paralelo) |
| Optimización de hiperparámetros | `03_modelo_ml.py` → Ray Tune + Optuna |
| Matriz de confusión global | `03_modelo_ml.py` → `matriz_confusion_global()` |
| Comparación secuencial vs distribuido | Benchmarks en 01, 02 y 03 (+ gráfica de speedups) |
| Visualización de resultados | `04_dashboard.py` (`./data/graficas/`) |
| Nombres reales de estados (JOIN catálogo) | `04_dashboard.py` → catálogo INEGI embebido / externo |

---

## Speedups esperados (orientativos)

Dependen de tu hardware, del tamaño de los CSV y de la emulación en Apple Silicon.
Con 3 nodos × 2 CPU = 6 CPUs:

| Etapa | Secuencial | Distribuido | Speedup típico |
|---|---|---|---|
| 01 Preprocesamiento (Pandas vs Ray Data) | 1.0x | — | **2–4x** |
| 02 Análisis por estado | 1.0x | — | **3–6x** |
| 03 ML por estado (32 modelos) | 1.0x | — | **3–6x** |

> Nota honesta: en datasets pequeños el *overhead* de serialización puede hacer que el
> speedup baje o incluso sea <1x. El valor real lo imprime cada script y `04` lo grafica.

---

## Troubleshooting

| Problema | Causa / solución |
|---|---|
| `ray.init` falla por versión | El cliente debe ser **ray==2.9.0** (igual que el cluster). Reinstala `requirements.txt` en un venv Python 3.11. |
| Workers no aparecen / solo 1 nodo | `docker compose ps`; espera a que el head esté `healthy`. Reintenta `docker compose up -d`. |
| `ObjectStoreFullError` / OOM | Sube la memoria de Docker Desktop (≥8 GB) y/o `shm_size` en `docker-compose.yml`. |
| Puerto 8265/10001/6379 ocupado | Libera el puerto o cambia el mapeo `host:contenedor` en `docker-compose.yml`. |
| Imagen lenta en Apple Silicon | Es la emulación amd64. Activa Rosetta; o prueba el tag `-aarch64` si existe para tu versión. |
| `tag -py311 not found` | Cambia la imagen a `rayproject/ray:2.9.0` en `docker-compose.yml`. |
| Error de UTF-8 al leer CSV | Los scripts ya leen en **latin1**; verifica que los archivos sean los originales del INEGI. |
| `ModuleNotFoundError: sklearn` en worker | El paso 03 ya inyecta sklearn/optuna vía `runtime_env`; requiere internet en los contenedores la primera vez. |

---

## Archivos del proyecto

```
docker-compose.yml          Cluster Ray: 1 head + 2 workers
requirements.txt            Dependencias del driver
verificar_cluster.py        Demuestra multi-nodo (ray.nodes())
01_preprocesamiento.py      CSV -> Parquet (ray.data) + benchmark
02_analisis_distribuido.py  Estadística por estado (@ray.remote) + bootstrap
03_modelo_ml.py             RandomForest por estado + Ray Tune
04_dashboard.py             Gráficas finales (seaborn)
data/                       CSV de entrada y todas las salidas (volumen)
```
