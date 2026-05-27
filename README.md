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
   - `atus_anual_1997.csv` … `atus_anual_2024.csv` (encoding utf-8).
   - Fuente: catálogo de datos abiertos del INEGI (dataset ATUS).
   - *(Opcional pero recomendado)* catálogos del INEGI en `./data/catalogos/`:
     - `tc_entidad.csv` (cols `id_entidad`, `nom_entidad`)
     - `tc_municipio.csv` (cols `id_municipio`, `nom_municipio`; si trae `id_entidad`
       se usa como clave compuesta para desambiguar).
     - Encoding utf-8. Si faltan, los estados usan el catálogo embebido (1–32) y los
       municipios se muestran por ID.

---

## Cómo correr (paso a paso)

El cluster (3 nodos) corre en Docker. El **driver corre en tu Mac** y se conecta al
cluster por **Ray Client** (`ray://127.0.0.1:10001`). El client server (en el head) hace
de proxy, así que el driver no registra un raylet local — esto evita los problemas de
attach de un driver lanzado dentro del contenedor bajo Docker/emulación. Necesitas las
deps del driver en tu Mac (`uv sync` o `requirements.txt`); la imagen custom las trae
preinstaladas para los nodos del cluster.

```bash
# 0) Primera vez: construir la imagen custom del cluster (~3-5 min)
docker compose build

# 1) Levantar el cluster Ray (3 nodos)
docker compose up -d
docker compose ps                 # los 3 servicios deben estar "Up"/"healthy"
docker exec ray-head ray status   # debe mostrar 3 nodos / 6.0 CPU
#   Dashboard:  http://localhost:8265

# 2) Deps del driver EN TU MAC (Python 3.11, ray DEBE ser 2.9.0 = igual al cluster)
uv sync                           # o: pip install -r requirements.txt
python -c "import ray; print(ray.__version__)"   # -> 2.9.0

# 3) Verificar que es multi-nodo (mostrar al profe)
python verificar_cluster.py       # o ./run.sh verificar_cluster.py -> 3 hostnames

# 4) Pipeline completo (en orden), driver en tu Mac via Ray Client
python 01_preprocesamiento.py     # CSV -> Parquet limpio + benchmark
python 02_analisis_distribuido.py # estadística por estado + bootstrap
python 03_modelo_ml.py            # RandomForest por estado + Ray Tune
python 04_dashboard.py            # gráficas en ./data/graficas/

# 5) Apagar el cluster al terminar
docker compose down
```

> `run.sh <script>` es solo un atajo de `python <script>` en tu Mac. El cluster lee/escribe
> Parquet en `/data` (= `./data` en tu Mac por el volumen); el driver escribe los JSON y
> PNG en `./data` local. Misma carpeta, todo consistente.

**¿Por qué una imagen custom (`Dockerfile`)?**
La imagen base trae `pydantic 2.x`, **incompatible con Ray 2.9** (el `dashboard_agent`
crashea y arrastra al raylet del head → el cluster cae a 2 nodos). El `Dockerfile` fija
`pydantic<2` y preinstala las deps de ML (sklearn, optuna, etc.) para los nodos, dejando
un entorno **determinístico** sin tocar dependencias durante `ray start`.

**¿Por qué Ray Client y no el driver dentro del head?**
Un driver lanzado con `docker exec` + `ray.init(address="auto")` peleaba con la resolución
de socket/IP del raylet local bajo Docker (`Unable to register worker with raylet`). Ray
Client (driver en el Mac, proxy por el puerto 10001) lo evita y es el patrón estándar de
desarrollo contra un cluster remoto. El cómputo sigue siendo distribuido en los 3 nodos.

Salidas (en `./data/`, que es el mismo `/data` de los contenedores):
`atus_limpio_parquet/`, `resultados_analisis.json`, `metricas_modelo.json`,
`benchmark_preproceso.json`, `graficas/*.png`.

**Esquema del parquet limpio** (fuente de gravedad: columna oficial `CLASACC`):

| Columna | Tipo | Origen |
|---|---|---|
| `id_entidad`, `id_municipio`, `id_hora`, `id_mes` | int | columnas base ATUS |
| `causaacc` | str/int | renombrada de `CAUSAACCI` |
| `tipaccid` | str/int | `TIPACCID` |
| `clasacc` | str | `CLASACC` (`Fatal`/`No fatal`/`Sólo daños`) |
| `total_heridos` | int | suma de 6 cols `*HERIDO` |
| `total_muertos` | int | suma de 6 cols `*MUERTO` |
| `es_grave` | int | 1 si `CLASACC` ∈ {Fatal, No fatal}; 0 si `Sólo daños`; fallback heridos/muertos>0 |
| `anio` | int | columna `ANIO` |

Gráficas en `graficas/`: `dashboard_2x2.png`, `top_municipios.png`,
`top_fatalidad.png`, `tendencia_anual.png`, `matriz_confusion.png`, `speedups.png`.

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

Demostración en vivo: `./run.sh verificar_cluster.py` → 3 hostnames
(`ray-head`, `ray-worker-1`, `ray-worker-2`) + recursos agregados del cluster.

### Arquitectura del driver: dentro del cluster (no Ray Client)

El driver (los scripts 01–04) se ejecuta **dentro del head** vía `docker exec` y se une al
cluster con `ray.init(address="auto")`. Es la práctica **recomendada en despliegues
productivos de Ray** porque:

- **Elimina la dependencia del Ray Client server** (`ray://...`): el cliente remoto desde
  el host sufre problemas de conectividad/versionado y agrega un proxy intermedio.
- **Reduce la latencia de coordinación**: el driver habla con el GCS y los raylets por la
  red interna del cluster, no a través del puerto 10001 mapeado al host.
- El driver es solo otro proceso en un nodo del cluster, igual que en Kubernetes/Anyscale.

Además, cada nodo arranca con `--node-ip-address=$(hostname -i)` para que el raylet se
registre con la **IP real del contenedor** en la red de Docker. Sin esto, Ray puede
detectar una IP equivocada y falla con *"This node has an IP address of X, but Ray
expects this to be the GCS address or a Raylet address"*.

---

## Rúbrica: dónde se responde cada pregunta

| Pregunta de la rúbrica | Dónde se responde |
|---|---|
| ¿El cómputo es distribuido (multi-nodo)? | `docker-compose.yml` (3 nodos) + `verificar_cluster.py` (`ray.nodes()`) |
| Limpieza/normalización a escala | `01_preprocesamiento.py` (`ray.data`, `map_batches`, utf-8) |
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
| `This node has an IP address of X, but Ray expects...` | Resuelto: los 3 servicios arrancan con `--node-ip-address=$(hostname -i)`. Si reaparece, revisa que el `command` con `bash -c` y `$$` esté intacto. |
| `raylet` no inicia (solo GCS/plasma) | NO metas `pip install` en el `command` antes de `ray start`: corrompe numpy/pyarrow. Las deps van en el `Dockerfile`. Verifica: `docker exec ray-head ps aux \| grep raylet`. |
| Head raylet muere ~solo / cluster baja a 2 nodos | `dashboard_agent` crashea con **pydantic 2.x** (incompat. con Ray 2.9 serve) y el raylet fate-shares. El `Dockerfile` fija `pydantic<2`. Verifica: `docker exec ray-head pip show pydantic` (debe ser 1.10.x). Log: `.../logs/dashboard_agent.log`. |
| `Unable to register worker with raylet. No such file or directory` | El driver detectó su IP como 127.0.0.1 (sin ruta externa) y no encontró el raylet. Resuelto: los scripts pasan `_node_ip_address` (IP del contenedor vía `/etc/hosts`) a `ray.init`. |
| Workers no aparecen / solo 1 nodo | `docker compose ps`; espera a que el head esté `healthy`. Reintenta `docker compose up -d`. Si cambiaste el Dockerfile: `docker compose build`. |
| `command not found: ./run.sh` | `chmod +x run.sh`. Asegúrate de correrlo desde la raíz del proyecto. |
| `ObjectStoreFullError` / OOM | Sube la memoria de Docker Desktop (≥8 GB) y/o `shm_size` en `docker-compose.yml`. |
| Puerto 8265/10001/6379 ocupado | Libera el puerto o cambia el mapeo `host:contenedor` en `docker-compose.yml`. |
| Imagen lenta en Apple Silicon | Es la emulación amd64. Activa Rosetta; o prueba el tag `-aarch64` si existe para tu versión. |
| `tag -py311 not found` | Cambia la imagen a `rayproject/ray:2.9.0` en `docker-compose.yml`. |
| Mojibake / acentos rotos ("SÃ³lo") | Los CSV ATUS son **utf-8**; los scripts ya leen en utf-8. No reconviertas a latin1. |
| `ModuleNotFoundError: sklearn` en worker | El paso 03 ya inyecta sklearn/optuna vía `runtime_env`; requiere internet en los contenedores la primera vez. |

---

## Archivos del proyecto

```
Dockerfile                  Imagen custom: rayproject/ray + deps del driver preinstaladas
docker-compose.yml          Cluster Ray: 1 head + 2 workers (driver dentro del head)
run.sh                      Ejecuta un script dentro del head: ./run.sh 01_....py
pyproject.toml              Entorno local opcional con uv (uv sync) para desarrollo
.python-version             Fija Python 3.11 para uv
requirements.txt            Dependencias del driver (respaldo / uv pip install)
verificar_cluster.py        Demuestra multi-nodo (ray.nodes())
01_preprocesamiento.py      CSV -> Parquet (ray.data) + benchmark
02_analisis_distribuido.py  Estadística por estado (@ray.remote) + bootstrap
03_modelo_ml.py             RandomForest por estado + Ray Tune
04_dashboard.py             Gráficas finales (seaborn)
data/                       CSV de entrada y todas las salidas (volumen)
```
