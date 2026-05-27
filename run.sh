#!/bin/bash
# Ejecuta un script del pipeline DENTRO del head node del cluster Ray.
# El driver se une al cluster con ray.init(address="auto").
# ATUS_DATA_DIR=/data: el driver (cwd /home/ray) escribe JSON/PNG en /data (el volumen),
# que es la misma carpeta ./data en tu Mac.
# Uso: ./run.sh 01_preprocesamiento.py
if [ -z "$1" ]; then
  echo "Uso: ./run.sh <script.py>"
  exit 1
fi
# ATUS_ANIO_MIN: 01 procesa anios >= N. Default 2017 (8 anios). Para todos: ATUS_ANIO_MIN=1997 ./run.sh 01_...py
docker exec -it -e ATUS_DATA_DIR=/data -e ATUS_ANIO_MIN="${ATUS_ANIO_MIN:-2017}" \
  ray-head python /scripts/"$1"
