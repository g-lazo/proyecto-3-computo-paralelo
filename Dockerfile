# Imagen NATIVA arm64 (Apple Silicon). Evita la emulacion amd64 (Rosetta/QEMU), que
# vuelve inestables los agentes de Ray (segfaults de grpc) y va lento.
# Si corres en x86_64, cambia el tag a 'rayproject/ray:2.9.0-py311'.
FROM rayproject/ray:2.9.0-py311-aarch64

USER root

# pydantic<2: Ray 2.9.0 (dashboard/serve, modulo ServeRestApiImpl) es INCOMPATIBLE con
# pydantic 2.x. Con pydantic 2.5 el dashboard_agent crashea (exit -1) y el raylet
# "fate-shares" -> el head raylet muere y el cluster queda en 2 nodos. Forzar <2 lo fija.
RUN pip install --no-cache-dir "pydantic<2"

# Instalar dependencias de analisis y ML ANTES del arranque del cluster.
# Hacerlo en build (no inline en el command) evita corromper numpy/pyarrow que Ray
# necesita: un pip install justo antes de 'ray start' rompia el arranque del raylet.
# 'pydantic<2' se repite como constraint para que ningun transitive lo suba a 2.x.
RUN pip install --no-cache-dir \
    "pydantic<2" \
    scikit-learn==1.3.2 \
    matplotlib==3.8.2 \
    seaborn==0.13.0 \
    optuna==3.5.0 \
    pandas==2.1.4 \
    pyarrow==14.0.2

USER ray
WORKDIR /home/ray
