"""
verificar_cluster.py
=====================
Script corto para DEMOSTRAR EN VIVO que el cluster es multi-nodo (distribuido).

Se conecta al cluster Ray y muestra:
  - ray.nodes()            -> lista de nodos (cada contenedor = 1 nodo)
  - ray.cluster_resources()-> CPUs/memoria agregadas de TODO el cluster
  - hostnames distintos    -> deben ser 3 (ray-head, ray-worker-1, ray-worker-2)

Uso:
    python verificar_cluster.py
"""

import ray

DIRECCION_RAY = "auto"  # driver corre DENTRO del head (./run.sh) y se une al cluster


def main():
    print("Conectando al cluster Ray en", DIRECCION_RAY, "...")
    ray.init(address=DIRECCION_RAY)
    try:
        nodos = ray.nodes()
        vivos = [n for n in nodos if n.get("Alive")]

        print("\n" + "=" * 70)
        print(f"NODOS: {len(nodos)} totales | {len(vivos)} vivos")
        print("=" * 70)
        for i, n in enumerate(vivos, 1):
            recursos = n.get("Resources", {})
            print(
                f"  Nodo {i}: hostname={n.get('NodeManagerHostname')!r} "
                f"ip={n.get('NodeManagerAddress')} "
                f"cpus={recursos.get('CPU')}"
            )

        print("\nRECURSOS AGREGADOS DEL CLUSTER:")
        for clave, valor in sorted(ray.cluster_resources().items()):
            print(f"  {clave}: {valor}")

        hostnames = {n.get("NodeManagerHostname") for n in vivos}
        print(f"\nHostnames distintos: {len(hostnames)} -> {sorted(hostnames)}")

        if len(hostnames) >= 3:
            print("\nOK -> cluster MULTI-NODO confirmado (computo distribuido real).")
        else:
            print(
                "\nADVERTENCIA -> se esperaban 3 nodos. "
                "Revisa que los workers esten arriba: 'docker compose ps'."
            )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
