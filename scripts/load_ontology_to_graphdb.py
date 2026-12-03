#!/usr/bin/env python3
# Copyright (c) 2025 José Galeas Merchán
# Copyright (c) 2025 Grupo Avispa, DTE, Universidad de Málaga
# Licensed under the Apache License, Version 2.0.
"""Carga la ontología podada (MO_pruned.owl) en un repositorio de GraphDB.

Prerrequisitos:
  1) GraphDB corriendo (p.ej. Docker en http://localhost:7200).
  2) Un repositorio creado (por defecto 'mo') con un ruleset de inferencia
     (RDFS-Plus (Optimized) u OWL-Horst (Optimized) recomendados).

Uso:
  python3 load_ontology_to_graphdb.py \
      --ontology ../../knowledge/ontologies/MO_pruned.owl \
      --base-url http://localhost:7200 --repository mo

Por defecto vacía el repositorio antes de cargar (recarga limpia).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

# Permite importar graphdb_client tanto instalado como desde el árbol fuente.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "graph_rag_ros"))

from graphdb_client import GraphDBClient  # noqa: E402

DEFAULT_ONT = os.path.normpath(
    os.path.join(HERE, "..", "..", "ontologies", "MO_pruned.owl")
)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ontology", default=DEFAULT_ONT, help="ruta a MO_pruned.owl")
    ap.add_argument("--base-url", default="http://localhost:7200")
    ap.add_argument("--repository", default="mo")
    ap.add_argument("--keep", action="store_true",
                    help="no vaciar el repositorio antes de cargar")
    args = ap.parse_args()

    ont = os.path.abspath(args.ontology)
    if not os.path.exists(ont):
        print(f"[ERROR] no existe la ontología: {ont}", file=sys.stderr)
        print("        Ejecuta antes la poda: ontologies/prune/prune.py", file=sys.stderr)
        return 2

    client = GraphDBClient(base_url=args.base_url, repository=args.repository)

    if not client.is_available():
        print(f"[ERROR] GraphDB no responde en {client.query_endpoint}", file=sys.stderr)
        print("        ¿Está el servidor arriba y el repositorio creado?", file=sys.stderr)
        return 3

    print(f"Cargando {ont}\n   -> {client.query_endpoint}")
    ok = client.load_ontology(ont, clear_first=not args.keep)
    if not ok:
        return 4

    # Verificación rápida.
    rows = client.query("SELECT (COUNT(?c) AS ?n) WHERE { ?c a owl:Class }")
    n = rows[0].get("n") if rows else "?"
    print(f"✅ Carga completa. Clases en el repositorio (con inferencia): {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
