# Copyright (c) 2025 José Galeas Merchán
# Copyright (c) 2025 Grupo Avispa, DTE, Universidad de Málaga
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cliente de GraphDB para hechos razonados sobre la ontología podada (MO_pruned.owl).

Este módulo aporta la capa *ontológica* del GraphRAG híbrido:
Chroma/BM25 recuperan texto no estructurado, y este cliente consulta GraphDB
por SPARQL con razonamiento OWL/RDFS+ activo (cierre de subclases, dominios,
rangos, etc.) sobre la ontología SOMA+OCRA podada.

Solo depende de `requests` (llamadas REST a GraphDB). La traducción de lenguaje
natural a SPARQL vía LangChain (`OntotextGraphDBQAChain`) es opcional y se activa
con `enable_nl2sparql=True`.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import requests

# Prefijos por defecto de la ontología MO (SOMA + OCRA + DUL).
DEFAULT_PREFIXES = {
    "SOMA": "http://www.ease-crc.org/ont/SOMA.owl#",
    "DUL": "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#",
    "OCRA": "http://www.semanticweb.org/javi2/ontologies/2025/5/Ont_OCRA_and_SOMA#",
    "MO": "http://www.semanticweb.org/javi2/ontologies/2025/5/Ont_OCRA_and_SOMA#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
}

# Palabras de parada (inglés) sin señal ontológica, usadas por terms_in_query
# para no mapear la consulta a clases irrelevantes.
QUERY_STOPWORDS = frozenset({
    "why", "did", "the", "does", "done", "this", "that", "with", "when",
    "where", "what", "which", "while", "from", "have", "has", "was", "were",
    "are", "and", "for", "robot", "fail", "failed", "failure", "error",
    "during", "because", "could", "would", "should", "about", "into",
    "over", "your", "you", "its", "how", "not", "but",
})

# Extensión de archivo -> content-type RDF para la carga.
_RDF_CONTENT_TYPES = {
    ".owl": "application/rdf+xml",
    ".rdf": "application/rdf+xml",
    ".xml": "application/rdf+xml",
    ".ttl": "text/turtle",
    ".nt": "application/n-triples",
    ".jsonld": "application/ld+json",
}


class GraphDBClient:
    """Consulta la ontología razonada en un repositorio de GraphDB vía SPARQL."""

    def __init__(
        self,
        base_url: str = "http://localhost:7200",
        repository: str = "mo",
        prefixes: Optional[Dict[str, str]] = None,
        timeout: int = 30,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """Inicializa el cliente REST contra un repositorio de GraphDB.

        Parameters
        ----------
        base_url : str
            URL base del servidor GraphDB (p.ej. ``http://localhost:7200``).
        repository : str
            Nombre del repositorio donde está cargada MO_pruned.owl.
        prefixes : Optional[Dict[str, str]]
            Prefijos SPARQL a anteponer a cada consulta.
        timeout : int
            Timeout de las peticiones HTTP en segundos.
        logger : Optional[logging.Logger]
            Logger del nodo ROS2 (opcional).
        """
        self.base_url = base_url.rstrip("/")
        self.repository = repository
        self.prefixes = {**DEFAULT_PREFIXES, **(prefixes or {})}
        self.timeout = timeout
        self.logger = logger or logging.getLogger(__name__)

        self.query_endpoint = f"{self.base_url}/repositories/{self.repository}"
        self.update_endpoint = f"{self.query_endpoint}/statements"

    # ------------------------------------------------------------------ #
    # Salud / disponibilidad
    # ------------------------------------------------------------------ #
    def is_available(self) -> bool:
        """Comprueba si el servidor GraphDB y el repositorio responden."""
        try:
            r = requests.get(
                self.query_endpoint,
                params={"query": "ASK { ?s ?p ?o }"},
                headers={"Accept": "application/sparql-results+json"},
                timeout=self.timeout,
            )
            return r.ok
        except requests.RequestException as e:
            self.logger.warning(f"GraphDB no disponible en {self.query_endpoint}: {e}")
            return False

    # ------------------------------------------------------------------ #
    # Carga de la ontología podada
    # ------------------------------------------------------------------ #
    def load_ontology(self, path: str, clear_first: bool = True) -> bool:
        """Sube un archivo de ontología (p.ej. MO_pruned.owl) al repositorio.

        Parameters
        ----------
        path : str
            Ruta al archivo RDF/OWL a cargar.
        clear_first : bool
            Si True, vacía el repositorio antes de cargar (recarga limpia).
        """
        if not os.path.exists(path):
            self.logger.error(f"No existe la ontología a cargar: {path}")
            return False

        ext = os.path.splitext(path)[1].lower()
        content_type = _RDF_CONTENT_TYPES.get(ext, "application/rdf+xml")

        if clear_first:
            self.clear()

        try:
            with open(path, "rb") as fh:
                r = requests.post(
                    self.update_endpoint,
                    data=fh.read(),
                    headers={"Content-Type": content_type},
                    timeout=max(self.timeout, 120),
                )
            r.raise_for_status()
            self.logger.info(f"Ontología cargada en GraphDB/{self.repository}: {path}")
            return True
        except requests.RequestException as e:
            self.logger.error(f"Fallo al cargar la ontología en GraphDB: {e}")
            return False

    def clear(self) -> bool:
        """Vacía todos los triples del repositorio (CLEAR ALL)."""
        return self.update("CLEAR ALL")

    # ------------------------------------------------------------------ #
    # SPARQL
    # ------------------------------------------------------------------ #
    def _prefix_header(self) -> str:
        return "\n".join(f"PREFIX {p}: <{u}>" for p, u in self.prefixes.items())

    def query(self, sparql: str, reasoning: bool = True) -> List[Dict[str, Any]]:
        """Ejecuta un SELECT/ASK y devuelve las filas como lista de dicts.

        Parameters
        ----------
        sparql : str
            Consulta SPARQL (sin prefijos: se anteponen automáticamente).
        reasoning : bool
            Si True (por defecto), GraphDB aplica el ruleset de inferencia.
            Si False, solo se consultan triples explícitos.
        """
        full = f"{self._prefix_header()}\n{sparql}"
        headers = {"Accept": "application/sparql-results+json"}
        # GraphDB usa esta cabecera para desactivar la inferencia si se pide.
        if not reasoning:
            headers["X-GraphDB-Reasoning"] = "off"
        try:
            r = requests.post(
                self.query_endpoint,
                data={"query": full},
                headers=headers,
                timeout=self.timeout,
            )
            r.raise_for_status()
        except requests.RequestException as e:
            self.logger.error(f"Error en consulta SPARQL: {e}")
            return []

        data = r.json()
        if "boolean" in data:  # respuesta ASK
            return [{"boolean": data["boolean"]}]
        rows: List[Dict[str, Any]] = []
        for binding in data.get("results", {}).get("bindings", []):
            rows.append({k: v.get("value") for k, v in binding.items()})
        return rows

    def update(self, sparql_update: str) -> bool:
        """Ejecuta una operación de actualización SPARQL (INSERT/DELETE/CLEAR)."""
        full = f"{self._prefix_header()}\n{sparql_update}"
        try:
            r = requests.post(
                self.update_endpoint,
                data={"update": full},
                timeout=self.timeout,
            )
            r.raise_for_status()
            return True
        except requests.RequestException as e:
            self.logger.error(f"Error en SPARQL update: {e}")
            return False

    # ------------------------------------------------------------------ #
    # Helpers de "hechos razonados" de alto nivel
    # ------------------------------------------------------------------ #
    def subclasses_of(self, class_iri_or_curie: str, limit: int = 50) -> List[str]:
        """Devuelve las subclases (transitivas, inferidas) de una clase."""
        cls = self._as_iri(class_iri_or_curie)
        rows = self.query(
            f"SELECT DISTINCT ?c WHERE {{ ?c rdfs:subClassOf {cls} . "
            f"FILTER(isIRI(?c)) }} LIMIT {limit}"
        )
        return [r["c"] for r in rows if "c" in r]

    def superclasses_of(self, class_iri_or_curie: str, limit: int = 50) -> List[str]:
        """Devuelve las superclases (transitivas, inferidas) de una clase."""
        cls = self._as_iri(class_iri_or_curie)
        rows = self.query(
            f"SELECT DISTINCT ?c WHERE {{ {cls} rdfs:subClassOf ?c . "
            f"FILTER(isIRI(?c)) }} LIMIT {limit}"
        )
        return [r["c"] for r in rows if "c" in r]

    def describe_term(self, iri_or_curie: str, limit: int = 100) -> List[Dict[str, str]]:
        """Devuelve los triples (predicado, objeto) sobre un término (para contexto)."""
        term = self._as_iri(iri_or_curie)
        return self.query(
            f"SELECT ?p ?o WHERE {{ {term} ?p ?o }} LIMIT {limit}"
        )

    def facts_as_text(self, iri_or_curie: str, limit: int = 40) -> str:
        """Compila los hechos razonados sobre un término en texto para el LLM."""
        term = self._as_iri(iri_or_curie)
        rows = self.query(
            "SELECT ?pLabel ?oLabel WHERE {"
            f"  {term} ?p ?o ."
            "  BIND(REPLACE(STR(?p), '^.*[#/]', '') AS ?pLabel)"
            "  BIND(REPLACE(STR(?o), '^.*[#/]', '') AS ?oLabel)"
            "  FILTER(isIRI(?o))"
            f"}} LIMIT {limit}"
        )
        name = iri_or_curie.strip("<>").split("#")[-1].split("/")[-1].split(":")[-1]
        if not rows:
            return f"[Ontología] No hay hechos razonados para '{name}'."
        lines = [f"[Ontología] Hechos razonados sobre '{name}':"]
        for r in rows:
            lines.append(f"  - {r.get('pLabel', '?')} -> {r.get('oLabel', '?')}")
        return "\n".join(lines)

    def terms_in_query(self, query: str, max_terms: int = 5) -> List[str]:
        """Map query words to ontology class IRIs, prioritising action/task terms.

        Ranks matches so that concrete robot-behaviour concepts (subclasses of
        Action/Task/Motion, prio 2) outrank roles/capabilities (prio 1) and both
        outrank generic structural classes (prio 0). Used both by the RAGServer
        online path and by the offline term-matching evaluation, so the deployed
        and evaluated logic never drift.

        Matching is by substring against a lightweight morphological stem of each
        query word (English inflections stripped: -ing/-ed/-tion/-s...), so e.g.
        "grasping"->"grasp", "navigation"->"navigat", "placing"/"place"->"plac"
        all reach the intended SOMA classes.
        """
        raw = {w.lower() for w in ''.join(
            c if c.isalnum() else ' ' for c in query).split()
            if len(w) >= 3 and w.lower() not in QUERY_STOPWORDS}
        if not raw:
            return []
        stems = {self._stem(w) for w in raw}
        regex = "|".join(sorted(s for s in stems if len(s) >= 3))
        rows = self.query(
            "SELECT ?c (MAX(?p) AS ?prio) WHERE { "
            "  ?c a owl:Class . FILTER(isIRI(?c)) "
            "  BIND(REPLACE(STR(?c), '^.*[#/]', '') AS ?name) "
            f"  FILTER(REGEX(?name, \"{regex}\", \"i\")) "
            "  FILTER(?name NOT IN ('Entity','Object','SocialObject','Abstract','Quality')) "
            "  OPTIONAL { VALUES ?ra { DUL:Action DUL:Task SOMA:Motion DUL:EventType } "
            "             ?c rdfs:subClassOf ?ra . BIND(2 AS ?pa) } "
            "  OPTIONAL { VALUES ?rb { DUL:Role SOMA:Capability SOMA:Disposition } "
            "             ?c rdfs:subClassOf ?rb . BIND(1 AS ?pb) } "
            "  BIND(COALESCE(?pa, ?pb, 0) AS ?p) "
            f"}} GROUP BY ?c ORDER BY DESC(?prio) ?c LIMIT {max_terms}"
        )
        return [r["c"] for r in rows if "c" in r]

    @staticmethod
    def _stem(word: str) -> str:
        """Lightweight English suffix stripper for term grounding (recall)."""
        for suf in ("ating", "ing", "tion", "sion", "ment", "ance", "ence",
                    "ability", "ers", "ed", "es", "s"):
            if word.endswith(suf) and len(word) - len(suf) >= 3:
                return word[: -len(suf)]
        return word

    def _as_iri(self, term: str) -> str:
        """Normaliza CURIE/IRI para incrustar en SPARQL (<...> o prefijo:local)."""
        if term.startswith("http://") or term.startswith("https://"):
            return f"<{term}>"
        if term.startswith("<") and term.endswith(">"):
            return term
        return term  # se asume CURIE con prefijo ya declarado


# ---------------------------------------------------------------------- #
# NL -> SPARQL opcional vía LangChain (Ontotext GraphDB QA Chain)
# ---------------------------------------------------------------------- #
def build_nl2sparql_chain(
    query_endpoint: str,
    llm,  # cualquier chat model de LangChain (p.ej. ChatOllama)
    ontology_query: Optional[str] = None,
):
    """Construye una cadena LangChain que traduce lenguaje natural a SPARQL.

    Requiere `langchain-community`. `llm` debe ser un modelo con capacidad de
    generar SPARQL fiable (recomendado un modelo de código, p.ej.
    ``ChatOllama(model="qwen2.5-coder:7b")``, NO el 0.6b de refinamiento).

    Returns una cadena con ``.invoke({"query": <pregunta>})``.
    """
    from langchain_community.graphs import OntotextGraphDBGraph
    from langchain.chains import OntotextGraphDBQAChain

    if ontology_query is None:
        ontology_query = (
            "CONSTRUCT {?s ?p ?o} WHERE {?s ?p ?o} LIMIT 10000"
        )
    graph = OntotextGraphDBGraph(
        query_endpoint=query_endpoint,
        query_ontology=ontology_query,
    )
    return OntotextGraphDBQAChain.from_llm(
        llm, graph=graph, verbose=True, allow_dangerous_requests=True
    )
