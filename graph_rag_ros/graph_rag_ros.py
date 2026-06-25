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

"""RAG Server with Ontological Graph (GraphRAG) Support.

This module manages a Chroma vector store combined with a NetworkX Knowledge Graph
that mirrors the robot's static ontology and causal execution branches to maximize
technical failure explainability.
"""

import logging
import os
import json
from typing import Dict, List, Optional, Any

import networkx as nx
from pyvis.network import Network

from langchain_chroma.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama

# Import the static ontology structure
from ontology import RobotOntology

# Configuration Defaults
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_REFINEMENT_MODEL = "llama3"
DEFAULT_CHROMA_PATH = "chroma_db"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


class RAGServer:
    """Manages the hybrid vector index and Ontological Knowledge Graph."""

    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        refinement_model_name: str = DEFAULT_REFINEMENT_MODEL,
        chroma_path: str = DEFAULT_CHROMA_PATH,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """Initialize embeddings, vector space, and the static ontology skeleton.

        Parameters
        ----------
        embedding_model_name : str
            The transformer model for dense embeddings.
        refinement_model_name : str
            The local LLM used for syntactic prompt refinement.
        chroma_path : str
            The persistent folder for Chroma vectors.
        logger : Optional[logging.Logger]
            ROS2 node logger reference.
        """
        self.logger = logger or logging.getLogger(__name__)
        self.refinement_model = refinement_model_name

        # Initialize HuggingFace embeddings
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

        # Initialize Chroma DB vector store
        self.vector_db = Chroma(
            persist_directory=chroma_path,
            embedding_function=self.embeddings
        )

        # Initialize the Dynamic Knowledge Graph and bootstrap base ontology
        self.graph_rag = nx.DiGraph()
        self._bootstrap_with_ontology()

        # Lazy initialization for retrievers
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.ensemble_retriever: Optional[EnsembleRetriever] = None
        self._all_documents: List[Document] = []

    def _bootstrap_with_ontology(self) -> None:
        """Seed the GraphRAG memory with factory constraints from the ontology."""
        self._log_info("Bootstrapping GraphRAG with Robot's Static Ontology rules...")
        
        # 1. Inject abstract components
        for component in RobotOntology.get_static_components():
            self.graph_rag.add_node(component, type="Component")
            self.graph_rag.add_edge("Robot", component, relation="HAS_COMPONENT")
            
        # 2. Inject native ROS2 software nodes
        for node, component in RobotOntology.get_static_nodes().items():
            self.graph_rag.add_node(node, type="Node")
            self.graph_rag.add_edge(component, node, relation="RUNS_NODE")
            
        # 3. Inject strict causal dependencies
        for node_a, node_b in RobotOntology.get_static_dependencies():
            self.graph_rag.add_edge(node_a, node_b, relation="DEPENDS_ON")

    def _log_info(self, msg: str) -> None:
        if self.logger:
            self.logger.info(msg)

    def _log_warning(self, msg: str) -> None:
        if self.logger:
            self.logger.warning(msg)

    def store_document(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Index raw event strings into both the vector space and causal topology.

        Parameters
        ----------
        text : str
            The raw log message.
        metadata : Optional[Dict[str, Any]]
            Additional execution payload (node_name, function, log_level).

        Returns
        -------
        bool
            True if stored successfully.
        """
        if not text or not text.strip():
            self._log_warning("Attempted to store an empty document.")
            return False

        meta = metadata or {}
        node_name = meta.get('node_name', 'Unknown_Node')
        node_function = meta.get('node_function', 'Unknown_Function')
        log_level = meta.get('log_level', 'INFO')

        # Generate topological unique node IDs
        func_id = f"{node_name}::{node_function}"
        log_id = f"Log_{node_name}_{self.graph_rag.number_of_nodes()}"

        # 1. Handle runtime discovery of undocumented ROS2 nodes
        if not self.graph_rag.has_node(node_name):
            self.graph_rag.add_node(node_name, type="Node")
            self.graph_rag.add_edge("Robot", node_name, relation="RUNS_DYNAMIC_NODE")

        # 2. Link execution function scope
        if not self.graph_rag.has_node(func_id):
            self.graph_rag.add_node(func_id, type="Function", name=node_function)
            self.graph_rag.add_edge(node_name, func_id, relation="EXECUTES")

        # 3. Append the event instance node
        self.graph_rag.add_node(log_id, type="Log", content=text, level=log_level)
        self.graph_rag.add_edge(func_id, log_id, relation="GENERATED")

        # 4. Construct context-enriched context for vector embeddings
        enriched_content = (
            f"ROS2 Log from Node: {node_name} -> Under Scope: {node_function}. "
            f"Severity level: {log_level}. Payload message: {text}"
        )

        # Map vector instance back to its graph coordinate
        meta['graph_node_id'] = log_id
        document = Document(page_content=enriched_content, metadata=meta)

        # Chunk and populate vector database
        chunks = self._split_document(document)
        self.vector_db.add_documents(chunks)
        self._all_documents.extend(chunks)

        # Reload retrievers with newly fed documents
        self._update_retrievers()
        return True

    def _update_retrievers(self) -> None:
        """Dynamically refresh the Hybrid Retriever matrices."""
        if not self._all_documents:
            return
        try:
            self.bm25_retriever = BM25Retriever.from_documents(self._all_documents)
            chroma_retriever = self.vector_db.as_retriever(search_kwargs={"k": 3})
            
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, chroma_retriever],
                weights=[0.4, 0.6]
            )
        except Exception as e:
            self._log_warning(f"Error updating active hybrid retrievers: {e}")

    def retrieve_documents(self, query: str, k: int = 4) -> str:
        """Perform standard vector/keyword retrieval returning a JSON string.

        Parameters
        ----------
        query : str
            The diagnostic search phrase.
        k : int
            Number of top relevant items to slice.

        Returns
        -------
        str
            JSON encoded string containing standard retrieval responses.
        """
        if not self.ensemble_retriever:
            return json.dumps({"status": "error", "message": "No logs indexed yet.", "results": []})

        docs = self.ensemble_retriever.invoke(query)
        results = []
        for doc in docs[:k]:
            results.append({
                "content": doc.page_content,
                "node_name": doc.metadata.get("node_name", "Unknown"),
                "node_function": doc.metadata.get("node_function", "Unknown"),
                "log_level": doc.metadata.get("log_level", "INFO"),
                "graph_node_id": doc.metadata.get("graph_node_id", "")
            })

        return json.dumps({
            "status": "success",
            "total_results": len(results),
            "results": results
        }, indent=2)

    def retrieve_with_graph_context(self, query: str, k: int = 4) -> str:
        """Expand results by querying neighbors inside the structural ontology.

        Parameters
        ----------
        query : str
            The diagnostic query.
        k : int
            Top vector elements to fetch.

        Returns
        -------
        str
            A structured story string combining flat logs with topological constraints.
        """
        raw_results_json = self.retrieve_documents(query, k=k)
        raw_results = json.loads(raw_results_json)
        
        context_stories = []

        for doc in raw_results.get('results', []):
            node_name = doc['node_name']
            content = doc['content']
            
            # Walk structural dependencies on NetworkX from the ontology
            dependencies = []
            if self.graph_rag.has_node(node_name):
                successors = self.graph_rag.successors(node_name)
                for s in successors:
                    edge_data = self.graph_rag.get_edge_data(node_name, s)
                    if edge_data and edge_data.get('relation') == 'DEPENDS_ON':
                        dependencies.append(s)
            
            story = f"- Event Log: '{content}' (Node context: '{node_name}').\n"
            if dependencies:
                story += f"  [Ontology Constraint]: Note that node '{node_name}' strictly depends on: {', '.join(dependencies)}.\n"
            else:
                story += f"  [Ontology Constraint]: Node '{node_name}' operates independently in its component domain.\n"
                
            context_stories.append(story)
            
        return "\n".join(context_stories)

    def refine_retrieved_response(self, graph_context: str, query: str) -> str:
        """Leverage a local LLM to refine the topological story into technical insights.

        Parameters
        ----------
        graph_context : str
            The string compiled by retrieve_with_graph_context.
        query : str
            The original query typed by the human operator.

        Returns
        -------
        str
            The refined, highly explainable technical diagnosis.
        """
        ollama_model = ChatOllama(model=self.refinement_model)
        
        prompt = (
            f"You are the cognitive diagnostic engine of an autonomous robot running ROS2.\n"
            f"Your goal is to output a high-fidelity, explainable root-cause diagnosis based on the operator query.\n"
            f"Analyze the structural dependency constraints from the Ontology to trace cascading faults.\n\n"
            f"RECOVERED TOPOLOGICAL CONTEXT AND LOG HISTORY:\n"
            f"{graph_context}\n\n"
            f"OPERATOR QUERY / INCIDENT REPORT: {query}\n\n"
            f"EXPLAINABLE DIAGNOSIS (Be technical, direct, and leverage architectural dependencies):"
        )
        
        try:
            response = ollama_model.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            return f"Failed to execute refinement prompt on local LLM instance: {e}"

    def export_graph_to_pyvis(self, filename: str = "robot_graphrag.html") -> None:
        """Compile and serialize the dynamic memory state into an interactive visual HTML sheet.

        Parameters
        ----------
        filename : str
            Output file location.
        """
        try:
            net = Network(directed=True, height="750px", width="100%", bgcolor="#222222", font_color="white")
            net.barnes_hut(gravity=-1500, central_gravity=0.3, spring_length=120)
            
            for node, data in self.graph_rag.nodes(data=True):
                node_type = data.get('type', 'Robot')
                
                if node_type == 'Component':
                    color, size, shape = '#1e90ff', 28, 'dot'
                elif node_type == 'Node':
                    color, size, shape = '#00ced1', 22, 'dot'
                elif node_type == 'Function':
                    color, size, shape = '#ffd700', 18, 'dot'
                elif node_type == 'Log':
                    level = data.get('level', 'INFO')
                    color = '#ff4500' if level in ['ERROR', 'FATAL', 'WARN'] else '#ffa500'
                    size, shape = 14, 'triangle'
                else:
                    color, size, shape = '#ff4757', 32, 'dot'

                title = f"Type: {node_type}"
                if node_type == 'Log':
                    title = f"<b>LOG [{data.get('level')}]</b>:<br>{data.get('content')}"

                net.add_node(node, label=node, title=title, color=color, size=size, shape=shape)
                
            for source, target in self.graph_rag.edges():
                relation = self.graph_rag.get_edge_data(source, target).get('relation', '')
                edge_color = '#ffa500' if relation == 'DEPENDS_ON' else '#888888'
                net.add_edge(source, target, label=relation, color=edge_color, arrows='to')
                
            net.write_html(filename)
            self._log_info(f"GraphRAG visualization successfully serialized to {filename}")
        except Exception as e:
            self._log_warning(f"Could not build PyVis visualization bundle: {e}")

    def _split_document(self, document: Document) -> List[Document]:
        """Split document instances into dense tokens."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )
        return splitter.split_documents([document])