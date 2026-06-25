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

"""ROS2 Node Service wrapped around the Ontological GraphRAG pipeline."""

import json
from typing import Any, Dict, Optional

import rclpy
from rcl_interfaces.msg import Log
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node

from llm_interactions_msgs.msg import Document, Metadata
from llm_interactions_msgs.srv import (
    RetrieveDocuments, RetrieveDocuments_Request, RetrieveDocuments_Response,
    StoreDocument, StoreDocument_Request, StoreDocument_Response
)
from rag_ros.rag_server import RAGServer

# Severity Map
LOG_LEVEL_NAMES = {
    10: 'DEBUG',
    20: 'INFO',
    30: 'WARN',
    40: 'ERROR',
    50: 'FATAL',
}


class RAGService(Node):
    """ROS2 service node listening to diagnostic streaming and managing query prompts."""

    def __init__(self) -> None:
        """Initialize the ROS2 interfaces and bind the inner GraphRAG database."""
        super().__init__('rag_service_node')

        # Declare node parameter schemas
        self.declare_parameter('embedding_model', 'all-MiniLM-L6-v2')
        self.declare_parameter('refinement_model', 'llama3')
        self.declare_parameter('chroma_path', 'chroma_db')
        self.declare_parameter('top_k', 4)

        embedding_model = self.get_parameter('embedding_model').get_parameter_value().string_value
        refinement_model = self.get_parameter('refinement_model').get_parameter_value().string_value
        chroma_path = self.get_parameter('chroma_path').get_parameter_value().string_value
        self.top_k = self.get_parameter('top_k').get_parameter_value().integer_value

        # Initialize core GraphRAG engine instance
        self.rag_server = RAGServer(
            embedding_model_name=embedding_model,
            refinement_model_name=refinement_model,
            chroma_path=chroma_path,
            logger=self.get_logger()
        )

        callback_group = ReentrantCallbackGroup()

        # Wire up native /rosout system diagnostic log bus
        self.log_subscription = self.create_subscription(
            Log,
            '/rosout',
            self._rosout_callback,
            10,
            callback_group=callback_group
        )

        # Initialize ROS2 interfaces
        self.store_service = self.create_service(
            StoreDocument,
            'store_document',
            self._store_document_callback,
            callback_group=callback_group
        )

        self.retrieve_service = self.create_service(
            RetrieveDocuments,
            'retrieve_documents',
            self._retrieve_documents_callback,
            callback_group=callback_group
        )

        self.get_logger().info('🚀 ROS2 GraphRAG Service operating with Ontological context loops.')

    def _rosout_callback(self, msg: Log) -> None:
        """Asynchronously capture log streams and link messages to the graph skeleton."""
        # Break cyclic recording from this node's internal stdout reporting
        if msg.name == self.get_name():
            return

        log_level_str = LOG_LEVEL_NAMES.get(msg.level, 'INFO')
        metadata = {
            'source': 'rosout',
            'node_name': msg.name,
            'node_function': msg.function,
            'log_level': log_level_str,
            'file': msg.file,
            'line': str(msg.line)
        }

        self._execute_storage(msg.msg, metadata, msg.name)

    def _store_document_callback(
        self,
        request: StoreDocument_Request,
        response: StoreDocument_Response
    ) -> StoreDocument_Response:
        """Execute explicit requests to append unmanaged documents into the index."""
        metadata = {meta.key: meta.value for meta in request.metadata}
        node_name = metadata.get('node_name', 'manual_injection')
        
        success = self._execute_storage(request.content, metadata, node_name)
        response.success = success
        return response

    def _retrieve_documents_callback(
        self,
        request: RetrieveDocuments_Request,
        response: RetrieveDocuments_Response
    ) -> RetrieveDocuments_Response:
        """Resolve queries by branching over vector indices or the Ontological pipeline."""
        query = request.query
        refine_rag = request.refine_rag

        self.get_logger().info(f"Processing query pipeline ['{query}'] (LLM Refine: {refine_rag})")

        try:
            if refine_rag:
                # 1. Fetch graph context story traversing NetworkX based on the static ontology rules
                graph_context = self.rag_server.retrieve_with_graph_context(query, k=self.top_k)
                
                # 2. Forward the structural topology constraints to the active LLM engine
                refined_response = self.rag_server.refine_retrieved_response(graph_context, query)
                
                response.status = "success"
                response.total_results = 1
                
                doc_msg = Document()
                doc_msg.id = 0
                doc_msg.content = refined_response
                response.results = [doc_msg]
            else:
                # Execution fallback using the pure semantic database (Flat RAG track)
                raw_results_json = self.rag_server.retrieve_documents(query, k=self.top_k)
                result_dict = json.loads(raw_results_json)
                
                response.status = result_dict['status']
                response.total_results = result_dict['total_results']
                response.results = [
                    self._create_document_msg(doc_data)
                    for doc_data in result_dict.get('results', [])
                ]
        except Exception as e:
            self.get_logger().error(f"Critical execution error during retrieval loop processing: {e}")
            response.status = "error"
            response.total_results = 0
            response.results = []

        return response

    def _execute_storage(self, content: str, metadata: Dict[str, str], node_name: str) -> bool:
        """Safely push metadata documents to the database container layers."""
        try:
            success = self.rag_server.store_document(content, metadata)
            if not success:
                self.get_logger().warning(f'Failed to store incoming event trace from node: {node_name}')
            return success
        except Exception as e:
            self.get_logger().error(f'Error processing storage injection tracking thread: {e}')
            return False

    def _create_document_msg(self, doc_data: Dict[str, Any]) -> Document:
        """Map raw memory dictionary values to native IDL ROS2 message structures."""
        doc_msg = Document()
        doc_msg.id = 0
        doc_msg.content = doc_data['content']

        for key, value in doc_data.items():
            if key != 'content':
                meta_msg = Metadata()
                meta_msg.key = key
                meta_msg.value = str(value)
                doc_msg.metadata.append(meta_msg)
                
        return doc_msg

    def destroy_node(self) -> None:
        """ROS2 destruction hook. Trigger visual PyVis serialization upon thread destruction."""
        self.get_logger().info('Destroying node instance. Compiling active GraphRAG memory layout...')
        self.rag_server.export_graph_to_pyvis("robot_graphrag.html")
        super().destroy_node()


def main(args: Optional[Any] = None) -> None:
    rclpy.init(args=args)
    rag_node = None

    try:
        rag_node = RAGService()
        executor = MultiThreadedExecutor()
        executor.add_node(rag_node)
        executor.spin()
    except KeyboardInterrupt:
        print('KeyboardInterrupt caught. Commencing safe shutdown sequence.')
    except ExternalShutdownException:
        print('ExternalShutdownException caught. Commencing clean termination context.')
    except Exception as e:
        print(f'RAG Service node experienced an unhandled critical fault runtime: {e}')
    finally:
        if rag_node is not None:
            rag_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()