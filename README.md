# graph_rag_ros

![ROS2](https://img.shields.io/badge/ros2-jazzy-blue?logo=ros&logoColor=white)
![License](https://img.shields.io/github/license/grupo-avispa/rag_ros)

ROS 2 wrapper for Graph-based Retrieval-Augmented Generation (Graph-RAG) systems, providing integration with LangChain, LangGraph, and NetworkX for intelligent question-answering with semantic graph context and robot ontology awareness.

## Overview

This package extends the core RAG functionality with graph-based context management. It uses a Chroma vector store with HuggingFace embeddings for semantic search, while maintaining a dynamic knowledge graph (powered by NetworkX) that represents relationships between robot components, nodes, and system dependencies. The system automatically bootstraps with a static robot ontology and enriches document retrieval with contextual graph information.

**Features:**
- **Graph-Enhanced Retrieval**: Combines vector similarity with graph-based contextual relationships
- **Robot Ontology Integration**: Bootstraps system knowledge from static robot ontology (components, ROS nodes, dependencies)
- **Hybrid Search**: Combines semantic search (vector similarity) with BM25 keyword search via EnsembleRetriever
- **Semantic search** using Chroma vector store and HuggingFace embeddings
- **ROS 2 service interface** for document retrieval and storage
- **Log message storage** from /rosout topic with automatic metadata extraction
- **Graph-context-aware retrieval** with contextual refinement
- **Document refinement** using Ollama models for query-specific filtering
- **Flexible configuration** via ROS 2 parameters
- **Metadata-rich document storage** and filtering
- **Configurable embedding models** and search strategies

**Keywords:** ROS2, Graph-RAG, LangChain, LangGraph, Vector Store, Semantic Search, Knowledge Graph, Robot Ontology

**Authors:** 
- José Galeas Merchán

The graph_rag_ros package has been tested under [ROS2] Jazzy on [Ubuntu] 24.04. This is research code, expect that it changes often and any fitness for a particular purpose is disclaimed.

## Installation

### Building from Source

#### Dependencies

- [Robot Operating System (ROS) 2](https://docs.ros.org/en/jazzy/) (middleware for robotics)
- [llm_interactions_msgs](https://github.com/grupo-avispa/llm_interactions_msgs) (Custom ROS 2 messages for LLM interactions)
- [rag_ros](https://github.com/grupo-avispa/rag_ros) (Base RAG system with vector store)
- [LangChain](https://www.langchain.com/) (Framework for LLM applications)
- [LangGraph](https://langchain-ai.github.io/langgraph/) (State management for graph-based workflows)
- [Chroma](https://www.trychroma.com/) (Vector store for embeddings)
- [HuggingFace Transformers](https://huggingface.co/transformers/) (Pre-trained embeddings)
- [NetworkX](https://networkx.org/) (Graph data structures and algorithms)
- [Ollama](https://ollama.ai/) (Local LLM inference for document refinement)

#### Building

To build from source, clone the latest version from the repository into your colcon workspace and compile the package using:

```bash
cd colcon_workspace/src
git clone https://github.com/grupo-avispa/graph_rag_ros.git
cd ../
rosdep install -i --from-path src --rosdistro jazzy -y
colcon build --symlink-install
```

## Usage

Run the Graph-RAG service node with:

```bash
ros2 launch graph_rag_ros default.launch.py
```

## Nodes

### graph_rag_node

ROS 2 service node for Graph-RAG operations with ontology-aware context management.

#### Services

* **`retrieve_documents`** ([llm_interactions_msgs/srv/RetrieveDocuments])

    Retrieve relevant documents from the vector database based on a query with optional filtering. This service uses the knowledge graph to provide contextual awareness of retrieved documents.

    **Request:**
    - `query` (string): The input query to retrieve relevant documents
    - `k` (int32): Number of documents to retrieve (default: 8)
    - `filters` (string): Optional metadata filters as JSON string. Supported filter keys: `source`, `node_name`, `node_function`, `log_level`

    **Response:**
    - `status` (string): Response status
    - `total_results` (int32): Total number of documents retrieved
    - `results` (Document[]): Array of retrieved documents with the following structure:
        - `id` (int32): Unique identifier for the document
        - `content` (string): Text content of the document
        - `metadata` (Metadata): Metadata associated with the document
            - `source` (string): Source or origin of the document
            - `node_name` (string): Name of the node that processed the document
            - `node_function` (string): Function of the node that processed the document
            - `log_level` (string): Log level of the message (DEBUG, INFO, WARN, ERROR, FATAL)

* **`store_document`** ([llm_interactions_msgs/srv/StoreDocument])

    Store a new document in the vector database. Stored documents become part of the RAG knowledge base and are integrated into the retrieval system.

    **Request:**
    - `document` (Document): Document to store with the following structure:
        - `id` (int32): Unique identifier for the document
        - `content` (string): Text content to store
        - `metadata` (Metadata): Metadata associated with the document
            - `source` (string): Source or origin of the document
            - `node_name` (string): Name of the node processing the document
            - `node_function` (string): Function of the node processing the document
            - `log_level` (string): Log level of the message (DEBUG, INFO, WARN, ERROR, FATAL)

    **Response:**
    - `success` (bool): Operation success status
    - `message` (string): Status message

#### Parameters

* **`chroma_directory`** (string, default: "./chroma_db")

    Directory where Chroma vector database persistence data will be stored.

* **`embedding_model`** (string, default: "sentence-transformers/all-MiniLM-L6-v2")

    HuggingFace embedding model to use for semantic search.

* **`top_k`** (int, default: 8)

    Default number of documents to retrieve per query.

* **`use_hybrid_search`** (bool, default: true)

    Enable hybrid search combining semantic search (vector similarity) with BM25 keyword-based search. When enabled, uses EnsembleRetriever with equal weights (50% semantic + 50% BM25) for more comprehensive document retrieval.

* **`documents_directory`** (string, default: "")

    Optional directory path containing documents to preload into the vector database during initialization.

* **`functions_filter`** (list of strings, default: ['detection_callback', 'executeCallback', 'initializeGoalPose'])

    List of ROS node functions to filter when processing log messages from /rosout topic.

* **`refinement_model`** (string, default: "qwen3:0.6b")

    Ollama model name used for refining and filtering retrieved documents based on query context. Used in graph-aware retrieval operations.

## Graph-RAG Architecture

The Graph-RAG system maintains a directed knowledge graph (`nx.DiGraph`) that captures:

1. **Static Robot Ontology**: Loaded at initialization from the robot's static ontology, including:
   - Hardware components and their properties
   - ROS 2 nodes and their functionality
   - Dependencies and relationships between components

2. **Dynamic Context**: Enhanced through:
   - Document retrieval operations
   - System interactions and queries
   - Runtime graph updates

3. **Contextual Retrieval**: Documents are retrieved with consideration for:
   - Graph relationships between nodes and components
   - Ontology-based component hierarchies
   - Historical context from related documents

## Example Usage

### Retrieve Documents with Basic Query

```bash
# Basic retrieval
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments "{query: 'gripper control', k: 5}"
```

### Retrieve Documents with Filtering

```bash
# Retrieval with log level filter
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments "{query: 'error conditions', k: 5, filters: '{\"log_level\": \"ERROR\"}'}"

# Retrieval with node-specific filter
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments "{query: 'motion planning', k: 5, filters: '{\"node_name\": \"motion_planner\"}'}"

# Retrieval with multiple filters
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments "{query: 'database connection', k: 5, filters: '{\"log_level\": \"ERROR\", \"node_name\": \"database_node\"}'}"
```

### Store Document

```bash
ros2 service call /store_document llm_interactions_msgs/srv/StoreDocument "{document: {id: 1, content: 'Gripper control requires careful force feedback calibration', metadata: {source: 'manual.txt', node_name: 'gripper_controller', node_function: 'apply_force', log_level: 'INFO'}}}"
```

## Configuration

You can customize the Graph-RAG service behavior by passing parameters to the launch file:

```bash
# Basic configuration with custom k and directory
ros2 launch graph_rag_ros default.launch.py \
  chroma_directory:=/path/to/chroma \
  top_k:=10

# With custom embedding model
ros2 launch graph_rag_ros default.launch.py \
  embedding_model:='sentence-transformers/all-mpnet-base-v2'

# Enable/disable hybrid search
ros2 launch graph_rag_ros default.launch.py \
  use_hybrid_search:=true

# Configure document refinement model
ros2 launch graph_rag_ros default.launch.py \
  refinement_model:='llama2:7b'

# Full configuration example
ros2 launch graph_rag_ros default.launch.py \
  chroma_directory:=/path/to/chroma \
  embedding_model:='sentence-transformers/all-MiniLM-L6-v2' \
  top_k:=5 \
  use_hybrid_search:=true \
  refinement_model:='qwen3:0.6b' \
  documents_directory:=/path/to/docs
```

## Configuration File

The default parameters are defined in `params/params.yaml`:

```yaml
graph_rag_node:
  ros__parameters:
    top_k: 8
    use_hybrid_search: true
    chroma_directory: "./chroma_db"
    documents_directory: ""
    functions_filter: ['detection_callback', 'executeCallback', 'initializeGoalPose']
    refinement_model: "qwen3:0.6b"
```

## Advanced Features

### Graph Context-Aware Retrieval

The system provides enhanced retrieval capabilities by considering the robot's knowledge graph:

```python
# Retrieve documents with graph context
response = rag_server.retrieve_with_graph_context(
    query="How to control the gripper?",
    k=5
)
```

### Document Refinement

Retrieved documents can be refined using Ollama models to provide query-specific filtering:

```python
# Refine documents with LLM-based context
refined_response = rag_server.refine_retrieved_response(
    graph_context="Graph relationships and context",
    query="Original user query"
)
```

## System Integration

The Graph-RAG system is designed to work with the broader NEMO system architecture:

- **Knowledge Management**: Maintains both semantic (vector) and structural (graph) knowledge
- **Component Awareness**: Understands robot hardware and software components through ontology
- **Context Propagation**: Uses graph relationships to provide contextual information for query resolution
- **Log Integration**: Automatically captures and stores ROS 2 system logs with rich metadata

## License

This project is licensed under the Apache License 2.0. See the LICENSE file for details.

## References

- [ROS2 Documentation](https://docs.ros.org/en/jazzy/)
- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Chroma Documentation](https://docs.trychroma.com/)
- [NetworkX Documentation](https://networkx.org/)

[Ubuntu]: https://ubuntu.com/
[ROS2]: https://docs.ros.org/en/humble/
[llm_interactions_msgs/srv/RetrieveDocuments]: https://github.com/grupo-avispa/llm_interactions_msgs/blob/main/srv/RetrieveDocuments.srv
[llm_interactions_msgs/srv/StoreDocument]: https://github.com/grupo-avispa/llm_interactions_msgs/blob/main/srv/StoreDocument.srv
