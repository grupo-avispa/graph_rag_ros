# graph_rag_ros

![ROS2](https://img.shields.io/badge/ros2-jazzy-blue?logo=ros&logoColor=white)
![License](https://img.shields.io/github/license/grupo-avispa/rag_ros)

ROS 2 wrapper for Graph-based Retrieval-Augmented Generation (Graph-RAG) systems, providing integration with LangChain, NetworkX, and Ollama for ontology-aware question-answering and failure diagnosis on autonomous robots.

## Overview

This package extends the core RAG functionality with a dynamic knowledge graph that mirrors the robot's static ontology and causal execution topology. It uses a Chroma vector store with HuggingFace embeddings for semantic search and a BM25 retriever for keyword-based search, fused via an `EnsembleRetriever` (40% BM25 + 60% vector). A NetworkX `DiGraph` captures component hierarchies, ROS 2 node dependencies, and runtime-discovered nodes. On every query, the system can optionally traverse the graph and forward a structured topological context to a local Ollama model for explainable root-cause diagnosis.

**Features:**
- **Static Robot Ontology**: Bootstrapped at startup with hardware components, ROS 2 nodes, and dependency edges
- **Dynamic Graph Expansion**: Runtime-discovered nodes (those not in the ontology) are automatically added to the graph
- **Hybrid Search**: Ensemble retrieval combining BM25 (40%) and Chroma vector similarity (60%)
- **Two Retrieval Modes**: Standard flat RAG or graph-context-aware retrieval with LLM refinement
- **Automatic Log Ingestion**: Subscribes to `/rosout` and indexes all system logs with rich metadata
- **ROS 2 Service Interface**: `retrieve_documents` and `store_document` services
- **Graph Visualization**: Exports an interactive PyVis HTML graph on node shutdown
- **Ontology Visualizer**: Standalone script to visualize the static ontology

**Keywords:** ROS2, Graph-RAG, LangChain, Vector Store, Semantic Search, Knowledge Graph, Robot Ontology, Failure Diagnosis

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
- [Chroma](https://www.trychroma.com/) (Vector store for embeddings)
- [HuggingFace Transformers](https://huggingface.co/transformers/) (Pre-trained embeddings)
- [NetworkX](https://networkx.org/) (Graph data structures and algorithms)
- [Ollama](https://ollama.ai/) (Local LLM inference for document refinement)
- [PyVis](https://pyvis.readthedocs.io/) (Interactive graph visualization)

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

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

To use a custom parameters file:

```bash
ros2 launch graph_rag_ros default.launch.py params_file:=/path/to/params.yaml
```

## Nodes

### graph_rag_node

ROS 2 service node that manages the hybrid vector index and ontological knowledge graph. Internally named `rag_service_node`.

#### Subscribed Topics

* **`/rosout`** ([rcl_interfaces/msg/Log])

    Captures all ROS 2 system log messages and automatically stores them in the vector database with extracted metadata (`node_name`, `node_function`, `log_level`). Messages from the node itself are filtered out to avoid cyclic recording.

#### Services

* **`retrieve_documents`** ([llm_interactions_msgs/srv/RetrieveDocuments])

    Retrieve relevant documents from the vector database. Supports two modes controlled by the `refine_rag` flag.

    **Request:**
    - `query` (string): The diagnostic search phrase
    - `refine_rag` (bool): When `true`, performs graph-context-aware retrieval and forwards the result to the Ollama refinement model for an explainable diagnosis. When `false`, returns raw retrieved documents from the hybrid retriever.

    **Response:**
    - `status` (string): `"success"` or `"error"`
    - `total_results` (int32): Number of documents returned
    - `results` (Document[]): Retrieved documents. In `refine_rag=true` mode, a single document containing the LLM-generated diagnosis is returned.

* **`store_document`** ([llm_interactions_msgs/srv/StoreDocument])

    Manually store a document in the vector database. Useful for injecting context that is not sourced from `/rosout`.

    **Request:**
    - `content` (string): Text content to store
    - `metadata` (Metadata[]): List of key-value pairs. Recognized keys: `node_name`, `node_function`, `log_level`, `source`

    **Response:**
    - `success` (bool): Operation success status

#### Parameters

* **`embedding_model`** (string, default: `"all-MiniLM-L6-v2"`)

    HuggingFace sentence-transformer model used for dense embeddings.

* **`refinement_model`** (string, default: `"llama3"`)

    Ollama model used for LLM-based refinement in `refine_rag=true` mode.

* **`chroma_path`** (string, default: `"chroma_db"`)

    Directory where the Chroma vector database persistence data is stored.

* **`top_k`** (int, default: `4`)

    Number of top documents to retrieve per query.

## Graph-RAG Architecture

The system maintains a directed knowledge graph (`nx.DiGraph`) that captures:

1. **Static Robot Ontology**: Loaded at initialization, including:
   - Hardware/software components (`Platform_Base`, `Navigation_System`, `Perception_System`, `Audio_Interface`, `Cognitive_Decision_System`)
   - ROS 2 nodes mapped to their component (e.g., `amcl` → `Navigation_System`)
   - Causal dependency edges between nodes (e.g., `bt_navigator` → `planner_server`)

2. **Dynamic Context**: Expanded at runtime through:
   - Automatic ingestion of `/rosout` log messages
   - Discovery of nodes not present in the static ontology (added with `RUNS_DYNAMIC_NODE` relation)
   - Function-scope nodes linked via `EXECUTES` and `GENERATED` edges

3. **Graph Edges and Relations**:
   | Relation | Meaning |
   |---|---|
   | `HAS_COMPONENT` | Robot → component subsystem |
   | `RUNS_NODE` | Component → ROS 2 node |
   | `DEPENDS_ON` | Node → node (causal dependency) |
   | `RUNS_DYNAMIC_NODE` | Robot → runtime-discovered node |
   | `EXECUTES` | Node → function scope |
   | `GENERATED` | Function → log event instance |

### Static Ontology

The robot ontology is defined in `graph_rag_ros/ontology.py`:

```
Robot
├── Platform_Base
│   ├── mira
│   └── laser_front
├── Navigation_System
│   ├── amcl
│   ├── map_server
│   ├── planner_server
│   ├── controller_server
│   ├── bt_navigator
│   └── semantic_navigation
├── Perception_System
│   ├── face_recognition
│   ├── detection_to_3d
│   └── object_with_region_node
├── Audio_Interface
│   └── audio/player_node
└── Cognitive_Decision_System
    ├── bt_executor
    └── langgraph_agent_node
```

Key dependency chain: `langgraph_agent_node` → `bt_executor` → `{semantic_navigation, face_recognition, audio/player_node}` → `bt_navigator` → `{planner_server, controller_server, amcl}` → `{map_server, laser_front, mira}`

## Example Usage

### Flat Retrieval (Standard RAG)

```bash
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments \
  "{query: 'gripper control error', refine_rag: false}"
```

### Graph-Context Retrieval with LLM Refinement

```bash
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments \
  "{query: 'navigation failure root cause', refine_rag: true}"
```

The `refine_rag: true` mode traverses the graph to find ontology constraints (e.g., `amcl` depends on `laser_front` and `mira`) and forwards a structured context story to the Ollama model, which returns an explainable technical diagnosis.

### Store a Document Manually

```bash
ros2 service call /store_document llm_interactions_msgs/srv/StoreDocument \
  "{content: 'Gripper calibration failed at step 3', metadata: [{key: 'node_name', value: 'gripper_controller'}, {key: 'node_function', value: 'apply_force'}, {key: 'log_level', value: 'ERROR'}]}"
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

## Utilities

### Ontology Visualizer

Generate a standalone interactive HTML visualization of the static robot ontology:

```bash
cd graph_rag_ros/graph_rag_ros
python3 visualize_ontology.py
```

This produces `static_ontology.html` — open it in any browser to explore the component hierarchy and dependency graph interactively. A pre-generated snapshot is included at `graph_rag_ros/static_ontology.html`.

### Runtime Graph Export

When the node shuts down, it automatically exports the current state of the knowledge graph (including all dynamically added nodes and log events) to `robot_graphrag.html` in the working directory. Node types are color-coded:

| Node type | Color | Description |
|---|---|---|
| Robot (root) | Red | System root node |
| Component | Blue | Hardware/software subsystem |
| Node | Cyan | ROS 2 node |
| Function | Gold | Execution function scope |
| Log (INFO) | Orange | Log event instance |
| Log (WARN/ERROR/FATAL) | Red-Orange | Critical log event |

## System Integration

The Graph-RAG system is designed to work within the broader NEMO system architecture:

- **Knowledge Management**: Maintains both semantic (vector) and structural (graph) knowledge
- **Failure Explainability**: Graph-aware retrieval traces cascading faults through ontology dependency edges
- **Component Awareness**: Understands robot hardware and software through the static ontology
- **Log Integration**: Automatically captures `/rosout` system logs with rich metadata

## License

This project is licensed under the Apache License 2.0. See the LICENSE file for details.

## References

- [ROS2 Documentation](https://docs.ros.org/en/jazzy/)
- [LangChain Documentation](https://python.langchain.com/)
- [Chroma Documentation](https://docs.trychroma.com/)
- [NetworkX Documentation](https://networkx.org/)
- [PyVis Documentation](https://pyvis.readthedocs.io/)

[Ubuntu]: https://ubuntu.com/
[ROS2]: https://docs.ros.org/en/jazzy/
[rcl_interfaces/msg/Log]: https://github.com/ros2/rcl_interfaces/blob/rolling/rcl_interfaces/msg/Log.msg
[llm_interactions_msgs/srv/RetrieveDocuments]: https://github.com/grupo-avispa/llm_interactions_msgs/blob/main/srv/RetrieveDocuments.srv
[llm_interactions_msgs/srv/StoreDocument]: https://github.com/grupo-avispa/llm_interactions_msgs/blob/main/srv/StoreDocument.srv
