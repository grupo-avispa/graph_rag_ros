#!/usr/bin/env python3
import networkx as nx
from pyvis.network import Network

# Importamos la ontología que quieres validar
from ontology import RobotOntology

def visualize_static_ontology(output_html="static_ontology.html"):
    """
    Lee la ontología estática, genera un grafo NetworkX 
    y lo exporta a un HTML interactivo usando PyVis.
    """
    print("⏳ Leyendo ontología estática y construyendo grafo base...")
    
    # 1. Crear el objeto grafo de NetworkX
    geo_graph = nx.DiGraph()
    
    # 2. Inyectar los componentes base
    components = RobotOntology.get_static_components()
    for component in components:
        geo_graph.add_node(component, type="Component")
        geo_graph.add_edge("Robot", component, relation="HAS_COMPONENT")
        
    # 3. Inyectar los nodos de ROS2
    nodes = RobotOntology.get_static_nodes()
    for node, component in nodes.items():
        geo_graph.add_node(node, type="Node")
        geo_graph.add_edge(component, node, relation="RUNS_NODE")
        
    # 4. Inyectar las dependencias críticas de la arquitectura
    dependencies = RobotOntology.get_static_dependencies()
    for node_a, node_b in dependencies:
        geo_graph.add_edge(node_a, node_b, relation="DEPENDS_ON")
        
    # 5. Configurar PyVis para la visualización
    # Usamos un fondo oscuro (#1a1a1a) para que los colores resalten bien
    net = Network(
        directed=True, 
        height="800px", 
        width="100%", 
        bgcolor="#1a1a1a", 
        font_color="white"
    )
    
    # Ajustes físicos para que los nodos no colisionen y se organicen bien
    net.barnes_hut(gravity=-2000, central_gravity=0.3, spring_length=150)
    
    # 6. Trasladar nodos de NetworkX a PyVis aplicando estilos por tipo de entidad
    for node, data in geo_graph.nodes(data=True):
        node_type = data.get('type', 'Robot')
        
        if node_type == 'Robot':
            color = '#ff4757'  # Rojo coral para el nodo raíz
            size = 35
            shape = 'dot'
            label = f"🤖 {node}"
        elif node_type == 'Component':
            color = '#2ed573'  # Verde esmeralda para los subsistemas
            size = 28
            shape = 'dot'
            label = f"📦 {node}"
        elif node_type == 'Node':
            color = '#1e90ff'  # Azul eléctrico para los nodos ROS2
            size = 22
            shape = 'dot'
            label = f"⚙️ {node}"
        else:
            color = '#ffa500'
            size = 20
            shape = 'dot'
            label = node

        net.add_node(node, label=label, color=color, size=size, shape=shape, title=f"Tipo: {node_type}")
        
    # 7. Trasladar las aristas (Relaciones)
    for source, target in geo_graph.edges():
        relation = geo_graph.get_edge_data(source, target).get('relation', '')
        
        # Le damos un color ligeramente diferente a las dependencias críticas para destacarlas
        edge_color = '#ffa500' if relation == 'DEPENDS_ON' else '#747d8c'
        edge_width = 3 if relation == 'DEPENDS_ON' else 1.5
        
        net.add_edge(
            source, 
            target, 
            label=relation, 
            color=edge_color, 
            width=edge_width,
            arrows='to',
            font={'size': 10, 'fill': 'none', 'strokeWidth': 0, 'color': '#ffffff'}
        )
        
    # 8. Guardar el archivo HTML
    net.write_html(output_html)
    print(f"✅ ¡Hecho! Ontología estática visualizable en: '{output_html}'")
    print("👉 Abre ese archivo en cualquier navegador web.")

if __name__ == "__main__":
    visualize_static_ontology()