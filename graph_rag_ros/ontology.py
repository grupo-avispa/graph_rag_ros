# ontology.py

class RobotOntology:
    @staticmethod
    def get_static_components():
        return [
            "Platform_Base",
            "Navigation_System",
            "Perception_System",
            "Audio_Interface",
            "Cognitive_Decision_System"  # El cerebro del robot
        ]

    @staticmethod
    def get_static_nodes():
        return {
            # Plataforma / Sensores de bajo nivel
            "mira": "Platform_Base",
            "laser_front": "Platform_Base",
            
            # Sistema de Navegación Local (Nav2 y semántica)
            "amcl": "Navigation_System",
            "map_server": "Navigation_System",
            "planner_server": "Navigation_System",
            "controller_server": "Navigation_System",
            "bt_navigator": "Navigation_System",  # INTERNO de Nav2 para guiar el movimiento
            "semantic_navigation": "Navigation_System",
            
            # Sistema de Percepción / Visión
            "face_recognition": "Perception_System",
            "detection_to_3d": "Perception_System",
            "object_with_region_node": "Perception_System",
            
            # Interfaz de Audio (Voz/Texto)
            "audio/player_node": "Audio_Interface",
            
            # Orquestación de Casos de Uso y Misiones (Cognitivo)
            "bt_executor": "Cognitive_Decision_System",      # El árbol que orquesta misiones globales
            "langgraph_agent_node": "Cognitive_Decision_System" # El Agente LLM que decide qué misiones lanzar
        }

    @staticmethod
    def get_static_dependencies():
        return [
            # 1. Orquestación Suprema (Lógica de Casos de Uso)
            # El agente inteligente de LangGraph decide y delega la ejecución de misiones en el BT Executor
            ("langgraph_agent_node", "bt_executor"),
            
            # El BT Executor de misiones de alto nivel invoca las capacidades del robot según el caso de uso:
            ("bt_executor", "semantic_navigation"),  # "Ve a la cocina" (Navegación de alto nivel)
            ("bt_executor", "face_recognition"),     # "Busca a un usuario" (Percepción de alto nivel)
            ("bt_executor", "audio/player_node"),    # "Habla con el usuario" (Interacción)
            
            # 2. Dependencias del Sistema de Navegación (Nav2 interno)
            # La navegación semántica se apoya en las acciones/servicios del navegador de Nav2
            ("semantic_navigation", "bt_navigator"),
            
            # El bt_navigator interno de Nav2 depende de sus servidores de control y localización para maniobrar
            ("bt_navigator", "planner_server"),
            ("bt_navigator", "controller_server"),
            ("bt_navigator", "amcl"),
            
            # La localización depende del mapa estático y del hardware del sensor
            ("amcl", "map_server"),
            ("amcl", "laser_front"),
            ("amcl", "mira"),
            ("controller_server", "mira"),
            
            # 3. Dependencias del Sistema de Percepción
            ("semantic_navigation", "object_with_region_node"),
            ("object_with_region_node", "detection_to_3d")
        ]