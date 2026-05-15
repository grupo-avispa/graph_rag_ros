# ontology.py
from typing import Dict, List, Tuple

class RobotOntology:
    """Define las reglas, componentes y dependencias de fábrica del robot."""
    
    @staticmethod
    def get_static_components() -> List[str]:
        return ["Nav_System", "Vision_System", "Safety_System"]

    @staticmethod
    def get_static_nodes() -> Dict[str, str]:
        """Mapea qué nodo de ROS pertenece a qué componente."""
        return {
            "amcl": "Nav_System",
            "bt_navigator": "Nav_System",
            "camera_driver": "Vision_System",
            "laser_filter": "Safety_System"
        }

    @staticmethod
    def get_static_dependencies() -> List[Tuple[str, str]]:
        """Define dependencias críticas estructurales (NodoA depende de NodoB)."""
        return [
            ("bt_navigator", "amcl"),  # El navegador de ROS dependende de la localización
            ("amcl", "laser_filter")   # AMCL depende de los datos filtrados del láser
        ]