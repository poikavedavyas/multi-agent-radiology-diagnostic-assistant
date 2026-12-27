from langgraph.graph import StateGraph, START, END
from backend.app.agents.graph_state import AppState
from backend.app.graph.nodes.region_node import region_node
from backend.app.graph.nodes.modality_node import modality_node
from backend.app.graph.nodes.specialist_node import specialist_node
from backend.app.graph.nodes.explainability_node import explainability_node
from backend.app.graph.nodes.report_generation_node import report_generation_node
from backend.app.graph.nodes.evaluation_node import evaluation_node

def build_graph():
    graph = StateGraph(AppState)

    graph.add_node("region_node", region_node)
    graph.add_node("modality_node", modality_node)
    graph.add_node("specialist_node", specialist_node)
    graph.add_node("report_generation_node", report_generation_node)
    graph.add_node("explainability_node", explainability_node)
    graph.add_node("evaluation_node", evaluation_node)

    graph.add_edge(START, "region_node")
    graph.add_edge("region_node", "modality_node")
    graph.add_edge("modality_node", "specialist_node")
    graph.add_edge("specialist_node", "report_generation_node")
    graph.add_edge("report_generation_node", "explainability_node")
    graph.add_edge("explainability_node", "evaluation_node")
    graph.add_edge("evaluation_node", END)

    return graph.compile()

app_graph = build_graph()