from langgraph.graph import StateGraph, END
from agent.state import ForecastAgentState
from agent.nodes.load_forecast import load_forecast
from agent.nodes.classify import classify_forecast
from agent.nodes.daily_briefing import generate_daily_briefing
from agent.nodes.demand_response import generate_demand_response
from agent.nodes.anomaly_alert import generate_anomaly_alert
from agent.nodes.procurement_flag import generate_procurement_flag
from agent.nodes.decision_logger import log_decision


def route_after_classification(state: ForecastAgentState) -> str:
    """Route to the correct action node based on classification."""
    if state.get('error'):
        return 'log_decision'
    
    classification = state['classification']
    
    if classification == 'ANOMALY':
        return 'anomaly_alert'
    elif classification == 'HIGH_DEMAND':
        return 'demand_response'
    elif classification == 'LOW_CONFIDENCE':
        return 'procurement_flag'
    else:
        return 'daily_briefing'


def build_graph() -> StateGraph:
    graph = StateGraph(ForecastAgentState)

    # Add nodes
    graph.add_node('load_forecast',    load_forecast)
    graph.add_node('classify',         classify_forecast)
    graph.add_node('daily_briefing',   generate_daily_briefing)
    graph.add_node('demand_response',  generate_demand_response)
    graph.add_node('anomaly_alert',    generate_anomaly_alert)
    graph.add_node('procurement_flag', generate_procurement_flag)
    graph.add_node('log_decision',     log_decision)

    # Entry point
    graph.set_entry_point('load_forecast')

    # Edges
    graph.add_edge('load_forecast', 'classify')

    # Conditional routing after classification
    graph.add_conditional_edges(
        'classify',
        route_after_classification,
        {
            'daily_briefing':   'daily_briefing',
            'demand_response':  'demand_response',
            'anomaly_alert':    'anomaly_alert',
            'procurement_flag': 'procurement_flag',
            'log_decision':     'log_decision',
        }
    )

    # All action nodes flow to log_decision
    graph.add_edge('daily_briefing',   'log_decision')
    graph.add_edge('demand_response',  'log_decision')
    graph.add_edge('anomaly_alert',    'log_decision')
    graph.add_edge('procurement_flag', 'log_decision')
    graph.add_edge('log_decision',     END)

    return graph.compile()