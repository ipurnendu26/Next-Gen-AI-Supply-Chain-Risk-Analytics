import logging
from utils.state import SupplyChainState
from .graph import WorkflowGraph
from . import nodes

logger = logging.getLogger(__name__)

def run_agent_cycle(config: dict = None) -> SupplyChainState:
    """
    Full run of the workflow pipeline.
    """
    state = SupplyChainState()
    logger.info("🚀 Starting agent cycle")

    # Build a basic linear workflow
    graph = WorkflowGraph()
    graph.add_node(nodes.fetch_data_node)
    graph.add_node(nodes.preprocess_node)
    graph.add_node(nodes.analysis_node)
    graph.add_node(nodes.aggregation_node)
    graph.add_node(nodes.output_node)

    # Execute workflow and update state
    graph.run(state, config=config)

    logger.info("✅ Agent cycle completed")
    return state

def run_analysis(state: SupplyChainState, config: dict = None) -> SupplyChainState:
    """
    Rerun only the analysis, aggregation, and output stages on an existing state.
    """
    logger.info("🔄 Running analysis stage only")
    graph = WorkflowGraph()
    graph.add_node(nodes.analysis_node)
    graph.add_node(nodes.aggregation_node)
    graph.add_node(nodes.output_node)
    
    graph.run(state, config=config)
    return state
