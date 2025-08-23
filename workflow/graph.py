import logging
from typing import Callable, List
from utils.state import SupplyChainState

logger = logging.getLogger(__name__)

class WorkflowGraph:
    """
    Simple sequential workflow graph for running nodes.
    """

    def __init__(self):
        self.nodes: List[Callable] = []

    def add_node(self, func: Callable):
        self.nodes.append(func)

    def run(self, state: SupplyChainState, config: dict = None):
        for node_func in self.nodes:
            node_name = node_func.__name__
            try:
                logger.info(f"▶ Running node: {node_name}")
                node_func(state, config=config or {})
            except Exception as e:
                logger.error(f"❌ Node {node_name} failed: {e}")
                # Depending on requirements, we could break or continue
                continue
