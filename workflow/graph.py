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
            except Exception as exc:
                logger.exception("Workflow node %s failed", node_name)
                raise RuntimeError(f"Workflow failed at node: {node_name}") from exc
