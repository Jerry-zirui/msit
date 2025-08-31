import functools
from typing import Callable

import torch
import torch.fx as fx

from .. import config

from ..utils import init_logger
from . import patterns

logger = init_logger(__name__)


class CompilerBackend:
    """
    The compilation backend for 'torch.compile'.
    It is used to process the FX graph and perform custom operation fusing etc.
    """

    def __call__(self, graph: fx.GraphModule, example_inputs) -> Callable:
        """
        Process the FX graph and perform custom operation fusing.

        Args:
            graph (fx.Graph): The FX graph to be processed.
            example_inputs (optional): Example inputs for the graph.

        Returns:
            fx.Graph: The processed FX graph with custom operation fusing applied.
        """
        GraphTransformObserver = functools.partial(
            torch.fx.passes.graph_transform_observer.GraphTransformObserver,
            subsystem="pattern_match_passes",
            log_url=config.compilation.debug.graph_log_url,
        )
        for i, pattern_match_pass in enumerate(patterns.all_passes):
            GraphTransformObserver(graph, f"pattern_match_pass_{i}").apply_gm_pass(
                pattern_match_pass
            )

        return graph
