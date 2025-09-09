import functools
import logging
from typing import Callable, Any, Optional

import torch
import torch.fx as fx
from torch._dynamo.backends.common import aot_autograd

from .. import config

from . import patterns
from .passes.lift_quant_pass import LiftCombineQuantPass

logger = logging.getLogger(__name__)


def apply_quantization_passes(graph: fx.GraphModule):
    GraphTransformObserver = functools.partial(
        torch.fx.passes.graph_transform_observer.GraphTransformObserver,
        subsystem="quantization_passes",
        log_url=config.compilation.debug.graph_log_url,
    )
    if config.compilation.passes.enable_life_combine_quant:
        GraphTransformObserver(graph, "life_combine_quant_pass").apply_gm_pass(
            LiftCombineQuantPass()
        )

def apply_pattern_match_passes(graph: fx.GraphModule):
    patterns.lazy_init()
    GraphTransformObserver = functools.partial(
        torch.fx.passes.graph_transform_observer.GraphTransformObserver,
        subsystem="pattern_match_passes",
        log_url=config.compilation.debug.graph_log_url,
    )
    for i, pattern_match_pass in enumerate(patterns.all_passes):
        GraphTransformObserver(graph, f"pattern_match_pass_{i}").apply_gm_pass(
            pattern_match_pass
        )


class AotCompiler:
    def compile(
        self,
        gm: fx.GraphModule,
        example_inputs,
        **kwargs,
    ) -> tuple[Callable, Optional[Any]]:
        def compile_inner(fx_graph, inputs):
            logger.debug("Initial FXGraph: ")
            logger.debug(fx_graph.print_readable(print_output=False))
            apply_quantization_passes(fx_graph)
            logger.debug("FXGraph after quantization passes:")
            logger.debug(fx_graph.print_readable(print_output=False))
            apply_pattern_match_passes(fx_graph)
            logger.debug("FXGraph after pattern match passes:")
            logger.debug(fx_graph.print_readable(print_output=False))
            return fx_graph

        # Use AOT Autograd to handle the forward compilation.
        return aot_autograd(fw_compiler=compile_inner)(gm, example_inputs), None


class CompilerBackend:
    """
    The compilation backend for 'torch.compile'.
    It is used to process the FX graph and perform custom operation fusing etc.
    """
    def __init__(self):
        self.compiler = AotCompiler()
        patterns.lazy_init()

    def __call__(self, graph: fx.GraphModule, example_inputs) -> Callable:
        """
        Process the FX graph and perform custom operation fusing.

        Args:
            graph (fx.Graph): The FX graph to be processed.
            example_inputs (optional): Example inputs for the graph.

        Returns:
            fx.Graph: The processed FX graph with custom operation fusing applied.
        """
        graph, _ = self.compiler.compile(graph, example_inputs)
        return graph
