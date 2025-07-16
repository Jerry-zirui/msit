from .base import BaseTraverser
from .simple import SimpleTraverser
from .source_map import SourceMappingTraverer


def get_traverser(collector):
    data = collector.collect()

    if isinstance(data, tuple):
        if not len(data) == 2:
            raise ValueError(f"Unknown data: {data}")

        lines, structure = data
        return SourceMappingTraverer(lines, structure)

    if isinstance(data, dict):
        return SimpleTraverser(data)

    raise ValueError(f"Unknown data type: {type(data).__name__}")
