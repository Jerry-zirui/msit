from abc import ABC, abstractmethod
from typing import List
from msmodelslim.model.adapter_types import AdapterConfig

class SmoothInterface(ABC): 
    @abstractmethod
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        pass