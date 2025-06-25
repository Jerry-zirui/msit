from abc import ABC, abstractmethod


class BaseComparator(ABC):
    @abstractmethod
    def compare(self, path_to_data, section_name):
        pass
    
    def all_values_equal(self, values, all_paths) -> bool:
        ref_value = next(iter(values.values()))
        
        return all(
            path in values and values[path] == ref_value
            for path in all_paths
        )
