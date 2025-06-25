from collections import defaultdict

from .base import BaseComparator


class DefaultComparator(BaseComparator):
    def compare(self, path_to_data, section_name):
        section_diff = defaultdict(dict)
            
        for path, data in path_to_data.items():
            section_data = data.get(section_name, {})
            for key, value in section_data.items():
                section_diff[key][path] = value

        return {
            k: {
                file_path: section_diff[k].get(file_path, "Not Set")
                for file_path in path_to_data
            }
            for k in sorted(section_diff)
            if not self.all_values_equal(section_diff[k], path_to_data)
        }
