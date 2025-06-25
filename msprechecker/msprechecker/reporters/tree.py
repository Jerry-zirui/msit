import json

from .base import BaseReporter


class TreeReporter(BaseReporter):
    SECTION_TO_TITLE = {
        "ascend": "Ascend Diff Report",
        "conf": "Config Diff Report"
    }

    def report(self, data, section_name):
        if section_name not in self.SECTION_TO_TITLE:
            raise ValueError(
                f"'section_name' expected to be {set(self.SECTION_TO_TITLE)}. "
                f"Got {section_name} instead."
            )

        self.print_title(self.SECTION_TO_TITLE[section_name])

        section_data = data.get(section_name, {})
        if not section_data:
            self.logger.error("There is no difference found.")
            return

        for sub_config_name, diff_data in section_data.items():
            self.print_title(sub_config_name, '-')
            self.logger.error(json.dumps(diff_data, indent=2))
