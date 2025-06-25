from .base import BaseReporter


class FlatReporter(BaseReporter):
    SECTION_TO_TITLE = {
        "env": "Environment Diff Report",
        "sys": "System Diff Report"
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

        indent = " " * 2
        for k, diff in section_data.items():
            self.logger.error(f"-- {k}")
            for path, val in diff.items():
                self.logger.error(f"{indent} - {path}: {val}")
