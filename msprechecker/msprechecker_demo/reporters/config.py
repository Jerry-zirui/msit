import bisect
from .base import BaseReporter


class ConfigReporter(BaseReporter):
    COLOR_RESET = "\033[0m"
    COLOR_RED = "\033[91m"
    COLOR_GREEN = "\033[92m"
    COLOR_YELLOW = "\033[93m"
    COLOR_BLUE = "\033[94m"
    COLOR_CYAN = "\033[96m"

    def __init__(self, checker):
        super().__init__()
        self.checker = checker
        self.lines = checker.lines
        self.structure = checker.structure
        self.key_map = checker.key_map
        self.errors = checker.errors

    def _prepare_error_locations(self):
        max_line = len(self.lines) - 1
        forward_list = [[] for _ in range(max_line + 1)]
        backward_list = [[] for _ in range(max_line + 1)]

        # Forward pass
        stack = []
        for l in range(max_line + 1):
            if l in self.structure:
                depth = self.structure[l]
                if not stack or depth > self.structure[stack[-1]]:
                    stack.append(l)
                elif depth < self.structure[stack[-1]]:
                    stack.pop()
                forward_list[l] = stack.copy()

        # # Backward pass
        # stack = []
        # for l in range(max_line, -1, -1):
        #     if l in self.structure:
        #         depth = self.structure[l]
        #         if not stack or depth > self.structure[stack[-1]]:
        #             stack.append(l)
        #         elif depth < self.structure[stack[-1]]:
        #             stack.pop()
        #             stack[-1] = l
        #         backward_list[l] = stack.copy()

        prev = []
        for i, l in enumerate(forward_list):
            if not l:
                forward_list[i] = prev
            else:
                prev = l
        # prev = []
        # for i, l in enumerate(backward_list):
        #     if not l:
        #         backward_list[i] = prev
        #     else:
        #         prev = l

        return forward_list# , backward_list

    def _map_errors_to_lines(self, forward_list):#, backward_list):
        shown = set()
        sorted_map = sorted(self.key_map)
        lineno_to_error = {}

        count = 1
        for error in self.errors:
            path = error.path
            if path in self.key_map:
                lineno, start_col, end_col = self.key_map[path]
                shown.add(lineno)
                shown.update(forward_list[lineno])
                # shown.update(backward_list[lineno])
            else:
                path_pos = bisect.bisect_left(sorted_map, path)
                nearest_path = sorted_map[path_pos - 1] if path_pos > 0 else sorted_map[0]
                lineno, start_col, end_col = self.key_map[nearest_path]
                shown.update(forward_list[lineno])
                # shown.update(backward_list[lineno])
                lineno += count / len(self.errors)
                shown.add(lineno)
                count += 1

            lineno_to_error[lineno] = {
                'path': path.split('.')[-1],
                'actual': error.actual,
                'expected': error.expected,
                'reason': error.reason,
                'severity': error.severity,
                'start_col': start_col,
                'end_col': end_col
            }
        
        return shown, lineno_to_error

    def report(self):
        forward_list = self._prepare_error_locations()# , backward_list = self._prepare_error_locations()
        shown, lineno_to_error = self._map_errors_to_lines(forward_list)#, backward_list)

        for lineno in sorted(shown):
            if lineno in lineno_to_error:
                error_info = lineno_to_error[lineno]
                path = error_info['path']
                actual = error_info['actual']
                reason = error_info['reason']
                severity = error_info['severity']
                start_col = error_info['start_col']
                end_col = error_info['end_col']

                if isinstance(lineno, float):
                    self.logger.error(f'{self.COLOR_CYAN}?:{self.COLOR_RESET} {" " * (start_col + 1)} "{path}": {actual} {severity} <--- {reason}')
                else:
                    print(f"{lineno + 1}: {self.lines[lineno]} {severity} <--- {reason}")

                marker = ' ' * (start_col + 1) + self.COLOR_RED + '^' * (end_col - start_col) + self.COLOR_RESET
                self.logger.error(f"     {marker}")
            else:
                self.logger.error(f"{lineno + 1}: {self.lines[lineno]}")
