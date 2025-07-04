import re
import bisect
import json
import yaml
from functools import partial


def foo(path_1, path_2):
    class ExpandError(Exception):
        def __init__(self, expr):
            self.expr = expr
            super().__init__(f"Cannot expand {expr}")


    class MacroExpander:
        DOT = "."
        VAR_REGEX = re.compile(r"\$\{([\w_.\[\]]+?)\}")

        @classmethod
        def expand(cls, expr, context, visited_path):
            if isinstance(expr, dict):
                return {k: cls.expand(v, context, visited_path) for k, v in expr.items()}
            elif isinstance(expr, list):
                return [cls.expand(item, context, visited_path) for item in expr]
            elif isinstance(expr, str):
                full_path = cls.VAR_REGEX.sub(partial(cls._expand_var, context=context, visited_path=visited_path), expr)
                return full_path
            else:
                return expr

        @classmethod
        def _expand_var(cls, match_object: re.Match, context, visited_path):
            path = match_object.group(1)
            if not path or path.replace(cls.DOT, "") == "":
                raise ExpandError(path)

            full_path = cls._build_full_path(path, context)
            if full_path not in visited_path:
                raise ExpandError(full_path)

            val = visited_path[full_path]

            return f"{type(val).__name__}({val})"


        @classmethod
        def _build_full_path(cls, path: str, context: str) -> str:
            if path.startswith(cls.DOT):
                base_parts = context.split(cls.DOT) if context else []
                i = 0
                while i < len(path) and path[i] == cls.DOT:
                    if base_parts:
                        base_parts.pop()
                    else:
                        raise ExpandError(path)
                    i += 1
                remaining = path[i:]
                if remaining:
                    base_parts.append(remaining)
                return cls.DOT.join(base_parts)
            else:
                return path

    total_lines = []
    structure = {}
    stack = []
    depth = 0

    with open(path_1, 'r', encoding='utf-8') as f:
        for lineno, line in enumerate(f):
            line = line.rstrip('\n')
            total_lines.append(line)

            if not line.strip():
                continue

            prev_depth = depth
            for ch in line:
                if ch in '{[':
                    depth += 1
                elif ch in '}]':
                    depth -= 1

            if prev_depth != depth:
                structure[lineno] = depth
                # Update stack while reading
                if not stack or depth > structure[stack[-1]]:
                    stack.append(lineno)
                elif depth < structure[stack[-1]]:
                    stack.pop()

    max_line = len(total_lines) - 1
    forward_list = [[] for _ in range(max_line + 1)]
    backward_list = [[] for _ in range(max_line + 1)]

    # Forward pass
    stack = []
    for l in range(max_line + 1):
        if l in structure:
            depth = structure[l]
            if not stack or depth > structure[stack[-1]]:
                stack.append(l)
            elif depth < structure[stack[-1]]:
                stack.pop()
            forward_list[l] = stack.copy()

    # Backward pass
    stack = []
    for l in range(max_line, -1, -1):
        if l in structure:
            depth = structure[l]
            if not stack or depth > structure[stack[-1]]:
                stack.append(l)
            elif depth < structure[stack[-1]]:
                stack.pop()
                stack[-1] = l
            backward_list[l] = stack.copy()


    prev = []
    for i, l in enumerate(forward_list):
        if not l:
            forward_list[i] = prev
        else:
            prev = l
    prev = []
    for i, l in enumerate(backward_list):
        if not l:
            backward_list[i] = prev
        else:
            prev = l


    data = json.loads("\n".join(total_lines))
    rules = yaml.safe_load(open(path_2))
    visited_path = dict()

    key_map = {}
    def traverse(data, path="", current_line=0):
        if isinstance(data, dict):
            for k, v in data.items():
                new_path = path + "." + k if path else k
                found = False
                for line_idx in range(current_line, len(total_lines)):
                    cur = total_lines[line_idx]
                    m = re.search(rf'\s*"{(re.escape(k))}"\s*:', cur)
                    if m:
                        start_col = m.start(0) + len(m.group(0).split('"')[0])
                        key_map[new_path] = (line_idx, start_col, start_col + len(k))
                        found = True
                        break
                if not found:
                    raise ValueError

                visited_path[new_path] = v
                traverse(v, new_path, line_idx + 1)
        elif isinstance(data, list):
            for i, v in enumerate(data):
                new_path = path + f"[{i}]" if path else f"[{i}]"
                visited_path[new_path] = v  
                traverse(v, new_path, current_line)


    traverse(data)


    errors = []

    from msprechecker.core.validators import get_validator
    from msprechecker.core.utils import Compiler


    def check_rule(rule, path, errors):
        expect = rule['expected']
        actual = visited_path[path]
        validator = get_validator(expect['type'])
        expected_value = expect['value']
        try:
            expanded_value = MacroExpander.expand(expected_value, path, visited_path)
        except ExpandError as e:
            errors.append({
                "path": path,
                "actual": actual,
                "expected": expected_value,
                "reason": str(e)
            })
            return

        evaluated_value = Compiler.compile(expanded_value)
        reason = rule.get('reason', '')
        severity = rule.get('severity', 'NOK')

        if not validator.validate(actual, evaluated_value):
            errors.append({
                'path': path,
                'error': reason,
                'expected': evaluated_value,
                'actual': actual,
                'severity': severity,
                'reason': reason
            })


    def validate_node(rules, path, errors):
        if isinstance(rules, dict) and 'expected' in rules:
            check_rule(rules, path, errors)
            return

        if isinstance(rules, dict):
            for k, v in rules.items():
                new_path = path + "." + k if path else k
                if new_path not in visited_path:
                    if 'expected' in v:
                        expected = v['expected']
                        expected_value = expected['value']
                        reason = v['reason']
                        severity = v['severity']
                    else:
                        reason = "Need exists"
                        severity = "high"
                    errors.append({
                        "path": new_path,
                        "actual": "missing",
                        "expected": "exists",
                        "reason": reason,
                        "severity": severity,
                    })
                    continue
                validate_node(v, new_path, errors)

        elif isinstance(rules, list):
            for i, v in enumerate(rules):
                new_path = path + f"[{i}]" if path else f"[{i}]"
                if new_path not in visited_path:
                    errors.append({
                        "path": new_path,
                        "actual": "missing",
                        "expected": "exists",
                    })
                    continue
                validate_node(v, new_path, errors)


    validate_node(rules, "", errors)

    shown = set()
    sorted_map = sorted(key_map)

    lineno_to_error = {}

    count = 1
    for error in errors:
        path = error['path']
        if path in key_map:
            lineno, start_col, end_col = key_map[path]
            shown.add(lineno)
            shown.update(forward_list[lineno])
            shown.update(backward_list[lineno])
        else:
            path_pos = bisect.bisect(sorted_map, path)
            nearest_path = sorted_map[path_pos]
            lineno, start_col, end_col = key_map[nearest_path]
            shown.update(forward_list[lineno])
            shown.update(backward_list[lineno])
            lineno += count / len(errors)
            shown.add(lineno)
            count += 1

        actual = error['actual']
        expected = error['expected']
        reason = error.get('reason', "no reason")
        severity = error.get('severity', 'high')

        lineno_to_error[lineno] = dict(
            path=path.split('.')[-1],
            actual=actual,
            expected=expected,
            reason=reason,
            severity=severity,
            start_col=start_col,
            end_col=end_col
        )
    COLOR_RESET = "\033[0m"
    COLOR_RED = "\033[91m"
    COLOR_GREEN = "\033[92m"
    COLOR_YELLOW = "\033[93m"
    COLOR_BLUE = "\033[94m"
    COLOR_CYAN = "\033[96m"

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
                print(f"{COLOR_CYAN}?:{COLOR_RESET}", f"{' ' * (start_col + 1)}", f'"{path}":', f"{actual},", f"[{severity}]", "<---", f"{reason}")
            else:
                print(f"{lineno + 1}:", total_lines[lineno], f"[{severity}]", "<---", f"{reason}")
            marker = ' ' * (start_col + 1) + COLOR_RED + '^' * (end_col - start_col) + COLOR_RESET
            print(f"     {marker}")
        else:
            print(f"{lineno + 1}:", total_lines[lineno])
