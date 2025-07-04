import re
from functools import partial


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
