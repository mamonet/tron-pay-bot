# local-ai-stack/agent/tools.py
"""Small tool registry: name -> callable(str) -> str."""

import ast
import operator


_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expr):
    """Safe arithmetic eval, no names/calls."""
    tree = ast.parse(expr, mode="eval")
    return str(_eval(tree.body))


def search(query):
    """Stub search. Swap for a real index/web call."""
    return f"[no results for {query!r}; search backend not configured]"


REGISTRY = {
    "calculator": calculator,
    "search": search,
}


def run_tool(name, arg):
    if name not in REGISTRY:
        return f"[unknown tool {name!r}, available: {', '.join(REGISTRY)}]"
    try:
        return REGISTRY[name](arg)
    except Exception as e:
        return f"[tool {name} error: {e}]"
