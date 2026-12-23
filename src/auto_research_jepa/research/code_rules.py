"""Which code the agent may write. Violations are rejected before any training."""

import ast

ALLOWED_IMPORTS = {
    "torch",
    "numpy",
    "math",
    "random",
    "time",
    "copy",
    "itertools",
    "functools",
    "collections",
    "dataclasses",
    "contextlib",
    "typing",
    "__future__",
}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "__builtins__", "globals", "getattr", "vars"}
BANNED_ATTRIBUTES = {"load", "hub", "fromfile", "memmap", "genfromtxt", "loadtxt"}


def check_code(code):
    """
    Return why a candidate breaks the rules, or None. This catches shortcuts, it is not a
    sandbox: run the loop on a machine where you would also run the agent's code by hand.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "train" for n in tree.body):
        return "train.py does not define train(task)"
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "."]
        for name in names:
            if name.split(".")[0] not in ALLOWED_IMPORTS:
                return f"import of {name} is not allowed"
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"use of {node.id} is not allowed"
        if isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRIBUTES:
                return f"use of .{node.attr} is not allowed"
            if node.attr.startswith("_") and isinstance(node.value, ast.Name) and node.value.id == "task":
                return f"access to task.{node.attr} is not allowed"
    return None
