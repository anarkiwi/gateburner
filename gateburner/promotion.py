"""Infer NumPy promotions from source without evaluating user expressions."""

import ast

import numpy as np

_BINARY = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.MatMult: np.matmul,
    ast.Div: np.divide,
    ast.FloorDiv: np.floor_divide,
    ast.Pow: np.power,
    ast.Mod: np.remainder,
}
_SCALARS = (int, float, complex)
_TYPES = {
    key: np.dtype(key)
    for key in (
        "int int8 int16 int32 int64 uint8 uint16 uint32 uint64 "
        "float16 float32 float64 complex64 complex128 i4 i8 f2 f4 f8 c8 c16"
    ).split()
}
_LAYOUT = {"copy", "flatten", "ravel", "reshape", "squeeze", "transpose", "repeat"}
_CONSTRUCT = {"array", "asarray", "asanyarray", "full"}
_BLOCK = (ast.For, ast.While, ast.Try, ast.Match, ast.AsyncFor)
_MATH = {"numpy.pi", "numpy.e", "math.pi", "math.e"}
_REDUCTIONS = {"sum", "cumsum", "mean"}


def _wide(dtype):
    return isinstance(dtype, np.dtype) and (
        dtype.kind == "f"
        and dtype.itemsize > 4
        or dtype.kind == "c"
        and dtype.itemsize > 8
    )


def _binary(op, args):
    """Pure Python scalar expressions stay weak in mixed NumPy operations."""
    if op is np.divide:
        args = (*args, float)
    return max(args, key=_SCALARS.index)


class _Types(ast.NodeVisitor):
    """Follow known dtypes across straight-line assignments within a scope."""

    def __init__(self, names, casts):
        self.names = names
        self.casts = casts
        self.values = {}
        self.issues = []

    # pylint: disable=invalid-name
    def generic_visit(self, node):
        if isinstance(node, _BLOCK):
            before = self.values.copy()
            super().generic_visit(node)
            self.values = {k: v for k, v in before.items() if self.values.get(k) is v}
        else:
            super().generic_visit(node)

    def visit_If(self, node):
        """Only retain values that agree across both paths."""
        self.visit(node.test)
        other = self.values.copy()
        for child in node.body:
            self.visit(child)
        body, self.values = self.values, other
        for child in node.orelse:
            self.visit(child)
        self.values = {k: v for k, v in body.items() if self.values.get(k) is v}

    def visit_FunctionDef(self, node):
        """Do not assume argument types based on a name in a parent scope."""
        outer, self.values = self.values, {}
        self.generic_visit(node)
        self.values = outer

    visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef

    def visit_Assign(self, node):
        """Propagate through assignments, forgetting redefinitions."""
        dtype = self.visit(node.value) if node.value else None
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                self.values[target.id] = dtype
            elif isinstance(target, (ast.Tuple, ast.List)):
                unique = (
                    isinstance(node.value, ast.Call)
                    and self.names[node.value.func] == "numpy.unique"
                )
                for index, part in enumerate(target.elts):
                    if isinstance(part, ast.Name):
                        self.values[part.id] = (
                            np.dtype(int) if unique and index else None
                        )
            else:
                self.visit(target)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def visit_Name(self, node):
        """Look up local variables and imported mathematical constants."""
        if not isinstance(node.ctx, ast.Load):
            self.values.pop(node.id, None)
            return None
        if self.names.get(node) in _MATH:
            return float
        return self.values.get(node.id)

    def visit_Attribute(self, node):
        """Shape and transpose have well-defined indexing and dtype rules."""
        dtype = self.visit(node.value)
        if (
            node.attr in {"tiny", "eps", "max", "min"}
            and isinstance(node.value, ast.Call)
            and self.names[node.value.func] == "numpy.finfo"
            and node.value.args
        ):
            arg = node.value.args[0]
            if self.names.get(arg) == "float":
                return self._result(node, "finfo", (), np.dtype(float))
        if node.attr == "size":
            return int
        if node.attr == "T":
            return dtype
        if node.attr in {"real", "imag"} and dtype == np.dtype("complex64"):
            return np.dtype("float32")
        return float if self.names.get(node) in _MATH else None

    def visit_Subscript(self, node):
        """Slicing retains an array's dtype."""
        self.visit(node.slice)
        dtype = self.visit(node.value)
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            return int
        return dtype

    def visit_Constant(self, node):
        """Keep literal types weak until combined with a NumPy value."""
        kind = type(node.value)
        return kind if kind in _SCALARS else None

    def visit_UnaryOp(self, node):
        """A leading sign leaves a literal or array dtype unchanged."""
        dtype = self.visit(node.operand)
        return dtype if isinstance(node.op, (ast.USub, ast.UAdd)) else None

    def _result(self, node, op, args, result):
        if _wide(result) and not any(map(_wide, args)):
            self.issues.append((node, "implicit double promotion", f"numpy.{op}"))
        return result

    def _ufunc(self, node, op, args, name=None):
        if len(args) != op.nin or op.nout != 1 or None in args:
            return None
        try:
            result = op.resolve_dtypes((*args, None))[-1]
        except (TypeError, ValueError):
            return None
        return self._result(node, name or op.__name__, args, result)

    def visit_BinOp(self, node):
        """Resolve arithmetic using NumPy's ufunc dispatch rules."""
        args = self.visit(node.left), self.visit(node.right)
        op = _BINARY.get(type(node.op))
        if op is None or None in args:
            return None
        if all(isinstance(arg, type) for arg in args):
            return _binary(op, args)
        return self._ufunc(node, op, args)

    def visit_Call(self, node):
        """Follow explicit casts, NumPy constructors, layout and ufunc calls."""
        owner = (
            self.visit(node.func.value)
            if isinstance(node.func, ast.Attribute)
            else None
        )
        args = [self.visit(arg) for arg in node.args]
        for keyword in node.keywords:
            self.visit(keyword.value)
        module, _, op = self.names[node.func].rpartition(".")
        if node in self.casts:
            return _TYPES.get(self.casts[node])
        if op in _REDUCTIONS and (module != "numpy" or args):
            return self._reduce(node, op, args[0] if module == "numpy" else owner)
        if module == "numpy":
            return self._numpy(node, op, args)
        if op in _LAYOUT:
            return owner
        return {"len": int, "float": float, "complex": complex, "int": int}.get(
            self.names[node.func]
        )

    def _reduce(self, node, op, dtype):
        if not isinstance(dtype, np.dtype):
            return None
        if op == "mean" and dtype.kind in "iub":
            return self._result(node, op, (dtype,), np.dtype(float))
        if op == "mean":
            return dtype
        return np.ufunc.resolve_dtypes(np.add, (None, dtype, None), reduction=True)[-1]

    def _numpy(self, node, op, args):
        target = vars(np).get(op)
        if isinstance(target, np.ufunc):
            return self._ufunc(node, target, args)
        if op in _LAYOUT and args:
            return args[0]
        if op == "arange" and 0 < len(args) <= 3 and None not in args:
            result = np.result_type(int, *args)
            return self._result(node, op, args, result)
        if op in _CONSTRUCT and args:
            arg = node.args[-1]
            if (
                isinstance(arg, (ast.List, ast.Tuple))
                and arg.elts
                and all(
                    isinstance(item, ast.Constant) and isinstance(item.value, int)
                    for item in arg.elts
                )
            ):
                args[-1] = int
            return np.dtype(args[-1]) if args[-1] is not None else None
        if op == "where" and len(args) == 3 and None not in args[1:]:
            return self._ufunc(node, np.add, args[1:], "where")
        return _TYPES.get(op)


def findings(tree, names, casts):
    """Return locations where arithmetic creates a wide intermediate."""
    visitor = _Types(names, casts)
    visitor.visit(tree)
    return visitor.issues
