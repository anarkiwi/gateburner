"""Policy violations that recovery handlers must never absorb."""


class PolicyViolation(Exception):
    """A stage broke its precision, placement or allocation contract."""


class PolicyTypeError(PolicyViolation, TypeError):
    """An array has a forbidden dtype or location."""


class PolicyRuntimeError(PolicyViolation, RuntimeError):
    """An operation is forbidden inside the stage."""


class PolicyMemoryError(PolicyViolation, MemoryError):
    """A stage exceeded its allocation ceiling."""
