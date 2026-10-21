"""Raise explicit errors when an experiment's required conditions are unmet.

Callers supply an already-evaluated condition, a message and optionally an
exception type. ``require`` returns normally when the condition is true and
raises otherwise. Unlike Python's ``assert``, this check remains active under
optimized execution. The caller defines each scientific or workflow condition;
this helper does not inspect inputs or establish coverage on its own.
"""


def require(condition: object, message: str, *, error: type[Exception] = ValueError) -> None:
    """Raise if a caller-supplied scientific or workflow condition is false.

    Parameters
    ----------
    condition : object
        Required invariant, evaluated by the caller.
    message : str
        Reason the invariant is required.
    error : type of Exception
        Exception type to raise when the condition is false.
    """
    if not condition:
        raise error(message)
