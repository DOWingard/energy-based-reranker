"""Environment-variable contract. Secrets are read here and nowhere else.

Required variables are validated at the entry point of any process that needs them;
a missing required variable raises immediately with no silent default.
"""

from __future__ import annotations

import os


def require(name: str) -> str:
    """Return the value of an environment variable, or raise if it is absent.

    Absence includes an unset variable and an empty string, so a blank secret
    cannot pass as configured.
    """
    value = os.environ.get(name)
    if value is None or value == "":
        raise RuntimeError(f"missing env var: {name}")
    return value


def optional(name: str, default=None):
    """Return the value of a truly optional variable, or ``default`` if unset/empty."""
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value
