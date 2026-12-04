"""The six ``register_*`` registries: what an author puts in place of a term's own
function, command, action apply or actuator law, by name, and which names a build has
looked up, so a registration no term looks up is reported rather than silently unused."""

from __future__ import annotations

import difflib
import warnings
from typing import Any, TypeVar

_V = TypeVar("_V")

_REGISTRIES: list[Registry[Any]] = []


class Registry(dict[str, _V]):
    """One ``register_*`` function's names, each to what the build uses in its place.

    The build reads a name through :meth:`lookup`, which keeps the names it found and
    missed for :func:`warn_unused`.
    """

    def __init__(self, register: str, keyed_by: str) -> None:
        super().__init__()
        self.register = register
        self.keyed_by = keyed_by
        self._builtin: dict[str, _V] = {}
        self._found: set[str] = set()
        self._missed: set[str] = set()
        self._warned: set[str] = set()
        _REGISTRIES.append(self)

    def builtin(self, name: str, value: _V) -> None:
        """Register mjswan's own *value*, which a build that leaves it unused is not
        warned about."""
        self[name] = value
        self._builtin[name] = value

    def lookup(self, name: str) -> _V | None:
        """What *name* is registered to, or ``None``."""
        if name in self:
            self._found.add(name)
            return self[name]
        self._missed.add(name)
        return None

    def unused(self) -> list[str]:
        """The names an author registered and no lookup has found."""
        return [
            name
            for name, value in self.items()
            if name not in self._found and self._builtin.get(name) is not value
        ]


def resolve(
    func: Any, term_name: str | None, registry: Registry[Any], binding: type
) -> Any:
    """*func*, or its registered override: by function name, else by term name, which
    also covers a closure, registrable only by its dict key."""
    if isinstance(func, binding):
        return func
    for name in (getattr(func, "__name__", None), term_name):
        if name and (found := registry.lookup(name)) is not None:
            return found
    return func


def warn_unused() -> None:
    """Warn once for each registration no term has looked up, in this build or an
    earlier one: the registries are the process's, so a name meant for a later build
    is reported too unless it is registered after this one."""
    for registry in _REGISTRIES:
        for name in registry.unused():
            if name in registry._warned:
                continue
            registry._warned.add(name)
            close = difflib.get_close_matches(name, sorted(registry._missed), n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            warnings.warn(
                f"mjswan.{registry.register}({name!r}, ...) is unused: no term of this "
                f"build or an earlier one looked it up ({registry.keyed_by}).{hint} If "
                "it is meant for a later build, register it after this one.",
                category=RuntimeWarning,
                stacklevel=2,
            )


__all__ = ["Registry", "resolve", "warn_unused"]
