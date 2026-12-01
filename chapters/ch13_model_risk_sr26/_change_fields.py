"""Field-level diffs and edits of a governance package and its risk policy, for ex06."""
from __future__ import annotations

import math
from typing import Any, Optional

from agentic_spine import RiskPolicy

from .governance_files import GovernancePackage

_ABSENT = object()


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        flat: dict[str, Any] = {}
        for key, value in obj.items():
            flat.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: obj}


def changed_fields(pkg_a: GovernancePackage, pol_a: RiskPolicy,
                   pkg_b: GovernancePackage, pol_b: Optional[RiskPolicy]) -> list[str]:
    """Dotted paths whose value differs, including fields added or removed; lists compare whole."""
    a = _flatten({**pkg_a.model_dump(mode="json"), "policy": pol_a.model_dump(mode="json")})
    b = _flatten({**pkg_b.model_dump(mode="json"), "policy": pol_b.model_dump(mode="json")})
    return sorted(path for path in a.keys() | b.keys() if a.get(path, _ABSENT) != b.get(path, _ABSENT))


def edit(pkg: GovernancePackage, path: str, value: Any) -> GovernancePackage:
    """Copy of the package with one dotted field replaced, re-validated."""
    data = pkg.model_dump()
    *parents, leaf = path.split(".")
    node = data
    for key in parents:
        node = node[key]
    node[leaf] = value
    return GovernancePackage.model_validate(data)


def horizon_days(horizon: str) -> float:
    """'12h', '1d', '2w' or '1y' in days; anything unparseable counts as unbounded."""
    units = {"h": 1 / 24, "d": 1.0, "w": 7.0, "y": 365.0}
    try:
        days = float(horizon[:-1]) * units[horizon[-1]]
    except (KeyError, ValueError, IndexError):
        return float("inf")
    return days if math.isfinite(days) and days >= 0 else float("inf")
