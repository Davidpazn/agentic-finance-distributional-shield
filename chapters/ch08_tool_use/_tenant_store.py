"""Chapter 8, helper for ex08 (Design Principle, State Isolation for Long-Running Agents): a per-tenant store.

Not a runnable example. An HMAC under a per-tenant key k_i gives integrity and keyed separation only: the
stored blob is plain JSON, so confidentiality at rest (the Principle's encryption) is not shown.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

MASTER_KEY = b"illustrative-master-key-not-a-secret"  # illustrative, not from the text


class TenantStore:
    """Per-tenant state with an integrity seal under k_i. The blob is stored in clear, so confidentiality at rest
    is not shown, and callers are self-declared; other tenants can neither read nor write through this API."""
    def __init__(self) -> None:
        self.at_rest: dict[str, tuple[bytes, str]] = {}  # whoever can reach the disk can edit this

    @staticmethod
    def key(tenant: str) -> bytes:
        """k_i, derived per tenant and distinct from every other k_j."""
        return hmac.new(MASTER_KEY, tenant.encode(), hashlib.sha256).digest()

    def put(self, caller: str, tenant: str, state: dict[str, Any]) -> None:
        """Write state, signals and timers included: only the owner may (temporal isolation)."""
        if caller != tenant:
            raise PermissionError(f"{caller} may not write {tenant}")
        blob = json.dumps(state, sort_keys=True).encode()
        self.at_rest[tenant] = (blob, hmac.new(self.key(tenant), blob, hashlib.sha256).hexdigest())

    def get(self, caller: str, tenant: str) -> dict[str, Any]:
        """Memory isolation: only the owner reads, and only if the seal verifies under k_owner."""
        if caller != tenant:
            raise PermissionError(f"{caller} may not read {tenant}")
        blob, tag = self.at_rest[tenant]
        if not hmac.compare_digest(tag, hmac.new(self.key(tenant), blob, hashlib.sha256).hexdigest()):
            raise ValueError("seal does not verify")
        return json.loads(blob)
