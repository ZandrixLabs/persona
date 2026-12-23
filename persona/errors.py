"""Fail-closed error categories for .dna verification.

Every refusal carries a stable category so callers (and the test harness)
can tell tampering apart from an owner change or a base mismatch instead
of getting one generic failure.
"""


class DnaError(Exception):
    category = "invalid_bundle"


class TamperedError(DnaError):
    category = "tampered"


class OwnerMismatchError(DnaError):
    category = "owner_mismatch"


class BaseMismatchError(DnaError):
    category = "base_mismatch"


class MissingKeyError(DnaError):
    category = "missing_key"


class RollbackError(DnaError):
    category = "rollback"


class ForkError(DnaError):
    category = "fork"


class InvalidBundleError(DnaError):
    category = "invalid_bundle"


class TierBlockedError(DnaError):
    category = "tier_blocked"
