"""Permissive data collection, licensing gate, audio prep, and manifest management."""

from .license_policy import (
    ALLOWED_LICENSES,
    BANNED_LICENSES,
    BANNED_SOURCE_TOKENS,
    LicenseDecision,
    PrivateOwnershipError,
    assert_private_only,
    canonicalize_license,
    evaluate_source_policy,
    validate_consent_sidecar,
    validate_manifest_record_license,
)

__all__ = [
    "ALLOWED_LICENSES",
    "BANNED_LICENSES",
    "BANNED_SOURCE_TOKENS",
    "LicenseDecision",
    "PrivateOwnershipError",
    "assert_private_only",
    "canonicalize_license",
    "evaluate_source_policy",
    "validate_consent_sidecar",
    "validate_manifest_record_license",
]
