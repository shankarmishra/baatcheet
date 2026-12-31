"""Permissive audio source registry and license validation for Baatcheet-STT."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .license_policy import LicenseDecision, evaluate_source_policy
from .manifest import atomic_write_json

DEFAULT_REGISTRY_PATH = Path("data/registry/sources.json")


def default_preseeded_sources() -> list[dict[str, Any]]:
    """Return the canonical pre-seeded permissive sources per SPEC.md §4.1."""
    return [
        {
            "source_id": "indicvoices",
            "type": "hf_dataset",
            "repo_id": "ai4bharat/IndicVoices",
            "license": "CC-BY-4.0",
            "gated": True,
            "hf_account": "Shankar1162",
            "languages": ["hi", "hi-en"],
            "notes": "AI4Bharat IndicVoices (65h Hindi train, gated CC-BY-4.0).",
        },
        {
            "source_id": "shrutilipi",
            "type": "hf_dataset",
            "repo_id": "ai4bharat/Shrutilipi",
            "license": "CC-BY-4.0",
            "gated": True,
            "hf_account": "Shankar1162",
            "languages": ["hi"],
            "notes": "AI4Bharat Shrutilipi (~1,620h Hindi, gated CC-BY-4.0; card confirmation required).",
        },
        {
            "source_id": "rasa",
            "type": "hf_dataset",
            "repo_id": "ai4bharat/Rasa",
            "license": "CC-BY-4.0",
            "gated": True,
            "hf_account": "Shankar1162",
            "languages": ["hi"],
            "notes": "AI4Bharat Rasa (50.8h Hindi expressive TTS corpus, gated CC-BY-4.0).",
        },
        {
            "source_id": "syspin",
            "type": "external_dataset",
            "repo_id": "iisc_syspin_s1_0_corpus",
            "license": "CC-BY-4.0",
            "gated": False,
            "languages": ["hi", "hi-en"],
            "notes": "IISc SYSPIN S1.0 corpus (~54.9h/speaker, CC-BY-4.0).",
        },
        {
            "source_id": "youtube_cc_by",
            "type": "youtube_cc_by",
            "repo_id": "youtube_cc_by",
            "license": "CC-BY-YOUTUBE",
            "gated": False,
            "requires_per_url_license_check": True,
            "languages": ["hi", "hi-en"],
            "notes": "YouTube Creative Commons Attribution (reuse allowed, non-SA/non-NC verified via yt-dlp).",
        },
        {
            "source_id": "user_consented_hinglish",
            "type": "user_consent",
            "repo_id": "user_consented_hinglish",
            "license": "OWN-CONSENT-V3",
            "gated": False,
            "requires_consent_sidecar": True,
            "languages": ["hi", "hi-en"],
            "notes": "Direct user-consented Hinglish recordings with consent.json sidecar.",
        },
        {
            "source_id": "fleurs_hi_in",
            "type": "hf_dataset",
            "repo_id": "google/fleurs",
            "license": "CC-BY-4.0",
            "gated": False,
            "splits": ["train", "dev", "test"],
            "languages": ["hi"],
            "notes": "Google FLEURS Hindi (hi_in) human-transcribed speech corpus (non-gated CC-BY-4.0).",
        },
        {
            "source_id": "fleurs_en_us",
            "type": "hf_dataset",
            "repo_id": "google/fleurs",
            "license": "CC-BY-4.0",
            "gated": False,
            "splits": ["dev", "test"],
            "languages": ["en"],
            "notes": "Google FLEURS English (en_us) human-transcribed speech corpus (non-gated CC-BY-4.0).",
        },
        {
            "source_id": "spoken_digits_en_in",
            "type": "hf_dataset",
            "repo_id": "gradient-queen/spoken-digits-indian-english",
            "license": "CC0-1.0",
            "gated": False,
            "languages": ["en-IN"],
            "notes": "Indian English spoken digits 1-10 (CC0-1.0, non-gated zero-token corpus).",
        },
        {
            "source_id": "openslr28_rirs_noises",
            "type": "augmentation_bank",
            "repo_id": "https://www.openslr.org/resources/28/rirs_noises.zip",
            "url": "https://www.openslr.org/resources/28/rirs_noises.zip",
            "license": "Apache-2.0",
            "gated": False,
            "languages": ["non-speech"],
            "notes": "OpenSLR 28 Room Impulse Responses and Noises (Apache-2.0, strictly SLR28).",
        },
        {
            "source_id": "dns_noise",
            "type": "augmentation_bank",
            "repo_id": "humanify/DNS-Noise",
            "license": "CC-BY-4.0",
            "gated": False,
            "languages": ["non-speech"],
            "notes": "DNS Challenge background noise, RIR, and mic IR bank (CC-BY-4.0, non-gated).",
        },
    ]


@dataclass(frozen=True)
class RegistryValidationEntry:
    """Validation result for a single source entry in the registry."""

    source_id: str
    entry: dict[str, Any]
    decision: LicenseDecision


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Load source registry JSON; create pre-seeded file if missing."""
    target = Path(path)
    if not target.exists():
        payload = {
            "schema_version": "1.0",
            "private_ownership": "Baatcheet-STT",
            "m9_public_release": False,
            "sources": default_preseeded_sources(),
        }
        atomic_write_json(target, payload)
        return payload

    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("sources"), list):
        raise ValueError(f"Invalid source registry schema at {target}")
    return raw


def save_registry(registry: dict[str, Any], path: str | Path = DEFAULT_REGISTRY_PATH) -> Path:
    """Atomically persist the source registry JSON."""
    return atomic_write_json(path, registry)


def validate_source_entry(entry: dict[str, Any]) -> LicenseDecision:
    """Validate a registry entry against Baatcheet licensing policy."""
    source_id = str(entry.get("source_id") or "").strip()
    locators = [
        str(entry.get(field) or "").strip()
        for field in ("repo_id", "url", "source_url", "repo_or_url")
        if str(entry.get(field) or "").strip()
    ]
    raw_license = str(entry.get("license") or "").strip()
    source_type = str(entry.get("type") or "").strip().lower()

    # For registry-level validation of user_consented_hinglish, verify policy token + sidecar requirement
    if source_type == "user_consent" or raw_license.upper() in {"OWN-CONSENT-V3", "USER-CONSENT"}:
        if entry.get("requires_consent_sidecar") is not True:
            return LicenseDecision(
                allowed=False,
                canonical_license=raw_license.upper() or "OWN-CONSENT-V3",
                reason="user_consent_source_must_require_consent_sidecar",
                matched_rules=("registry_consent_requirement",),
            )
        last_decision: LicenseDecision | None = None
        for locator in locators or [""]:
            decision = evaluate_source_policy(
                source_id=source_id,
                repo_or_url=locator,
                raw_license=raw_license,
                consent_id="__registry_placeholder__",
                consent_sidecar={
                    "consent_id": "__registry_placeholder__",
                    "commercial_ai_training": True,
                    "withdrawal_supported": True,
                },
            )
            if not decision.allowed:
                return decision
            last_decision = decision
        assert last_decision is not None
        return last_decision

    last_decision = None
    for locator in locators or [""]:
        decision = evaluate_source_policy(
            source_id=source_id,
            repo_or_url=locator,
            raw_license=raw_license,
        )
        if not decision.allowed:
            return decision
        last_decision = decision
    assert last_decision is not None
    return last_decision


def validate_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> tuple[list[RegistryValidationEntry], list[RegistryValidationEntry]]:
    """Validate all entries in the registry and return (approved, rejected)."""
    registry = load_registry(path)
    approved: list[RegistryValidationEntry] = []
    rejected: list[RegistryValidationEntry] = []
    for entry in registry.get("sources", []):
        source_id = str(entry.get("source_id") or "unknown")
        decision = validate_source_entry(entry)
        item = RegistryValidationEntry(source_id=source_id, entry=entry, decision=decision)
        if decision.allowed:
            approved.append(item)
        else:
            rejected.append(item)
    return approved, rejected


def get_source(source_id: str, path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any] | None:
    """Return a source entry by source_id, or None if not found."""
    registry = load_registry(path)
    target = source_id.strip().lower()
    for entry in registry.get("sources", []):
        if str(entry.get("source_id") or "").strip().lower() == target:
            return entry
    return None
