"""Clean-room licensing, consent, and private-ownership policy gate for Baatcheet-STT."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Iterable
import urllib.parse

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-4.0",
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "CC-BY-YOUTUBE",
        "OWN-CONSENT-V3",
        "USER-CONSENT",
    }
)

BANNED_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-SA",
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "GPL",
        "GPL-2.0",
        "GPL-3.0",
        "AGPL",
        "AGPL-3.0",
        "CC-BY-NC",
        "CC-BY-NC-3.0",
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA",
        "CC-BY-NC-SA-4.0",
        "CC-BY-NC-ND",
        "CC-BY-NC-ND-4.0",
        "ACADEMIC-ONLY",
        "NON-COMMERCIAL",
        "PROPRIETARY-COMPETITOR-OUTPUT",
        "TEST-FIXTURE-ONLY",
    }
)

BANNED_SOURCE_TOKENS: frozenset[str] = frozenset(
    {
        "mucs_hinglish",
        "mucs-hinglish",
        "slr104",
        "openslr.org/104",
        "openslr.org/resources/104",
        "espeak_ng",
        "espeak-ng",
        "hiacc",
        "zenodo.org/records/15551669",
        "pmc12329218",
        "gram_vaani",
        "gram-vaani",
        "slr118",
        "openslr.org/118",
        "openslr.org/resources/118",
        "gemini",
        "gemini_api_output",
        "ai.google.dev",
        "sarvam",
        "sarvam_api_output",
        "sarvam.ai",
        "indic_transcribe_core",
        "indic-transcribe-core",
        "bodhan-ai/indic-transcribe-core",
    }
)

_BANNED_SOURCE_URL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openslr_104", re.compile(r"openslr\.org/(?:resources/)?104(?:[/?#\s._-]|$)", re.IGNORECASE)),
    ("openslr_118", re.compile(r"openslr\.org/(?:resources/)?118(?:[/?#\s._-]|$)", re.IGNORECASE)),
    ("slr_104_118", re.compile(r"(?<![a-z0-9])(?:open)?slr[-_\s/]*(?:104|118)(?![0-9])", re.IGNORECASE)),
    ("hiacc_zenodo", re.compile(r"zenodo\.org/records?/15551669\b", re.IGNORECASE)),
    ("hiacc_doi", re.compile(r"10\.5281/zenodo\.15551669\b", re.IGNORECASE)),
    ("hiacc_pmc", re.compile(r"\bpmc12329218\b", re.IGNORECASE)),
    ("bodhan_indic_transcribe_core", re.compile(r"bodhan-ai/indic-transcribe-core", re.IGNORECASE)),
    ("gemini_ai_google_dev", re.compile(r"ai\.google\.dev", re.IGNORECASE)),
    ("sarvam_ai", re.compile(r"sarvam\.ai", re.IGNORECASE)),
)

_BANNED_SOURCE_COLLAPSED: tuple[str, ...] = (
    "mucshinglish",
    "gramvaani",
    "espeakng",
    "indictranscribecore",
    "geminiapioutput",
    "sarvamapioutput",
)

_BANNED_SOURCE_PHRASES: tuple[tuple[str, ...], ...] = (
    ("mucs", "hinglish"),
    ("espeak", "ng"),
    ("gram", "vaani"),
    ("indic", "transcribe", "core"),
)

_BANNED_SOURCE_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "slr104",
        "slr118",
        "hiacc",
        "gemini",
        "sarvam",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class PrivateOwnershipError(ValueError):
    """Raised when a public release (M9) or external upload target is detected."""


@dataclass(frozen=True)
class LicenseDecision:
    """Result of evaluating a source or manifest record against Baatcheet policy."""

    allowed: bool
    canonical_license: str
    reason: str
    matched_rules: tuple[str, ...] = field(default_factory=tuple)


def _url_unquote(value: str, passes: int = 8) -> str:
    cur = value
    for _ in range(passes):
        decoded = urllib.parse.unquote(cur)
        if decoded == cur:
            break
        cur = decoded
    return cur


def _tokenize(value: str) -> list[str]:
    return _TOKEN_RE.findall(value.lower())


def canonicalize_license(raw_license: str | None) -> str:
    """Normalize a raw license string into a canonical Baatcheet license token."""
    if not raw_license or not isinstance(raw_license, str):
        return "UNKNOWN"

    cleaned = _url_unquote(raw_license.strip())
    if not cleaned:
        return "UNKNOWN"

    lowered = cleaned.lower()
    compact = re.sub(r"[\s_]+", "-", lowered)
    collapsed = re.sub(r"[^a-z0-9]+", "", lowered)
    tokens = _tokenize(lowered)
    token_set = set(tokens)

    # Check banned / restrictive licenses BEFORE permissive ones so NC/SA/ND never slip through.
    if "test-fixture-only" in compact or "test fixture only" in lowered or "testfixtureonly" in collapsed:
        return "TEST-FIXTURE-ONLY"
    if "proprietary-competitor" in compact or "competitor-tos" in compact:
        return "PROPRIETARY-COMPETITOR-OUTPUT"
    if (
        any(
            term in compact or term in lowered
            for term in (
                "academic-only",
                "academic only",
                "academic-use",
                "academic use",
                "research-only",
                "research only",
                "research-use",
                "research use",
            )
        )
        or any(
            term in collapsed
            for term in (
                "academiconly",
                "academicuse",
                "researchonly",
                "researchuse",
            )
        )
        or bool(token_set & {"academic", "research"})
    ):
        return "ACADEMIC-ONLY"
    if "agpl" in compact:
        return "AGPL-3.0" if "3" in token_set or "3" in compact else "AGPL"
    if re.search(r"\bgpl\b", lowered) or compact.startswith("gpl"):
        if "3" in token_set or "3" in compact:
            return "GPL-3.0"
        if "2" in token_set or "2" in compact:
            return "GPL-2.0"
        return "GPL"

    _suffix_sep = r"(?:4\.0|3\.0|4|3|by)\s*[-_/()]*(?:(?:nc|sa|nd)\s*[-_/()]*)*"
    has_nc = (
        "nc" in token_set
        or "noncommercial" in collapsed
        or "nocommercial" in collapsed
        or "nonprofit" in collapsed
        or "by-nc" in compact
        or "by nc" in lowered
        or bool(re.search(_suffix_sep + r"nc(?![a-z])", lowered))
        or bool(re.search(r"(?<![a-z])nc$", lowered))
    )
    has_sa = (
        "sa" in token_set
        or "sharealike" in collapsed
        or "by-sa" in compact
        or "by sa" in lowered
        or bool(re.search(_suffix_sep + r"sa(?![a-z])", lowered))
        or bool(re.search(r"(?<![a-z])sa$", lowered))
    )
    has_nd = (
        "nd" in token_set
        or "noderiv" in collapsed
        or "by-nd" in compact
        or "by nd" in lowered
        or bool(re.search(_suffix_sep + r"nd(?![a-z])", lowered))
        or bool(re.search(r"(?<![a-z])nd$", lowered))
    )
    is_cc = "cc" in token_set or "by" in token_set or "creative" in token_set or "by-" in compact or "by " in lowered

    if has_nc and has_sa:
        return "CC-BY-NC-SA-4.0" if "4" in token_set or "4.0" in compact else "CC-BY-NC-SA"
    if has_nc and has_nd:
        return "CC-BY-NC-ND-4.0" if "4" in token_set or "4.0" in compact else "CC-BY-NC-ND"
    if has_nc:
        if is_cc:
            if "4" in token_set or "4.0" in compact:
                return "CC-BY-NC-4.0"
            if "3" in token_set or "3.0" in compact:
                return "CC-BY-NC-3.0"
            return "CC-BY-NC"
        return "NON-COMMERCIAL"
    if has_sa:
        if "4" in token_set or "4.0" in compact:
            return "CC-BY-SA-4.0"
        if "3" in token_set or "3.0" in compact:
            return "CC-BY-SA-3.0"
        return "CC-BY-SA"
    if has_nd:
        return "CC-BY-ND"

    if "non-commercial" in compact or "noncommercial" in collapsed or "nocommercial" in collapsed or "nonprofit" in collapsed or "non commercial" in lowered:
        return "NON-COMMERCIAL"

    # Permissive allowlist canonicalization
    if compact in {"cc-by-youtube", "cc-by-yt"} or (
        "creative commons attribution" in lowered
        and ("reuse allowed" in lowered or "youtube" in lowered)
    ):
        return "CC-BY-YOUTUBE"

    if (
        compact in {"cc-by-4.0", "cc-by-4", "ccby-4.0"}
        or ("cc-by-4.0" in compact)
        or ("cc" in token_set and "by" in token_set and ("4.0" in lowered or "4" in token_set))
        or ("creative commons attribution 4.0" in lowered)
    ):
        return "CC-BY-4.0"

    if (
        compact in {"cc0-1.0", "cc0", "cc-0", "cc0-1.0-universal", "public-domain-cc0", "cc0-1"}
        or lowered == "public domain cc0"
        or ("cc0" in token_set and ("1.0" in lowered or "universal" in token_set or "public" in token_set))
    ):
        return "CC0-1.0"

    if compact in {"mit", "mit-license"} or lowered == "mit license":
        return "MIT"

    if compact in {"apache-2.0", "apache2.0", "apache-2", "apache-license-2.0"} or "apache 2.0" in lowered:
        return "Apache-2.0"

    if compact in {"own-consent-v3", "own-consent"}:
        return "OWN-CONSENT-V3"
    if compact in {"user-consent", "user-consented"}:
        return "USER-CONSENT"

    return cleaned.upper()


def _detect_banned_source(*candidates: str | None) -> str | None:
    for candidate in candidates:
        if not candidate or not isinstance(candidate, str):
            continue
        decoded = _url_unquote(candidate)
        lowered = decoded.lower().strip()
        for label, url_pat in _BANNED_SOURCE_URL_PATTERNS:
            if url_pat.search(lowered):
                return label
        for exact in BANNED_SOURCE_TOKENS:
            if exact.startswith("openslr.org/"):
                continue
            if exact in lowered:
                return exact
        collapsed = re.sub(r"[^a-z0-9]+", "", lowered)
        for collapsed_tok in _BANNED_SOURCE_COLLAPSED:
            if collapsed_tok in collapsed:
                return collapsed_tok
        tokens = _tokenize(lowered)
        token_set = set(tokens)
        for single in _BANNED_SOURCE_SINGLE_TOKENS:
            if single in token_set:
                return single
        for phrase in _BANNED_SOURCE_PHRASES:
            n = len(phrase)
            for idx in range(len(tokens) - n + 1):
                if tuple(tokens[idx : idx + n]) == phrase:
                    return "_".join(phrase)
    return None


def validate_consent_sidecar(
    consent_data: dict[str, Any] | Path | str | None,
    expected_consent_id: str | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate a consent.json sidecar for OWN-CONSENT-V3 / USER-CONSENT records."""
    if consent_data is None:
        return False, "missing_consent_sidecar", None

    loaded: dict[str, Any]
    if isinstance(consent_data, (str, Path)):
        path = Path(consent_data)
        if not path.is_file():
            return False, f"consent_sidecar_not_found:{path}", None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"invalid_consent_json:{exc}", None
        if not isinstance(raw, dict):
            return False, "consent_json_not_object", None
        loaded = raw
    elif isinstance(consent_data, dict):
        loaded = consent_data
    else:
        return False, "invalid_consent_sidecar_type", None

    consent_id = str(loaded.get("consent_id") or "").strip()
    if not consent_id:
        return False, "missing_consent_id", loaded
    if expected_consent_id and consent_id != expected_consent_id:
        return False, f"consent_id_mismatch:{consent_id}!={expected_consent_id}", loaded
    withdrawn_val = loaded.get("withdrawn")
    is_withdrawn = (
        withdrawn_val is True
        or (isinstance(withdrawn_val, (int, float)) and not isinstance(withdrawn_val, bool) and withdrawn_val == 1)
        or (isinstance(withdrawn_val, str) and withdrawn_val.strip().lower() in {"true", "yes", "1"})
    )
    if is_withdrawn:
        return False, "consent_withdrawn", loaded
    if loaded.get("commercial_ai_training") is not True:
        return False, "commercial_ai_training_not_granted", loaded
    if loaded.get("withdrawal_supported") is not True:
        return False, "withdrawal_not_supported", loaded

    return True, "ok", loaded


def evaluate_source_policy(
    *,
    source_id: str | None = None,
    repo_or_url: str | None = None,
    raw_license: str | None = None,
    consent_id: str | None = None,
    consent_sidecar: dict[str, Any] | Path | str | None = None,
    allow_test_fixture: bool = False,
) -> LicenseDecision:
    """Evaluate whether a source/dataset/clip is permitted under Baatcheet policy."""
    banned_match = _detect_banned_source(source_id, repo_or_url)
    canonical = canonicalize_license(raw_license)

    if banned_match is not None:
        return LicenseDecision(
            allowed=False,
            canonical_license=canonical,
            reason=f"banned_source:{banned_match}",
            matched_rules=("source_blocklist", banned_match),
        )

    if canonical == "TEST-FIXTURE-ONLY" and not allow_test_fixture:
        return LicenseDecision(
            allowed=False,
            canonical_license=canonical,
            reason="banned_test_fixture_in_production",
            matched_rules=("license_blocklist", canonical),
        )

    if canonical in BANNED_LICENSES and not (canonical == "TEST-FIXTURE-ONLY" and allow_test_fixture):
        return LicenseDecision(
            allowed=False,
            canonical_license=canonical,
            reason=f"banned_license:{canonical}",
            matched_rules=("license_blocklist", canonical),
        )

    if canonical not in ALLOWED_LICENSES and not (canonical == "TEST-FIXTURE-ONLY" and allow_test_fixture):
        return LicenseDecision(
            allowed=False,
            canonical_license=canonical,
            reason=f"unlisted_or_unknown_license:{canonical}",
            matched_rules=("allowlist_check", canonical),
        )

    if canonical in {"OWN-CONSENT-V3", "USER-CONSENT"}:
        cid = (consent_id or "").strip()
        if not cid:
            return LicenseDecision(
                allowed=False,
                canonical_license=canonical,
                reason="missing_consent_id",
                matched_rules=("consent_check",),
            )
        if consent_sidecar is not None:
            ok, detail, _ = validate_consent_sidecar(consent_sidecar, expected_consent_id=cid)
            if not ok:
                return LicenseDecision(
                    allowed=False,
                    canonical_license=canonical,
                    reason=detail,
                    matched_rules=("consent_sidecar_check", detail),
                )
        else:
            return LicenseDecision(
                allowed=False,
                canonical_license=canonical,
                reason="missing_consent_sidecar",
                matched_rules=("consent_sidecar_check",),
            )

    return LicenseDecision(
        allowed=True,
        canonical_license=canonical,
        reason="approved",
        matched_rules=("allowlist_check", canonical),
    )


def validate_manifest_record_license(
    record: dict[str, Any],
    *,
    consent_sidecar: dict[str, Any] | Path | str | None = None,
    require_consent_sidecar: bool = True,
    allow_test_fixture: bool = False,
) -> LicenseDecision:
    """Validate a manifest record's source_id, license, and consent fields."""
    source_id = str(record.get("source_id") or "").strip()
    raw_license = str(record.get("license") or "").strip()
    consent_id = str(record.get("consent_id") or "").strip() or None
    audio_filepath = str(record.get("audio_filepath") or "").strip()
    repo_id = str(record.get("repo_id") or "").strip()
    url = str(record.get("url") or "").strip()
    repo_or_url = str(record.get("repo_or_url") or "").strip()
    source_url = str(record.get("source_url") or "").strip()

    canonical = canonicalize_license(raw_license)
    banned_match = _detect_banned_source(
        source_id,
        audio_filepath,
        repo_id,
        url,
        repo_or_url,
        source_url,
    )
    if banned_match is not None:
        return LicenseDecision(
            allowed=False,
            canonical_license=canonical,
            reason=f"banned_source:{banned_match}",
            matched_rules=("source_blocklist", banned_match),
        )

    sidecar = consent_sidecar if consent_sidecar is not None else record.get("consent_sidecar_path")
    if canonical in {"OWN-CONSENT-V3", "USER-CONSENT"} and not require_consent_sidecar and not sidecar:
        if not consent_id:
            return LicenseDecision(
                allowed=False,
                canonical_license=canonical,
                reason="missing_consent_id",
                matched_rules=("consent_check",),
            )
        return LicenseDecision(
            allowed=True,
            canonical_license=canonical,
            reason="approved",
            matched_rules=("allowlist_check", canonical),
        )

    return evaluate_source_policy(
        source_id=source_id,
        repo_or_url=audio_filepath,
        raw_license=raw_license,
        consent_id=consent_id,
        consent_sidecar=sidecar,
        allow_test_fixture=allow_test_fixture,
    )


_FORBIDDEN_UPLOAD_CALLS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("push_to_hub", re.compile(r"\bpush_to_hub\b", re.IGNORECASE)),
    ("upload_large_folder", re.compile(r"\bupload_large_folder\b", re.IGNORECASE)),
    ("upload_folder", re.compile(r"\bupload_folder\b", re.IGNORECASE)),
    ("upload_file", re.compile(r"\bupload_file\b", re.IGNORECASE)),
    ("hf_cli_upload", re.compile(r"\b(?:huggingface[-_]cli|hf)\s+(?:upload|repo\s+create)\b", re.IGNORECASE)),
    (
        "hf_cli_list_upload",
        re.compile(
            r"""\[\s*['"](?:[^'"\r\n]*[/\\])?(?:huggingface[-_]cli|hf)(?:\.exe)?['"]\s*,\s*(?:['"]upload['"]|['"]repo['"]\s*,\s*['"]create['"])""",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    ("hf_api_upload", re.compile(r"\bHfApi\s*\([^)]*\)\s*\.\s*upload(?:_large_folder|_folder|_file)?\b", re.IGNORECASE)),
    ("open_asr_leaderboard", re.compile(r"open[-_\s]?asr[-_\s]?leaderboard", re.IGNORECASE)),
)

_M9_REF_RE = re.compile(r"(?<![a-z0-9])m9(?![a-z0-9])", re.IGNORECASE)
_M9_SAFE_NEGATION_RE = re.compile(
    r"(?:\bno\b|\bnot\b|\bnever\b|\bskip\w*\b|\bexclude\w*\b|\bdisable\w*\b|\bwithout\b|\bzero\b|\bban\w*\b|\bforbid\w*\b)",
    re.IGNORECASE,
)
_NEGATED_CONFIG_RE = re.compile(
    r"""(?:["']?(?:m9_public_release|public_release|m9_enabled|push_to_hub|upload_to_hub|upload_large_folder|upload_folder|upload_file)["']?\s*[:=]\s*["']?(?:false|no|off|0|none|null)["']?(?![a-z0-9_])|["']?(?:m9_excluded|skip_m9|exclude_m9|no_m9)["']?\s*[:=]\s*["']?(?:true|yes|on|1)["']?(?![a-z0-9_]))""",
    re.IGNORECASE,
)
_NEGATED_M9_PROSE_NO_NOT_RE = re.compile(
    r"""(?:(?:\bno|\bnever|\bskip|\bskipped|\bskipping|\bexclude|\bexcluded|\bexcluding|\bwithout|\bzero|\bban|\bbanned|\bforbid|\bforbidden|\bdisable|\bdisabled)\s+(?:any\s+|public\s+|hf\s+|release\s+|step\s+|stage\s+)*m9(?![a-z0-9_(])|(?<![a-z0-9_])m9(?![a-z0-9_(])(?:\s+is|\s+are|\s+was)?\s+(?:excluded|skipped|disabled|banned|forbidden|prohibited|omitted|not\s+used|not\s+run))""",
    re.IGNORECASE,
)
_NEGATED_M9_PROSE_FULL_RE = re.compile(
    r"""(?:(?:\bno|\bnot|\bnever|\bskip|\bskipped|\bskipping|\bexclude|\bexcluded|\bexcluding|\bwithout|\bzero|\bban|\bbanned|\bforbid|\bforbidden|\bdisable|\bdisabled)\s+(?:any\s+|public\s+|hf\s+|release\s+|step\s+|stage\s+)*m9(?![a-z0-9_(])|(?<![a-z0-9_])m9(?![a-z0-9_(])(?:\s+is|\s+are|\s+was)?\s+(?:excluded|skipped|disabled|banned|forbidden|prohibited|omitted|not\s+used|not\s+run))""",
    re.IGNORECASE,
)
_NEGATED_M9_PROSE_RE = _NEGATED_M9_PROSE_FULL_RE
_PUBLIC_TRUE_RE = re.compile(
    r"""["']?(?:m9_public_release|public_release|push_to_hub|upload_to_hub|m9_enabled)["']?\s*[:=]\s*["']?(?:true|yes|on|1)["']?(?![a-z0-9_])""",
    re.IGNORECASE,
)
_PRIVATE_FALSE_RE = re.compile(
    r"""["']?(?:private|baatcheet_stt_private|baatcheet_tts_private|baatcheet_brain_private|hub_private)["']?\s*[:=]\s*["']?(?:false|no|off|0)["']?(?![a-z0-9_])""",
    re.IGNORECASE,
)
_EXCLUDED_FALSE_RE = re.compile(
    r"""["']?(?:m9_excluded|skip_m9|exclude_m9|no_m9)["']?\s*[:=]\s*["']?(?:false|no|off|0)["']?(?![a-z0-9_])""",
    re.IGNORECASE,
)
_NONEMPTY_UPLOAD_TARGET_RE = re.compile(
    r'["\']?(?:hf_upload_target|upload_target|hub_repo_id)["\']?\s*[:=]\s*(?!null\b|none\b|""|\'\'|\[\s*\]|\{\s*\}|\s*$|\s*#)[^\s#]+',
    re.IGNORECASE,
)
_CREATE_REPO_CALL_RE = re.compile(r"\bcreate_repo\s*\(", re.IGNORECASE)
_HF_API_CALL_RE = re.compile(r"\bHfApi\s*\(", re.IGNORECASE)
_HF_API_UPLOAD_TAIL_RE = re.compile(r"\s*\.\s*upload(?:_large_folder|_folder|_file)?\b", re.IGNORECASE)
_PRIVATE_TRUE_ARG_RE = re.compile(r"\bprivate\s*=\s*True\b")

_SKIP_SCAN_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".gradle", ".git"})

_TEXT_SCAN_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".sh",
        ".bash",
        ".bat",
        ".ps1",
        ".json",
        ".jsonl",
        ".ipynb",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".md",
        ".txt",
        ".rst",
        ".kt",
        ".kts",
        ".java",
        ".xml",
        ".pro",
        ".properties",
        ".html",
        ".css",
        ".js",
        ".ts",
        ".svg",
        ".csv",
        ".tsv",
    }
)

_SKIP_SCAN_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".wav",
        ".flac",
        ".mp3",
        ".ogg",
        ".opus",
        ".m4a",
        ".aac",
        ".webm",
        ".mp4",
        ".nemo",
        ".bin",
        ".pt",
        ".pth",
        ".safetensors",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".7z",
        ".jar",
        ".dex",
        ".apk",
        ".ap_",
        ".aab",
        ".class",
        ".flat",
        ".arsc",
        ".kotlin_module",
        ".tab",
        ".tab_i",
        ".idx",
        ".len",
        ".keystream",
        ".probe",
        ".at",
        ".lock",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".pyd",
        ".whl",
        ".db",
        ".sqlite",
    }
)


def _is_binary_unscanned_file(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in _SKIP_SCAN_SUFFIXES:
        return True
    if suffix in _TEXT_SCAN_SUFFIXES:
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    if b"\x00" in head:
        return True
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def _strip_comments_and_strings(snippet: str) -> str:
    """Strip `#` comments and quoted string literals from Python-like argument text."""
    out: list[str] = []
    idx = 0
    n = len(snippet)
    in_quote: str | None = None
    in_comment = False
    escaped = False
    while idx < n:
        ch = snippet[idx]
        if in_comment:
            if ch == "\n":
                in_comment = False
                out.append("\n")
            idx += 1
            continue
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
                out.append(" ")
            idx += 1
            continue
        if ch == "#":
            in_comment = True
            idx += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            out.append(" ")
            idx += 1
            continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _find_unsafe_create_repo_line(content: str) -> int | None:
    """Return 1-based line number of any create_repo(...) call lacking explicit private=True."""
    for match in _CREATE_REPO_CALL_RE.finditer(content):
        start_idx = match.end()
        depth = 1
        in_quote: str | None = None
        in_comment = False
        escaped = False
        idx = start_idx
        while idx < len(content) and depth > 0:
            ch = content[idx]
            if in_comment:
                if ch == "\n":
                    in_comment = False
            elif escaped:
                escaped = False
            elif in_quote is not None:
                if ch == "\\":
                    escaped = True
                elif ch == in_quote:
                    in_quote = None
            else:
                if ch == "#":
                    in_comment = True
                elif ch in ("'", '"'):
                    in_quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            idx += 1
        args_str = content[start_idx : idx - 1] if depth == 0 else content[start_idx:]
        clean_args = _strip_comments_and_strings(args_str)
        if not _PRIVATE_TRUE_ARG_RE.search(clean_args):
            return content.count("\n", 0, match.start()) + 1
    return None


def _find_hf_api_upload_line(content: str) -> int | None:
    """Return 1-based line number of any multiline/nested HfApi(...).upload*(...) call."""
    for match in _HF_API_CALL_RE.finditer(content):
        start_idx = match.end()
        depth = 1
        in_quote: str | None = None
        in_comment = False
        escaped = False
        idx = start_idx
        while idx < len(content) and depth > 0:
            ch = content[idx]
            if in_comment:
                if ch == "\n":
                    in_comment = False
            elif escaped:
                escaped = False
            elif in_quote is not None:
                if ch == "\\":
                    escaped = True
                elif ch == in_quote:
                    in_quote = None
            else:
                if ch == "#":
                    in_comment = True
                elif ch in ("'", '"'):
                    in_quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            idx += 1
        if depth == 0 and _HF_API_UPLOAD_TAIL_RE.match(content[idx:]):
            return content.count("\n", 0, match.start()) + 1
    return None


def _strip_comments_for_multiline_calls(content: str) -> str:
    """Strip `# ...` comments outside quoted strings, preserving newlines for line numbers."""
    out: list[str] = []
    idx = 0
    n = len(content)
    in_quote: str | None = None
    escaped = False
    while idx < n:
        ch = content[idx]
        if in_quote is not None:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            idx += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            out.append(ch)
            idx += 1
            continue
        if ch == "#":
            while idx < n and content[idx] != "\n":
                idx += 1
            continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _sanitize_code_line_prose(line: str, *, allow_prose_not_m9: bool) -> str:
    """Sanitize negated config and negated M9 prose without stripping executable `not m9_...()`."""
    cleaned = _NEGATED_CONFIG_RE.sub("", line)
    if allow_prose_not_m9:
        return _NEGATED_M9_PROSE_FULL_RE.sub("", cleaned)

    # Split line into unquoted code segments, quoted string literals, and trailing `#`/`//` comment.
    out: list[str] = []
    idx = 0
    n = len(cleaned)
    while idx < n:
        ch = cleaned[idx]
        if ch == "#" or (ch == "/" and idx + 1 < n and cleaned[idx + 1] == "/"):
            comment_part = cleaned[idx:]
            out.append(_NEGATED_M9_PROSE_FULL_RE.sub("", comment_part))
            break
        if ch in ("'", '"'):
            quote = ch
            start = idx
            idx += 1
            escaped = False
            while idx < n:
                c = cleaned[idx]
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == quote:
                    idx += 1
                    break
                idx += 1
            literal = cleaned[start:idx]
            out.append(_NEGATED_M9_PROSE_FULL_RE.sub("", literal))
            continue
        start = idx
        while idx < n and cleaned[idx] not in ("'", '"', "#"):
            if cleaned[idx] == "/" and idx + 1 < n and cleaned[idx + 1] == "/":
                break
            idx += 1
        code_seg = cleaned[start:idx]
        out.append(_NEGATED_M9_PROSE_NO_NOT_RE.sub("", code_seg))
    return "".join(out)


def _parse_bool_like(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"true", "yes", "on", "1"}:
            return True
        if s in {"false", "no", "off", "0"}:
            return False
    return None


def _is_nonempty_upload_target(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        stripped = value.strip()
        return bool(stripped) and stripped.lower() not in {"null", "none"}
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    return True


def _scan_dict_private(obj: Any, location: str) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_lower = str(key).lower()
            parsed_bool = _parse_bool_like(value)
            if key_lower in {"m9_public_release", "public_release", "push_to_hub", "upload_to_hub", "m9_enabled"} and parsed_bool is True:
                raise PrivateOwnershipError(f"Public release flag '{key}' is True in {location}")
            if key_lower in {"private", "baatcheet_stt_private", "baatcheet_tts_private", "baatcheet_brain_private", "hub_private"} and parsed_bool is False:
                raise PrivateOwnershipError(f"Private ownership flag '{key}' is False in {location}")
            if key_lower in {"m9_excluded", "skip_m9", "exclude_m9", "no_m9"} and parsed_bool is False:
                raise PrivateOwnershipError(f"M9 exclusion flag '{key}' is False in {location}")
            if key_lower in {"hf_upload_target", "upload_target", "hub_repo_id"} and _is_nonempty_upload_target(value):
                raise PrivateOwnershipError(f"Public upload target '{key}={value!r}' found in {location}")
            if _M9_REF_RE.search(key_lower):
                is_safe_negated_key = (
                    (key_lower in {"m9_public_release", "m9_enabled"} and parsed_bool is False)
                    or (key_lower in {"m9_excluded", "skip_m9", "exclude_m9", "no_m9"} and parsed_bool is True)
                )
                if not is_safe_negated_key:
                    raise PrivateOwnershipError(f"Forbidden M9 key '{key}' in {location}")
            _scan_dict_private(value, f"{location}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_dict_private(item, f"{location}[{idx}]")
    elif isinstance(obj, str):
        _scan_text_private(obj, location, is_prose_context=True)


def _collapse_shell_continuations(content: str) -> str:
    """Collapse `\\` line continuations on non-comment lines without merging comments into code."""
    raw_lines = content.splitlines()
    merged: list[str] = []
    idx = 0
    while idx < len(raw_lines):
        cur = raw_lines[idx]
        while (
            cur.rstrip().endswith("\\")
            and not cur.lstrip().startswith(("#", "//"))
            and idx + 1 < len(raw_lines)
        ):
            cur = cur.rstrip()[:-1].rstrip() + " " + raw_lines[idx + 1].lstrip()
            idx += 1
        merged.append(cur)
        idx += 1
    return "\n".join(merged)


_SVG_PATH_DATA_RE = re.compile(
    r"""(?:\bd|android:pathData)\s*=\s*(?:"[MmLlHhVvCcSsQqTtAaZz0-9.,\s+\-eE]+"|'[MmLlHhVvCcSsQqTtAaZz0-9.,\s+\-eE]+')"""
)


def _scan_text_private(content: str, location: str, *, is_prose_context: bool = False) -> None:
    loc_path_lower = location.lower().split(":", 1)[0]
    if loc_path_lower.endswith((".svg", ".html", ".htm", ".xml")):
        content = _SVG_PATH_DATA_RE.sub("", content)
    normalized = _collapse_shell_continuations(content)
    if _PUBLIC_TRUE_RE.search(normalized):
        raise PrivateOwnershipError(f"Public release / push_to_hub enabled in {location}")
    if _PRIVATE_FALSE_RE.search(normalized):
        raise PrivateOwnershipError(f"Private flag disabled in {location}")
    if _EXCLUDED_FALSE_RE.search(normalized):
        raise PrivateOwnershipError(f"M9 exclusion flag disabled in {location}")
    if _NONEMPTY_UPLOAD_TARGET_RE.search(normalized):
        raise PrivateOwnershipError(f"Non-empty upload target found in {location}")

    unsafe_create_repo_line = _find_unsafe_create_repo_line(normalized)
    if unsafe_create_repo_line is not None:
        raise PrivateOwnershipError(
            f"create_repo(...) without explicit private=True in {location}:{unsafe_create_repo_line}"
        )

    loc_path_lower = location.lower().split(":", 1)[0]
    allow_prose_not_m9 = is_prose_context or loc_path_lower.endswith((".md", ".txt", ".rst"))

    sanitized_lines: list[str] = []
    for line_no, raw_line in enumerate(normalized.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            sanitized_lines.append("")
            continue
        is_comment = line.startswith("#") or line.startswith("//")
        if is_comment and _M9_SAFE_NEGATION_RE.search(line):
            sanitized_lines.append("")
            continue
        cleaned = _sanitize_code_line_prose(raw_line, allow_prose_not_m9=allow_prose_not_m9)
        sanitized_lines.append(cleaned)

        for label, pattern in _FORBIDDEN_UPLOAD_CALLS:
            if pattern.search(cleaned):
                raise PrivateOwnershipError(f"Forbidden public upload reference ({label}) in {location}:{line_no}")

        if _M9_REF_RE.search(cleaned):
            raise PrivateOwnershipError(f"Forbidden M9 public release reference in {location}:{line_no}")

    multiline_sanitized = "\n".join(sanitized_lines)
    multiline_comment_stripped = _strip_comments_for_multiline_calls(multiline_sanitized)
    hf_api_upload_line = _find_hf_api_upload_line(multiline_comment_stripped)
    if hf_api_upload_line is not None:
        raise PrivateOwnershipError(
            f"Forbidden public upload reference (hf_api_upload) in {location}:{hf_api_upload_line}"
        )
    for label, pattern in _FORBIDDEN_UPLOAD_CALLS:
        match = pattern.search(multiline_comment_stripped)
        if match:
            line_no = multiline_comment_stripped.count("\n", 0, match.start()) + 1
            raise PrivateOwnershipError(f"Forbidden public upload reference ({label}) in {location}:{line_no}")


def _scan_ipynb_private(parsed: Any, location: str) -> None:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("cells"), list):
        _scan_dict_private(parsed, location)
        return
    for key, value in parsed.items():
        if key == "cells":
            for idx, cell in enumerate(value):
                if not isinstance(cell, dict):
                    _scan_dict_private(cell, f"{location}.cells[{idx}]")
                    continue
                cell_type = str(cell.get("cell_type") or "").strip().lower()
                source = cell.get("source")
                if isinstance(source, list):
                    cell_text = "".join(str(line) for line in source)
                elif isinstance(source, str):
                    cell_text = source
                else:
                    cell_text = ""
                if cell_text:
                    _scan_text_private(
                        cell_text,
                        f"{location}:cell[{idx}]",
                        is_prose_context=(cell_type == "markdown"),
                    )
                rest = {k: v for k, v in cell.items() if k != "source"}
                if rest:
                    _scan_dict_private(rest, f"{location}.cells[{idx}]")
        else:
            _scan_dict_private({key: value}, location)


def _scan_path_private(path: Path) -> None:
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if not child.is_file():
                continue
            if any(part in _SKIP_SCAN_DIR_NAMES for part in child.parts):
                continue
            if _is_binary_unscanned_file(child):
                continue
            if child.resolve().parts[-3:] in {
                ("baatcheet_stt", "data", "license_policy.py"),
                ("baatcheet_stt", "training", "reporting.py"),
            }:
                continue
            _scan_path_private(child)
        return

    if not path.is_file():
        raise FileNotFoundError(f"Target path not found for privacy scan: {path}")

    if _is_binary_unscanned_file(path):
        return

    suffix = path.suffix.lower()
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".ipynb":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            _scan_text_private(raw_text, str(path))
        else:
            _scan_ipynb_private(parsed, str(path))
        return

    if suffix == ".json":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            _scan_text_private(raw_text, str(path))
        else:
            _scan_dict_private(parsed, str(path))
        return

    if suffix == ".jsonl":
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                _scan_text_private(stripped, f"{path}:{idx}")
            else:
                _scan_dict_private(parsed, f"{path}:{idx}")
        return

    _scan_text_private(raw_text, str(path))


def assert_private_only(
    target: str | Path | dict[str, Any] | Iterable[str | Path] | None = None,
    *,
    text: str | None = None,
) -> bool:
    """Assert that target paths, dicts, or text contain zero M9/public HF upload directives.

    Raises PrivateOwnershipError on any violation and returns True if clean.
    """
    if text is not None:
        _scan_text_private(text, "<inline_text>")

    if target is None:
        if text is None:
            for default_dir in (
                Path("scripts/cloud"),
                Path("data/registry"),
                Path("data/manifests"),
                Path("reports"),
            ):
                if default_dir.exists():
                    _scan_path_private(default_dir)
        return True

    if isinstance(target, dict):
        _scan_dict_private(target, "<dict>")
        return True

    if isinstance(target, Path):
        _scan_path_private(target)
        return True

    if isinstance(target, str):
        candidate = Path(target)
        if candidate.exists():
            _scan_path_private(candidate)
        else:
            _scan_text_private(target, "<inline_str>")
        return True

    if isinstance(target, Iterable):
        for item in target:
            assert_private_only(item)
        return True

    raise TypeError(f"Unsupported target type for assert_private_only: {type(target).__name__}")
