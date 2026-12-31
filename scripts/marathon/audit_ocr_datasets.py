"""Read-only Hugging Face license & metadata audit for candidate Indian OCR datasets.

Queries ONLY public HF REST API metadata and README text (no dataset downloads).
Classifies license suitability for private commercial ownership:
- EXCLUDED: GPL/AGPL/NC/SA (e.g. CC-BY-SA-4.0, CC-BY-NC-*).
- SAFE_PERMISSIVE: Apache-2.0, MIT, BSD, CC0-1.0, CC-BY-4.0 (explicitly verified).
- VERIFY_README: Missing/ambiguous cardData license; requires manual legal check.
- NOT_FOUND_OR_ERROR: Repo missing, private, gated, or network error.

Outputs: reports/ocr_dataset_license_audit.json
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "reports" / "ocr_dataset_license_audit.json"

CANDIDATE_DATASETS: tuple[str, ...] = (
    "visionbhai/language",
    "ai4bharat/indicdlp",
    "hari31416/hindi-english-line-ocr",
    "sarvamai/indic-ocr-bench",
)

_LICENSE_LINE_RE = re.compile(
    r"(?:license|licence|spdx|apache[- ]?2|cc[- ]by|mit\b|gpl|agpl|lgpl|non[- ]?commercial|share[- ]?alike|cc0|bsd|research[- ]?only)",
    re.IGNORECASE,
)

_PERMISSIVE_IDS = {
    "apache-2.0",
    "mit",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
    "cc-by-4.0",
    "cc-by-3.0",
    "unlicense",
    "isc",
}

_RESTRICTED_SUBSTRINGS = (
    "gpl",
    "agpl",
    "lgpl",
    "cc-by-sa",
    "cc-by-nc",
    "-nc",
    "-sa",
    "-nd",
    "non-commercial",
    "noncommercial",
    "share-alike",
    "sharealike",
    "proprietary",
    "other",
    "unknown",
)


def _classify_license(
    card_license: Any,
    license_tags: list[str],
    readme_lines: list[str],
) -> tuple[str, str]:
    normalized_candidates: list[str] = []
    if isinstance(card_license, str) and card_license.strip():
        normalized_candidates.append(card_license.strip().lower())
    elif isinstance(card_license, list):
        normalized_candidates.extend(
            str(x).strip().lower() for x in card_license if str(x).strip()
        )
    for tag in license_tags:
        if tag.lower().startswith("license:"):
            normalized_candidates.append(tag.split(":", 1)[1].strip().lower())

    unique_candidates = sorted(set(normalized_candidates))
    if not unique_candidates:
        # Check README text hints carefully without claiming unverified compliance.
        readme_blob = " ".join(readme_lines).lower()
        if any(tok in readme_blob for tok in ("cc-by-sa", "cc-by-nc", "gpl", "agpl", "non-commercial")):
            return "RESTRICTED_OR_NC_SA", "No cardData license; README mentions copyleft/NC/SA terms."
        return "VERIFY_README", "No structured license tag found in HF cardData/tags."

    for lic in unique_candidates:
        if any(bad in lic for bad in _RESTRICTED_SUBSTRINGS) and lic not in _PERMISSIVE_IDS:
            # Inspect README lines when metadata says "other" / "unknown" so NC/SA terms are caught strictly!
            if lic in ("other", "unknown"):
                readme_blob = " ".join(readme_lines).lower()
                if any(
                    tok in readme_blob
                    for tok in (
                        "non-commercial",
                        "noncommercial",
                        "cc by-sa",
                        "cc-by-sa",
                        "cc by-nc",
                        "cc-by-nc",
                        "share-alike",
                        "sharealike",
                        "gpl",
                        "agpl",
                    )
                ):
                    return (
                        "RESTRICTED_OR_NC_SA",
                        f"HF metadata lists license={lic!r} and README explicitly cites non-commercial/SA/copyleft terms — EXCLUDED by policy.",
                    )
                return "VERIFY_README", f"HF metadata lists license={lic!r}; inspect README/terms."
            return "RESTRICTED_OR_NC_SA", f"Excluded or restricted license detected: {lic!r}."

    if all(lic in _PERMISSIVE_IDS for lic in unique_candidates):
        return (
            "SAFE_PERMISSIVE",
            f"Structured HF metadata confirms permissive license(s): {unique_candidates}.",
        )

    return "VERIFY_README", f"Unrecognized license value(s): {unique_candidates}; verify manually."


def _extract_readme_license_lines(readme_text: str, max_lines: int = 25) -> list[str]:
    hits: list[str] = []
    for raw_line in readme_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _LICENSE_LINE_RE.search(line):
            hits.append(line[:240])
            if len(hits) >= max_lines:
                break
    return hits


def audit_dataset(repo_id: str, session: requests.Session) -> dict[str, Any]:
    api_url = f"https://huggingface.co/api/datasets/{repo_id}"
    readme_url = f"https://huggingface.co/datasets/{repo_id}/raw/main/README.md"
    entry: dict[str, Any] = {
        "repo_id": repo_id,
        "api_url": api_url,
        "readme_url": readme_url,
        "http_status": None,
        "exists": False,
        "gated": None,
        "hf_is_private": None,
        "card_license": None,
        "license_tags": [],
        "language_tags": [],
        "task_tags": [],
        "downloads": None,
        "likes": None,
        "last_modified": None,
        "sibling_count": None,
        "readme_http_status": None,
        "readme_license_lines": [],
        "baatcheet_policy_status": "NOT_FOUND_OR_ERROR",
        "baatcheet_policy_note": "",
    }

    try:
        resp = session.get(api_url, timeout=20)
        entry["http_status"] = resp.status_code
        if resp.status_code != 200:
            entry["baatcheet_policy_note"] = f"HF API returned HTTP {resp.status_code}."
            return entry
        meta = resp.json()
    except Exception as exc:
        entry["baatcheet_policy_note"] = f"HF API request failed: {exc}"
        return entry

    entry["exists"] = True
    entry["gated"] = meta.get("gated")
    entry["hf_is_private"] = meta.get("private")
    entry["downloads"] = meta.get("downloads")
    entry["likes"] = meta.get("likes")
    entry["last_modified"] = meta.get("lastModified")
    siblings = meta.get("siblings") or []
    entry["sibling_count"] = len(siblings)
    entry["sample_files"] = [s.get("rfilename") for s in siblings[:15] if isinstance(s, dict)]

    card = meta.get("cardData") or {}
    entry["card_license"] = card.get("license")
    entry["card_license_name"] = card.get("license_name")
    entry["card_license_link"] = card.get("license_link")

    tags = [str(t) for t in (meta.get("tags") or [])]
    entry["license_tags"] = [t for t in tags if t.lower().startswith("license:")]
    entry["language_tags"] = [t for t in tags if t.lower().startswith("language:")][:20]
    entry["task_tags"] = [t for t in tags if t.lower().startswith("task_categories:")][:10]

    # Fetch README.md (read-only) to capture exact license lines.
    try:
        r_resp = session.get(readme_url, timeout=20)
        entry["readme_http_status"] = r_resp.status_code
        if r_resp.status_code == 200:
            entry["readme_license_lines"] = _extract_readme_license_lines(r_resp.text)
    except Exception as exc:
        entry["readme_error"] = str(exc)

    status, note = _classify_license(
        entry["card_license"],
        entry["license_tags"],
        entry["readme_license_lines"],
    )
    entry["baatcheet_policy_status"] = status
    entry["baatcheet_policy_note"] = note
    return entry


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Baatcheet-DocGraph-LicenseAudit/1.0 (read-only)"})

    results = [audit_dataset(repo_id, session) for repo_id in CANDIDATE_DATASETS]
    summary: dict[str, int] = {}
    for row in results:
        key = row["baatcheet_policy_status"]
        summary[key] = summary.get(key, 0) + 1

    payload = {
        "audit_schema": "baatcheet.ocr_license_audit.v1",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_excluded": [
            "BharatSceneText (CC-BY-SA-4.0 — excluded by policy)",
            "EasyOCR (not installed / excluded by policy)",
            "GPL/AGPL/NC/SA datasets",
            "AWS Textract scraping / paid OCR APIs",
        ],
        "summary_counts": summary,
        "datasets": results,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote license audit to {OUTPUT_PATH}")
    for row in results:
        print(
            f"- {row['repo_id']}: status={row['baatcheet_policy_status']} "
            f"| http={row['http_status']} | card_license={row['card_license']} "
            f"| tags={row['license_tags']} | gated={row['gated']} "
            f"| downloads={row['downloads']}"
        )


if __name__ == "__main__":
    main()
