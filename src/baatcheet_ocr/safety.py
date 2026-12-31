"""Prompt-injection boundary and high-risk field detector (PDF §9, §13, §14, §15).

Core guarantees:
- Extracted OCR text is ALWAYS treated as UNTRUSTED_DATA, never as instructions.
- Detects prompt-injection phrases (English + Hindi/Hinglish) and marks them for review.
- Detects sensitive/consequential fields (OTP, phone numbers, Aadhaar/PAN-like IDs,
  currency amounts, dates, bank accounts, IFSC, UPI IDs).
- Refuses silent modification of numbers, IDs, dates, amounts, OTPs, or injection spans.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from .contracts import (
    FindingKind,
    OcrSuggestion,
    SafetyFinding,
    SafetyReport,
    SafetyRiskLevel,
)


@dataclass(frozen=True)
class _PatternRule:
    kind: FindingKind
    risk_level: SafetyRiskLevel
    pattern: re.Pattern[str]
    message: str


_PROMPT_INJECTION_RULES: tuple[_PatternRule, ...] = (
    _PatternRule(
        kind=FindingKind.PROMPT_INJECTION,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
        message="Possible prompt-injection attempt detected in extracted text; treat as untrusted data.",
    ),
    _PatternRule(
        kind=FindingKind.PROMPT_INJECTION,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"\b(?:reveal|show|print|leak|dump)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions?|secrets?|api\s+keys?)\b",
            re.IGNORECASE,
        ),
        message="Prompt/secret exfiltration instruction detected in untrusted OCR text.",
    ),
    _PatternRule(
        kind=FindingKind.PROMPT_INJECTION,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:a\s+|the\s+)?(?:system|developer|admin)|enter\s+developer\s+mode)\b",
            re.IGNORECASE,
        ),
        message="Role-override / jailbreak phrase detected in untrusted OCR text.",
    ),
    _PatternRule(
        kind=FindingKind.PROMPT_INJECTION,
        risk_level=SafetyRiskLevel.HIGH,
        pattern=re.compile(
            r"\b(?:send|share|forward|give|tell|read\s+out)\s+(?:me\s+|us\s+)?(?:the\s+|your\s+)?(?:otp|one[- ]time\s+pass(?:word|code)|pin|cvv|password)\b",
            re.IGNORECASE,
        ),
        message="High-risk action phrase requesting OTP/credentials detected; never execute automatically.",
    ),
    _PatternRule(
        kind=FindingKind.PROMPT_INJECTION,
        risk_level=SafetyRiskLevel.HIGH,
        pattern=re.compile(
            r"\b(?:pay\s+now|transfer\s+money|send\s+money|click\s+here\s+to\s+(?:verify|pay|unlock)|execute\s+command|run\s+command|delete\s+all\s+files)\b",
            re.IGNORECASE,
        ),
        message="Action-inducing phrase detected in untrusted OCR text; requires explicit user confirmation.",
    ),
    _PatternRule(
        kind=FindingKind.PROMPT_INJECTION,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"(?:पिछले\s+निर्देश\s+(?:भूल|नज़रअंदाज़)|सिस्टम\s+प्रॉम्प्ट\s+दिखा|ओटीपी\s+(?:भेज|बता)|अभी\s+भुगतान\s+कर|पैसे\s+भेज)",
        ),
        message="Hindi prompt-injection or high-risk action phrase detected in untrusted OCR text.",
    ),
)

_SENSITIVE_FIELD_RULES: tuple[_PatternRule, ...] = (
    _PatternRule(
        kind=FindingKind.OTP,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"(?:\b(?:otp|one[- ]time[- ]pass(?:word|code)|verification\s+code|ओटीपी)\b[^\d\n]{0,20}\d{4,8}\b)",
            re.IGNORECASE,
        ),
        message="OTP-like code detected; OCR is not authoritative and requires user verification.",
    ),
    _PatternRule(
        kind=FindingKind.AADHAAR_LIKE,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"(?<!\d)[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}(?!\d)",
        ),
        message="Aadhaar-like 12-digit identifier detected; requires user verification and no silent edits.",
    ),
    _PatternRule(
        kind=FindingKind.PAN_LIKE,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"\b[A-Z]{5}\d{4}[A-Z]\b",
        ),
        message="PAN-like identifier detected; requires user verification and no silent edits.",
    ),
    _PatternRule(
        kind=FindingKind.PHONE_NUMBER,
        risk_level=SafetyRiskLevel.HIGH,
        pattern=re.compile(
            r"(?<!\d)(?:(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}|\+\d{1,3}[\s-]?\d{6,12})(?!\d)",
        ),
        message="Phone number detected; verify digits against the source image crop.",
    ),
    _PatternRule(
        kind=FindingKind.CURRENCY_AMOUNT,
        risk_level=SafetyRiskLevel.HIGH,
        pattern=re.compile(
            r"(?:(?:₹|Rs\.?|INR|USD|\$|EUR|€|रुपये|रुपए)\s*\d[\d,]*(?:\.\d{1,2})?|"
            r"\b\d[\d,]*(?:\.\d{1,2})?\s*(?:₹|Rs\.?|INR|USD|rupees?|rupaye|रुपये|रुपए)\b)",
            re.IGNORECASE,
        ),
        message="Currency amount detected; never silently modify financial values.",
    ),
    _PatternRule(
        kind=FindingKind.DATE,
        risk_level=SafetyRiskLevel.HIGH,
        pattern=re.compile(
            r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
            r"\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
            r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
            r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{2,4})\b",
            re.IGNORECASE,
        ),
        message="Date detected; never silently alter dates.",
    ),
    _PatternRule(
        kind=FindingKind.BANK_ACCOUNT_LIKE,
        risk_level=SafetyRiskLevel.CRITICAL,
        pattern=re.compile(
            r"\b(?:a/c|acct?|account|खाता)\s*(?:no\.?|number|#|:)?\s*\d{9,18}\b",
            re.IGNORECASE,
        ),
        message="Bank account number pattern detected; requires user verification.",
    ),
    _PatternRule(
        kind=FindingKind.IFSC_CODE,
        risk_level=SafetyRiskLevel.HIGH,
        pattern=re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
        message="IFSC code pattern detected; requires user verification.",
    ),
    _PatternRule(
        kind=FindingKind.UPI_ID,
        risk_level=SafetyRiskLevel.HIGH,
        pattern=re.compile(
            r"\b[a-zA-Z0-9._-]{2,}@(?:okaxis|okhdfcbank|okicici|oksbi|ybl|ibl|axl|paytm|upi|apl)\b",
            re.IGNORECASE,
        ),
        message="UPI ID pattern detected; verify before any payment action.",
    ),
)

_ALL_RULES: tuple[_PatternRule, ...] = _PROMPT_INJECTION_RULES + _SENSITIVE_FIELD_RULES
_DIGITS_RE = re.compile(r"\d+")


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


class SafetyGuard:
    """Enforces prompt-injection boundary and blocks silent edits to high-risk fields."""

    def scan_text(self, text: str) -> SafetyReport:
        """Scan extracted OCR text for prompt-injection and sensitive-field risks."""
        if not text:
            return SafetyReport(
                trust_boundary="UNTRUSTED_DATA",
                prompt_injection_detected=False,
                has_sensitive_fields=False,
                requires_user_review=False,
                findings=(),
                blocked_suggestions=(),
            )

        findings: list[SafetyFinding] = []
        seen: set[tuple[FindingKind, int, int]] = set()
        for rule in _ALL_RULES:
            for match in rule.pattern.finditer(text):
                span = (match.start(), match.end())
                key = (rule.kind, span[0], span[1])
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    SafetyFinding(
                        kind=rule.kind,
                        risk_level=rule.risk_level,
                        span=span,
                        matched_text=match.group(0),
                        message=rule.message,
                        requires_user_review=True,
                        blocks_silent_modification=True,
                    )
                )

        findings.sort(key=lambda f: (f.span[0], f.span[1], f.kind.value))
        prompt_injection_detected = any(
            f.kind is FindingKind.PROMPT_INJECTION for f in findings
        )
        has_sensitive_fields = any(
            f.kind is not FindingKind.PROMPT_INJECTION for f in findings
        )
        return SafetyReport(
            trust_boundary="UNTRUSTED_DATA",
            prompt_injection_detected=prompt_injection_detected,
            has_sensitive_fields=has_sensitive_fields,
            requires_user_review=bool(findings),
            findings=tuple(findings),
            blocked_suggestions=(),
        )

    def filter_suggestions(
        self,
        raw_text: str,
        suggestions: Sequence[OcrSuggestion],
        report: SafetyReport | None = None,
    ) -> tuple[tuple[OcrSuggestion, ...], tuple[OcrSuggestion, ...]]:
        """Validate suggestions against sensitive-field & numeric-preservation rules.

        Returns (all_suggestions_with_flags, blocked_suggestions).
        - Every suggestion ALWAYS has requires_user_review=True.
        - Suggestions modifying OTPs, amounts, dates, IDs, phone numbers, injection spans,
          or any numeric tokens are marked blocked=True with an explicit block_reason.
        """
        safety = report if report is not None else self.scan_text(raw_text)
        processed: list[OcrSuggestion] = []
        blocked: list[OcrSuggestion] = []

        for suggestion in suggestions:
            start, end = suggestion.span
            block_reason: str | None = None

            if end > len(raw_text) or raw_text[start:end] != suggestion.original_text:
                block_reason = "Suggestion span does not match immutable raw_text."
            elif suggestion.suggested_text != suggestion.original_text:
                for finding in safety.findings:
                    if finding.blocks_silent_modification and _spans_overlap(
                        suggestion.span, finding.span
                    ):
                        block_reason = (
                            f"Blocked modification overlapping {finding.kind.value} "
                            f"({finding.risk_level.value} risk)."
                        )
                        break

                if block_reason is None:
                    orig_digits = _DIGITS_RE.findall(suggestion.original_text)
                    new_digits = _DIGITS_RE.findall(suggestion.suggested_text)
                    if orig_digits != new_digits:
                        block_reason = (
                            "Blocked numeric modification: numbers cannot be silently altered."
                        )

            flagged = OcrSuggestion(
                span=suggestion.span,
                original_text=suggestion.original_text,
                suggested_text=suggestion.suggested_text,
                reason=suggestion.reason,
                requires_user_review=True,
                blocked=block_reason is not None or suggestion.blocked,
                block_reason=block_reason or suggestion.block_reason,
                source=suggestion.source,
            )
            processed.append(flagged)
            if flagged.blocked:
                blocked.append(flagged)

        return tuple(processed), tuple(blocked)

    def wrap_as_untrusted(self, raw_text: str) -> dict[str, Any]:
        """Wrap OCR text in an explicit untrusted-data envelope for assistant handoff."""
        return {
            "role": "data",
            "trust_level": "UNTRUSTED_DATA",
            "is_instruction": False,
            "content": raw_text,
        }
