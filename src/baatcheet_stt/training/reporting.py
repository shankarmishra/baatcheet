"""Accuracy reporting and private-ownership enforcement (SPEC §1.3, §4.7)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import re
from typing import Any, Sequence

from baatcheet_stt.training.splitter import atomic_write_text

MEASUREMENT_STATUSES: frozenset[str] = frozenset(
    {
        "measured_local_cpu",
        "measured_cloud_gpu",
        "auth_required_gated",
        "runtime_unavailable_local_cpu",
        "dry_run_stub",
    }
)
MEASURED_STATUSES: frozenset[str] = frozenset(
    {
        "measured_local_cpu",
        "measured_cloud_gpu",
    }
)

_NUMERIC_METRIC_KEYS: tuple[str, ...] = (
    "wer",
    "oi_wer",
    "cer",
    "word_accuracy_pct",
    "oi_word_accuracy_pct",
    "char_accuracy_pct",
    "negation_recall_pct",
    "entity_accuracy_pct",
    "silence_hallucination_rate_pct",
)

_NEGATED_CONFIG_RE = re.compile(
    r"""(?:["']?(?:m9_public_release|public_release|m9_enabled|push_to_hub|upload_to_hub|upload_folder|upload_file)["']?\s*[:=]\s*(?:["'](?:false|no|off|0|none|null)["']|\b(?:false|no|off|0|none|null)\b)|["']?(?:m9_excluded|skip_m9|exclude_m9|no_m9)["']?\s*[:=]\s*(?:["'](?:true|yes|on|1)["']|\b(?:true|yes|on|1)\b))""",
    re.IGNORECASE,
)

_NEGATED_M9_PROSE_RE = re.compile(
    r"""(?:(?:(?:\bno|\bnever|\bskip|\bskipped|\bskipping|\bexclude|\bexcluded|\bexcluding|\bwithout|\bzero|\bban|\bbanned|\bforbid|\bforbidden|\bdisable|\bdisabled)|(?<!\bif\s)(?<!\belif\s)(?<!\bwhile\s)(?<!\bassert\s)(?<!\breturn\s)(?<!\band\s)(?<!\bor\s)\bnot)\s+(?:any\s+|public\s+|hf\s+|release\s+|step\s+|stage\s+)*m9(?![a-z0-9_(.\[:])|(?<![a-z0-9_.])m9(?![a-z0-9_(.\[:])(?:\s+is|\s+are|\s+was)?\s+(?:excluded|skipped|disabled|banned|forbidden|prohibited|omitted|not\s+used|not\s+run))""",
    re.IGNORECASE,
)

_M9_REF_RE = re.compile(r"(?<![a-z0-9])m9(?![a-z0-9])", re.IGNORECASE)

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("push_to_hub", re.compile(r"\bpush_to_hub\b", re.IGNORECASE)),
    ("upload_large_folder", re.compile(r"\bupload_large_folder\b", re.IGNORECASE)),
    ("upload_folder", re.compile(r"\bupload_folder\b", re.IGNORECASE)),
    ("upload_file", re.compile(r"\bupload_file\b", re.IGNORECASE)),
    ("hf_upload_cli", re.compile(r"\b(?:huggingface[-_]cli|hf)\s+(?:upload|repo\s+create)\b", re.IGNORECASE)),
    (
        "hf_upload_cli_list",
        re.compile(
            r"""[\[\(]\s*["'](?:[^"']*[/\\])?(?:huggingface[-_]cli|hf)["']\s*,\s*(?:["']upload["']|["']repo["']\s*,\s*["']create["'])""",
            re.IGNORECASE,
        ),
    ),
    ("open_asr_leaderboard", re.compile(r"open[-_\s]?asr[-_\s]?leaderboard", re.IGNORECASE)),
    (
        "public_release_true",
        re.compile(
            r"""["']?(?:m9_public_release|public_release|push_to_hub|upload_to_hub|m9_enabled)["']?\s*[:=]\s*(?:["'](?:true|yes|on|1)["']|\b(?:true|yes|on|1)\b)""",
            re.IGNORECASE,
        ),
    ),
    (
        "private_flag_false",
        re.compile(
            r"""["']?(?:private|baatcheet_stt_private|baatcheet_tts_private|baatcheet_brain_private|hub_private)["']?\s*[:=]\s*(?:["'](?:false|no|off|0)["']|\b(?:false|no|off|0)\b)""",
            re.IGNORECASE,
        ),
    ),
    (
        "m9_exclusion_false",
        re.compile(
            r"""["']?(?:m9_excluded|skip_m9|exclude_m9|no_m9)["']?\s*[:=]\s*(?:["'](?:false|no|off|0)["']|\b(?:false|no|off|0)\b)""",
            re.IGNORECASE,
        ),
    ),
    ("m9_stage_reference", _M9_REF_RE),
)

_CREATE_REPO_CALL_RE = re.compile(r"\bcreate_repo\s*\(", re.IGNORECASE)
_HF_API_CALL_RE = re.compile(r"\bHfApi\s*\(", re.IGNORECASE)
_HF_API_UPLOAD_TAIL_RE = re.compile(r"\s*\.\s*upload(?:_file|_folder|_large_folder)?\b", re.IGNORECASE)
_PRIVATE_TRUE_ARG_RE = re.compile(r"\bprivate\s*=\s*True\b")
_NONEMPTY_TARGET_TEXT_RE = re.compile(
    r"""["']?(hf_upload_target|upload_target|hub_repo_id)["']?\s*[:=]\s*(?:["']([^"'\r\n]+)["']|([^\s#,}\]]+))""",
    re.IGNORECASE,
)

_FORBIDDEN_TRUE_DICT_KEYS: frozenset[str] = frozenset(
    {"m9_public_release", "public_release", "push_to_hub", "upload_to_hub", "m9_enabled"}
)
_FORBIDDEN_FALSE_DICT_KEYS: frozenset[str] = frozenset(
    {"private", "baatcheet_stt_private", "baatcheet_tts_private", "baatcheet_brain_private", "hub_private"}
)
_NEGATED_M9_DICT_KEYS: frozenset[str] = frozenset(
    {"m9_excluded", "skip_m9", "exclude_m9", "no_m9"}
)
_SAFE_FALSE_M9_DICT_KEYS: frozenset[str] = frozenset(
    {"m9_public_release", "m9_enabled"}
)
_FORBIDDEN_NONEMPTY_TARGET_KEYS: frozenset[str] = frozenset(
    {"hf_upload_target", "upload_target", "hub_repo_id"}
)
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
_SKIP_SCAN_PACKAGE_TAILS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("baatcheet_stt", "data", "license_policy.py"),
        ("baatcheet_stt", "training", "reporting.py"),
    }
)


def _is_self_scanner_file(path: Path) -> bool:
    parts = path.resolve().parts
    return len(parts) >= 3 and tuple(parts[-3:]) in _SKIP_SCAN_PACKAGE_TAILS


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
        low = value.strip().lower()
        if low in {"true", "yes", "on", "1"}:
            return True
        if low in {"false", "no", "off", "0"}:
            return False
    return None


def _strip_comments_and_strings(text: str) -> str:
    """Replace `# ...` comments and string literals with spaces to prevent fake `private=True`."""
    out: list[str] = []
    idx = 0
    n = len(text)
    in_quote: str | None = None
    while idx < n:
        ch = text[idx]
        if in_quote is not None:
            if ch == "\\" and idx + 1 < n:
                out.append("  ")
                idx += 2
                continue
            if ch == in_quote:
                in_quote = None
            out.append("\n" if ch == "\n" else " ")
            idx += 1
        elif ch == "#":
            while idx < n and text[idx] != "\n":
                out.append(" ")
                idx += 1
        elif ch in ("'", '"'):
            in_quote = ch
            out.append(" ")
            idx += 1
        else:
            out.append(ch)
            idx += 1
    return "".join(out)


def _collapse_shell_continuations(content: str) -> str:
    """Collapse non-comment shell line continuations (`\\` + newline)."""
    lines = content.splitlines()
    out: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        while (
            line.rstrip().endswith("\\")
            and not line.lstrip().startswith(("#", "//"))
            and idx + 1 < len(lines)
        ):
            line = line.rstrip()[:-1].rstrip() + " " + lines[idx + 1].lstrip()
            idx += 1
        out.append(line)
        idx += 1
    return "\n".join(out)


def _sanitize_negated_private_declarations(content: str) -> str:
    """Collapse shell line continuations and strip explicit negated M9/upload declarations."""
    collapsed = _collapse_shell_continuations(content)
    sanitized_lines: list[str] = []
    for line in collapsed.splitlines():
        cleaned = _NEGATED_CONFIG_RE.sub("", line)
        cleaned = _NEGATED_M9_PROSE_RE.sub("", cleaned)
        sanitized_lines.append(cleaned)
    return "\n".join(sanitized_lines)


def _scan_balanced_paren_end(text: str, start_idx: int) -> tuple[int, int]:
    """Scan from just after `(` to its matching `)`; returns `(end_idx, final_depth)`."""
    depth = 1
    in_quote: str | None = None
    escaped = False
    idx = start_idx
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if escaped:
            escaped = False
        elif in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
        else:
            if ch == "#":
                while idx < len(text) and text[idx] != "\n":
                    idx += 1
                continue
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
        idx += 1
    return idx, depth


def _find_create_repo_violations(sanitized: str, location: str, violations: list[dict[str, Any]]) -> None:
    for match in _CREATE_REPO_CALL_RE.finditer(sanitized):
        start_idx = match.end()
        idx, depth = _scan_balanced_paren_end(sanitized, start_idx)
        args_str = sanitized[start_idx : idx - 1] if depth == 0 else sanitized[start_idx:]
        code_only_args = _strip_comments_and_strings(args_str)
        if not _PRIVATE_TRUE_ARG_RE.search(code_only_args):
            snippet = sanitized[match.start() : idx]
            violations.append(
                {
                    "file": location,
                    "rule": "public_create_repo",
                    "matched": snippet,
                }
            )


def _find_hf_api_upload_violations(sanitized: str, location: str, violations: list[dict[str, Any]]) -> None:
    for match in _HF_API_CALL_RE.finditer(sanitized):
        idx, depth = _scan_balanced_paren_end(sanitized, match.end())
        if depth != 0:
            continue
        tail_match = _HF_API_UPLOAD_TAIL_RE.match(sanitized[idx:])
        if tail_match:
            violations.append(
                {
                    "file": location,
                    "rule": "hf_api_upload",
                    "matched": sanitized[match.start() : idx + tail_match.end()],
                }
            )


_SVG_PATH_DATA_RE = re.compile(
    r"""(?:\bd|android:pathData)\s*=\s*(?:"[MmLlHhVvCcSsQqTtAaZz0-9.,\s+\-eE]+"|'[MmLlHhVvCcSsQqTtAaZz0-9.,\s+\-eE]+')"""
)


def _scan_text_private(content: str, location: str, violations: list[dict[str, Any]]) -> None:
    loc_path_lower = location.lower().split(":", 1)[0]
    if loc_path_lower.endswith((".svg", ".html", ".htm", ".xml")):
        content = _SVG_PATH_DATA_RE.sub("", content)
    sanitized = _sanitize_negated_private_declarations(content)
    for rule_name, pattern in _FORBIDDEN_PATTERNS:
        match = pattern.search(sanitized)
        if match:
            violations.append(
                {
                    "file": location,
                    "rule": rule_name,
                    "matched": match.group(0),
                }
            )
    _find_hf_api_upload_violations(sanitized, location, violations)
    _find_create_repo_violations(sanitized, location, violations)
    for match in _NONEMPTY_TARGET_TEXT_RE.finditer(sanitized):
        val = (match.group(2) if match.group(2) is not None else match.group(3) or "").strip()
        if val and val.lower() not in {"null", "none", '""', "''"}:
            violations.append(
                {
                    "file": location,
                    "rule": "forbidden_upload_target",
                    "matched": match.group(0),
                }
            )


def _scan_dict_private(obj: Any, location: str, violations: list[dict[str, Any]]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            key_lower = key_str.lower()
            bool_val = _parse_bool_like(value)
            if key_lower in _FORBIDDEN_TRUE_DICT_KEYS and bool_val is True:
                violations.append(
                    {
                        "file": location,
                        "rule": "public_release_true",
                        "matched": f"{key}={value!r}",
                    }
                )
            if key_lower in _FORBIDDEN_FALSE_DICT_KEYS and bool_val is False:
                violations.append(
                    {
                        "file": location,
                        "rule": "private_flag_false",
                        "matched": f"{key}={value!r}",
                    }
                )
            if key_lower in _NEGATED_M9_DICT_KEYS and bool_val is False:
                violations.append(
                    {
                        "file": location,
                        "rule": "m9_exclusion_false",
                        "matched": f"{key}={value!r}",
                    }
                )
            if key_lower in _FORBIDDEN_NONEMPTY_TARGET_KEYS:
                if isinstance(value, str):
                    stripped_val = value.strip()
                    is_nonempty_target = bool(stripped_val and stripped_val.lower() not in {"null", "none"})
                elif value is None or value is False:
                    is_nonempty_target = False
                elif isinstance(value, (list, dict, tuple, set)):
                    is_nonempty_target = len(value) > 0
                else:
                    is_nonempty_target = True
                if is_nonempty_target:
                    violations.append(
                        {
                            "file": location,
                            "rule": "forbidden_upload_target",
                            "matched": f"{key}={value!r}",
                        }
                    )
            if _M9_REF_RE.search(key_str):
                safe_negated_key = (
                    (key_lower in _NEGATED_M9_DICT_KEYS and bool_val is True)
                    or (key_lower in _SAFE_FALSE_M9_DICT_KEYS and bool_val is False)
                )
                if not safe_negated_key:
                    violations.append(
                        {
                            "file": location,
                            "rule": "m9_stage_reference",
                            "matched": key_str,
                        }
                    )
            _scan_dict_private(value, f"{location}.{key}", violations)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_dict_private(item, f"{location}[{idx}]", violations)
    elif isinstance(obj, str):
        _scan_text_private(obj, location, violations)


def _scan_ipynb_private(parsed: Any, location: str, violations: list[dict[str, Any]]) -> None:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("cells"), list):
        _scan_dict_private(parsed, location, violations)
        return
    for key, value in parsed.items():
        if key == "cells":
            for idx, cell in enumerate(value):
                if not isinstance(cell, dict):
                    _scan_dict_private(cell, f"{location}.cells[{idx}]", violations)
                    continue
                source = cell.get("source")
                if isinstance(source, list):
                    cell_text = "".join(str(line) for line in source)
                elif isinstance(source, str):
                    cell_text = source
                else:
                    cell_text = ""
                if cell_text:
                    _scan_text_private(cell_text, f"{location}:cell[{idx}]", violations)
                rest = {k: v for k, v in cell.items() if k != "source"}
                if rest:
                    _scan_dict_private(rest, f"{location}.cells[{idx}]", violations)
        else:
            _scan_dict_private({key: value}, location, violations)


def scan_private_only(paths: Sequence[Path]) -> dict[str, Any]:
    """Scan files or directories for forbidden public HF upload / M9 release targets."""
    files_scanned: list[str] = []
    violations: list[dict[str, Any]] = []

    target_files: list[Path] = []
    seen_resolved: set[Path] = set()
    for p in paths:
        if not p.exists():
            continue
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file():
                    continue
                if any(part in _SKIP_SCAN_DIR_NAMES for part in child.parts):
                    continue
                if _is_binary_unscanned_file(child):
                    continue
                if _is_self_scanner_file(child):
                    continue
                resolved = child.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    target_files.append(child)
        elif p.is_file():
            resolved = p.resolve()
            if (
                not _is_binary_unscanned_file(p)
                and resolved not in seen_resolved
                and not _is_self_scanner_file(p)
            ):
                seen_resolved.add(resolved)
                target_files.append(p)

    for file_path in target_files:
        files_scanned.append(str(file_path))
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            violations.append({"file": str(file_path), "rule": "read_error", "detail": str(exc)})
            continue

        suffix = file_path.suffix.lower()
        if suffix == ".ipynb":
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                _scan_text_private(content, str(file_path), violations)
            else:
                _scan_ipynb_private(parsed, str(file_path), violations)
            continue

        if suffix == ".json":
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                _scan_text_private(content, str(file_path), violations)
            else:
                _scan_dict_private(parsed, str(file_path), violations)
            continue

        if suffix == ".jsonl":
            for line_no, raw_line in enumerate(content.splitlines(), start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    _scan_text_private(stripped, f"{file_path}:{line_no}", violations)
                else:
                    _scan_dict_private(parsed, f"{file_path}:{line_no}", violations)
            continue

        _scan_text_private(content, str(file_path), violations)

    return {
        "passed": len(violations) == 0,
        "files_scanned": files_scanned,
        "violations": violations,
    }


def assert_private_only(paths: Sequence[Path]) -> dict[str, Any]:
    """Assert zero public HF release/upload targets exist in scanned paths."""
    result = scan_private_only(paths)
    if not result["passed"]:
        raise ValueError(f"Private-ownership violation detected: {result['violations']}")
    return result


def build_stage_metrics_block(
    measurement_status: str,
    metrics: dict[str, Any] | None = None,
    detail: str = "",
    command: str = "",
    model_path: str = "",
) -> dict[str, Any]:
    """Construct a stage metric dict honoring closed `measurement_status` and null rules."""
    if measurement_status not in MEASUREMENT_STATUSES:
        raise ValueError(
            f"Invalid measurement_status {measurement_status!r}; "
            f"must be one of {sorted(MEASUREMENT_STATUSES)}"
        )

    is_measured = measurement_status in MEASURED_STATUSES and metrics is not None
    block: dict[str, Any] = {
        "measurement_status": measurement_status,
        "detail": detail,
    }
    if command:
        block["command"] = command
    if model_path:
        block["model_path"] = model_path

    if is_measured and metrics is not None:
        block["count"] = int(metrics.get("count", 0))
        for key in _NUMERIC_METRIC_KEYS:
            val = metrics.get(key)
            block[key] = float(val) if val is not None else None
        block["slices"] = metrics.get("slices", {})
    else:
        block["count"] = int(metrics.get("count", 0)) if metrics else 0
        for key in _NUMERIC_METRIC_KEYS:
            block[key] = None
        block["slices"] = {}

    return block


def build_accuracy_report(
    split_name: str,
    split_sha256: str | None,
    indicconformer_baseline: dict[str, Any],
    qwen3_baseline: dict[str, Any],
    indicconformer_post_ft: dict[str, Any] | None = None,
    qwen3_post_ft: dict[str, Any] | None = None,
    indicconformer_ci: dict[str, Any] | None = None,
    qwen3_ci: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical `accuracy_report.json` payload."""
    default_post_indic = build_stage_metrics_block(
        measurement_status="runtime_unavailable_local_cpu",
        detail="Cloud GPU fine-tuning not yet executed; run scripts/cloud/finetune_indicconformer.sh on GPU.",
        command="bash scripts/cloud/finetune_indicconformer.sh",
    )
    default_post_qwen = build_stage_metrics_block(
        measurement_status="runtime_unavailable_local_cpu",
        detail="Cloud GPU fine-tuning not yet executed; run scripts/cloud/finetune_qwen3_asr.sh on GPU.",
        command="bash scripts/cloud/finetune_qwen3_asr.sh",
    )
    default_ci = {
        "status": "unmeasured",
        "reps": 10000,
        "seed": 7,
        "ci_low": None,
        "ci_high": None,
        "observed_diff_oi_wer": None,
        "b_significantly_better_than_a": None,
    }

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_name": split_name,
        "split_sha256": split_sha256,
        "private_ownership": {
            "baatcheet_stt_private": True,
            "baatcheet_tts_private": True,
            "baatcheet_brain_private": True,
            "m9_public_release": False,
        },
        "cloud_gpu_commands": {
            "finetune_qwen3_asr": "bash scripts/cloud/finetune_qwen3_asr.sh",
            "finetune_indicconformer": "bash scripts/cloud/finetune_indicconformer.sh",
            "evaluate_cloud_stt": "python scripts/cloud/evaluate_cloud_stt.py --stage both",
        },
        "models": {
            "indicconformer": {
                "model_id": "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
                "license": "MIT",
                "hf_account": "Shankar1162",
                "baseline": indicconformer_baseline,
                "post_finetune": indicconformer_post_ft or default_post_indic,
                "paired_bootstrap_ci_95": indicconformer_ci or dict(default_ci),
            },
            "qwen3_asr": {
                "model_id": "Qwen/Qwen3-ASR-1.7B",
                "local_cpu_candidate": "Qwen/Qwen3-ASR-0.6B",
                "license": "Apache-2.0",
                "baseline": qwen3_baseline,
                "post_finetune": qwen3_post_ft or default_post_qwen,
                "paired_bootstrap_ci_95": qwen3_ci or dict(default_ci),
            },
        },
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val:.2f}%" if val is not None else "null (unmeasured)"


def _fmt_rate(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "null"


def render_accuracy_markdown(report: dict[str, Any]) -> str:
    """Render human-readable `accuracy_report.md` from `accuracy_report.json` payload."""
    priv = report.get("private_ownership", {})
    lines = [
        "# Baatcheet-STT Baseline vs Post-Fine-Tuning Accuracy Report",
        "",
        f"- **Generated At (UTC)**: `{report.get('generated_at')}`",
        f"- **Evaluation Split**: `{report.get('split_name')}` (SHA-256: `{report.get('split_sha256')}`)",
        f"- **Private Ownership**: `baatcheet_stt_private={priv.get('baatcheet_stt_private')}`, "
        f"`m9_public_release={priv.get('m9_public_release')}`",
        "",
        "## Model Accuracy Summary",
        "",
        "| Model | Stage | Measurement Status | OI-Word Acc % | Word Acc % | Char Acc % | OI-WER | WER | Negation Recall % | Silence Hallucination % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    models = report.get("models", {})
    for model_key, label in (("indicconformer", "IndicConformer 120M"), ("qwen3_asr", "Qwen3-ASR")):
        model_info = models.get(model_key, {})
        for stage_key, stage_label in (("baseline", "Baseline"), ("post_finetune", "Post-FT")):
            st = model_info.get(stage_key, {})
            lines.append(
                f"| {label} | {stage_label} | `{st.get('measurement_status')}` | "
                f"{_fmt_pct(st.get('oi_word_accuracy_pct'))} | "
                f"{_fmt_pct(st.get('word_accuracy_pct'))} | "
                f"{_fmt_pct(st.get('char_accuracy_pct'))} | "
                f"{_fmt_rate(st.get('oi_wer'))} | "
                f"{_fmt_rate(st.get('wer'))} | "
                f"{_fmt_pct(st.get('negation_recall_pct'))} | "
                f"{_fmt_pct(st.get('silence_hallucination_rate_pct'))} |"
            )

    lines.extend(["", "## Measurement Details & Paired Bootstrap 95% CI", ""])
    for model_key, label in (("indicconformer", "IndicConformer 120M"), ("qwen3_asr", "Qwen3-ASR")):
        model_info = models.get(model_key, {})
        base = model_info.get("baseline", {})
        post = model_info.get("post_finetune", {})
        ci = model_info.get("paired_bootstrap_ci_95", {})
        lines.append(f"### {label} (`{model_info.get('model_id')}`)")
        lines.append(f"- **Baseline status**: `{base.get('measurement_status')}` — {base.get('detail', '')}")
        lines.append(f"- **Post-FT status**: `{post.get('measurement_status')}` — {post.get('detail', '')}")
        if ci.get("status") == "measured":
            lines.append(
                f"- **Speaker-Clustered Paired Bootstrap 95% CI (OI-WER diff)**: "
                f"`[{ci.get('ci_low')}, {ci.get('ci_high')}]` "
                f"(observed={ci.get('observed_diff_oi_wer')}, better={ci.get('b_significantly_better_than_a')})"
            )
        else:
            lines.append("- **Speaker-Clustered Paired Bootstrap 95% CI**: `unmeasured` (awaiting paired baseline + post-FT GPU measurements)")
        lines.append("")

        slices = base.get("slices") or {}
        if slices:
            lines.append(f"#### {label} Baseline Slices")
            lines.append("| Slice | Clips | OI-Word Acc % | Word Acc % | OI-WER |")
            lines.append("|---|---:|---:|---:|---:|")
            for slice_name, sm in slices.items():
                lines.append(
                    f"| `{slice_name}` | {sm.get('count', 0)} | "
                    f"{_fmt_pct(sm.get('oi_word_accuracy_pct'))} | "
                    f"{_fmt_pct(sm.get('word_accuracy_pct'))} | "
                    f"{_fmt_rate(sm.get('oi_wer'))} |"
                )
            lines.append("")

    cmds = report.get("cloud_gpu_commands", {})
    lines.extend(
        [
            "## Cloud GPU Fine-Tuning & Evaluation Commands",
            "",
            "```bash",
            cmds.get("finetune_qwen3_asr", "bash scripts/cloud/finetune_qwen3_asr.sh"),
            cmds.get("finetune_indicconformer", "bash scripts/cloud/finetune_indicconformer.sh"),
            cmds.get("evaluate_cloud_stt", "python scripts/cloud/evaluate_cloud_stt.py --stage both"),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_accuracy_reports(report: dict[str, Any], report_dir: Path) -> tuple[Path, Path]:
    """Write `accuracy_report.json` and `accuracy_report.md` atomically."""
    priv = report.get("private_ownership", {})
    if priv.get("m9_public_release") is not False:
        raise ValueError("m9_public_release must strictly be False")
    for flag in ("baatcheet_stt_private", "baatcheet_tts_private", "baatcheet_brain_private"):
        if priv.get(flag) is not True:
            raise ValueError(f"{flag} must strictly be True")

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "accuracy_report.json"
    md_path = report_dir / "accuracy_report.md"

    atomic_write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    atomic_write_text(md_path, render_accuracy_markdown(report))
    return json_path, md_path
