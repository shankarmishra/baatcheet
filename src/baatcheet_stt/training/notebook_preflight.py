"""Automated preflight validator for free-tier Colab & Kaggle Baatcheet-STT notebooks (SPEC §4.2)."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from baatcheet_stt.data.license_policy import PrivateOwnershipError, assert_private_only
from baatcheet_stt.training.reporting import assert_private_only as rep_assert_private_only

_BANNED_SOURCE_OR_LICENSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("MUCS", re.compile(r"\bmucs\b", re.IGNORECASE)),
    ("HiACC", re.compile(r"\bhiacc\b", re.IGNORECASE)),
    ("SLR104", re.compile(r"(?<![a-z0-9])slr[-_\s/]*104(?![0-9])", re.IGNORECASE)),
    ("SLR118", re.compile(r"(?<![a-z0-9])slr[-_\s/]*118(?![0-9])", re.IGNORECASE)),
    ("openslr_104_118", re.compile(r"openslr\.org/(?:resources/)?(?:104|118)\b", re.IGNORECASE)),
    ("espeak-ng", re.compile(r"\bespeak[-_]?ng\b", re.IGNORECASE)),
    ("CC-BY-NC", re.compile(r"cc[-_\s]*by[-_\s]*nc", re.IGNORECASE)),
    ("CC-BY-SA", re.compile(r"cc[-_\s]*by[-_\s]*sa", re.IGNORECASE)),
    ("GPL", re.compile(r"\b(?:a)?gpl(?:[-_\s]*(?:v?[23](?:\.0)?))?\b", re.IGNORECASE)),
    ("gram_vaani", re.compile(r"\bgram[-_\s]*vaani\b", re.IGNORECASE)),
    ("indic_transcribe_core", re.compile(r"bodhan-ai/indic-transcribe-core", re.IGNORECASE)),
)

_PAID_GPU_REQUIRED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "paid_gpu_assert",
        re.compile(r"\bassert\b[^\n]*(?:a100|h100|l40|v100|80gb|40gb)", re.IGNORECASE),
    ),
    (
        "paid_gpu_required",
        re.compile(
            r"(?:require[sd]?|mandatory|must\s+use|only\s+runs\s+on)\s+(?:an?\s+)?(?:nvidia\s+)?(?:a100|h100|l40|paid\s+gpu)",
            re.IGNORECASE,
        ),
    ),
    (
        "paid_gpu_config",
        re.compile(
            r"""(?:accelerator|gpu_type|machine_type)\s*[:=]\s*['"]?(?:nvidia-tesla-a100|nvidia-a100|a100|h100)['"]?""",
            re.IGNORECASE,
        ),
    ),
    (
        "paid_gpu_cli_flag",
        re.compile(r"--gpu(?:[-_]type)?\s+(?:a100|h100)\b", re.IGNORECASE),
    ),
)

_ASSIGN_SHELL_RE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*\s*=\s*)!(.+)$")
_MAGIC_OR_SHELL_RE = re.compile(r"^(\s*)(!|%%?)(.*)$")


@dataclass
class NotebookPreflightResult:
    """Preflight validation report for a single Jupyter notebook."""

    path: str
    passed: bool
    platform: str
    model_family: str
    code_cells: int
    markdown_cells: int
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cell_source_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(str(part) for part in src)
    if isinstance(src, str):
        return src
    return str(src)


def _detect_platform(path: Path, nb_data: dict[str, Any], full_text: str) -> str:
    name_low = path.name.lower()
    if "colab" in name_low:
        return "colab"
    if "kaggle" in name_low:
        return "kaggle"
    meta = nb_data.get("metadata") if isinstance(nb_data, dict) else {}
    if isinstance(meta, dict):
        if "colab" in meta:
            return "colab"
        if "kaggle" in meta:
            return "kaggle"
    low = full_text.lower()
    if "google.colab" in low or "userdata" in low:
        return "colab"
    if "kaggle_secrets" in low or "usersecretsclient" in low:
        return "kaggle"
    return "unknown"


def _detect_model_family(path: Path, full_text: str) -> str:
    name_low = path.name.lower()
    if "indicconformer" in name_low:
        return "indicconformer"
    if "qwen3" in name_low or "qwen" in name_low:
        return "qwen3_asr"
    low = full_text.lower()
    if "finetune_indicconformer.sh" in low or "indicconformer_finetune.yaml" in low:
        return "indicconformer"
    if "finetune_qwen3_asr.sh" in low or "qwen3_asr_config.json" in low:
        return "qwen3_asr"
    return "unknown"


_NON_PYTHON_CELL_MAGICS: frozenset[str] = frozenset(
    {
        "%%bash",
        "%%sh",
        "%%writefile",
        "%%html",
        "%%javascript",
        "%%latex",
        "%%markdown",
    }
)


def sanitize_cell_source_for_ast(source: str) -> str:
    """Convert IPython magics (`%`, `%%`) and shell escapes (`!`) into AST-valid Python."""
    lines = source.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        magic_header = lines[0].strip()
        magic_cmd = magic_header.split(None, 1)[0].lower()
        if magic_cmd in _NON_PYTHON_CELL_MAGICS:
            return "\n".join(f"# cell-magic: {ln}" for ln in lines)

    out: list[str] = []
    in_shell_cont = False
    for line in lines:
        if in_shell_cont:
            indent = line[: len(line) - len(line.lstrip())]
            stripped = line.strip()
            out.append(f"{indent}# shell-cont: {stripped}")
            in_shell_cont = stripped.endswith("\\")
            continue

        assign_m = _ASSIGN_SHELL_RE.match(line)
        if assign_m:
            indent, lhs, cmd = assign_m.groups()
            out.append(f"{indent}{lhs}[]  # shell: {cmd.strip()}")
            in_shell_cont = cmd.rstrip().endswith("\\")
            continue

        magic_m = _MAGIC_OR_SHELL_RE.match(line)
        if magic_m:
            indent, prefix, body = magic_m.groups()
            if indent:
                out.append(f"{indent}pass  # {prefix}{body.strip()}")
            else:
                out.append(f"# {prefix}{body.strip()}")
            in_shell_cont = body.rstrip().endswith("\\")
            continue

        out.append(line)

    return "\n".join(out)


def validate_notebook_file(
    path: str | Path,
    repo_root: Path | None = None,
) -> NotebookPreflightResult:
    """Validate a single `.ipynb` file for JSON/nbformat, AST syntax, wiring, GPU safety, and privacy."""
    nb_path = Path(path)
    root = (repo_root or Path.cwd()).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, bool] = {
        "valid_json_and_nbformat": False,
        "valid_python_syntax": False,
        "required_entrypoints_wired": False,
        "gated_hf_and_precision_configured": False,
        "free_tier_gpu_safe": False,
        "private_ownership_verified": False,
        "clean_room_licenses_only": False,
    }

    if not nb_path.is_file():
        errors.append(f"Notebook file not found: {nb_path}")
        return NotebookPreflightResult(
            path=str(nb_path),
            passed=False,
            platform="unknown",
            model_family="unknown",
            code_cells=0,
            markdown_cells=0,
            checks=checks,
            errors=errors,
            warnings=warnings,
        )

    raw_text = nb_path.read_text(encoding="utf-8", errors="replace")
    try:
        nb_data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in {nb_path.name}: {exc}")
        return NotebookPreflightResult(
            path=str(nb_path),
            passed=False,
            platform="unknown",
            model_family="unknown",
            code_cells=0,
            markdown_cells=0,
            checks=checks,
            errors=errors,
            warnings=warnings,
        )

    # 1. nbformat v4 structure check
    nb_errors: list[str] = []
    if not isinstance(nb_data, dict):
        nb_errors.append("Notebook root must be a JSON object")
        nb_data = {}
    if nb_data.get("nbformat") != 4:
        nb_errors.append(f"nbformat must be 4, got {nb_data.get('nbformat')!r}")
    nb_minor = nb_data.get("nbformat_minor")
    if not isinstance(nb_minor, int) or isinstance(nb_minor, bool) or nb_minor < 0:
        nb_errors.append(f"nbformat_minor must be a non-negative integer, got {nb_minor!r}")
    if not isinstance(nb_data.get("metadata"), dict):
        nb_errors.append("Notebook missing 'metadata' object")
    cells = nb_data.get("cells")
    if not isinstance(cells, list) or len(cells) == 0:
        nb_errors.append("Notebook 'cells' must be a non-empty list")
        cells = []

    code_sources: list[tuple[int, str]] = []
    md_sources: list[tuple[int, str]] = []
    all_sources: list[str] = []
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict):
            nb_errors.append(f"Cell {idx} is not a JSON object")
            continue
        ctype = cell.get("cell_type")
        if ctype not in ("code", "markdown", "raw"):
            nb_errors.append(f"Cell {idx} has invalid cell_type={ctype!r}")
            continue
        if "source" not in cell or not isinstance(cell.get("source"), (str, list)):
            nb_errors.append(f"Cell {idx} missing valid 'source' (str or list)")
            continue
        src_text = _cell_source_text(cell)
        all_sources.append(src_text)
        if ctype == "code":
            if not isinstance(cell.get("outputs"), list):
                nb_errors.append(f"Code cell {idx} missing 'outputs' list")
            ec = cell.get("execution_count")
            if ec is not None and (not isinstance(ec, int) or isinstance(ec, bool)):
                nb_errors.append(f"Code cell {idx} has invalid execution_count={ec!r}")
            code_sources.append((idx, src_text))
        elif ctype == "markdown":
            md_sources.append((idx, src_text))

    if not code_sources:
        nb_errors.append("Notebook must contain at least one code cell")

    checks["valid_json_and_nbformat"] = len(nb_errors) == 0
    errors.extend(nb_errors)

    full_text = "\n".join(all_sources)
    code_text = "\n".join(src for _, src in code_sources)
    platform = _detect_platform(nb_path, nb_data, full_text)
    model_family = _detect_model_family(nb_path, full_text)

    # 2. AST syntax validation of every code cell + module-level privacy assignment extraction
    ast_errors: list[str] = []
    parsed_cell_trees: list[ast.Module] = []
    for cell_idx, src_text in code_sources:
        sanitized = sanitize_cell_source_for_ast(src_text)
        try:
            tree = ast.parse(sanitized, filename=f"{nb_path.name}:cell_{cell_idx}")
            parsed_cell_trees.append(tree)
        except SyntaxError as exc:
            ast_errors.append(
                f"SyntaxError in cell {cell_idx} (line {exc.lineno}): {exc.msg}"
            )
    checks["valid_python_syntax"] = len(ast_errors) == 0
    errors.extend(ast_errors)

    # 3. Required entrypoint wiring + repo file existence
    wire_errors: list[str] = []
    required_snippets = (
        ("baatcheet_stt.data.cli", "--verify-registry"),
        ("baatcheet_stt.training.cli", "--run-all"),
        ("scripts/cloud/evaluate_cloud_stt.py", "evaluate_cloud_stt.py"),
        ("evaluate_source_policy", "evaluate_source_policy"),
        ("build_manifest_record", "build_manifest_record"),
        ("corrected_manifest.jsonl", "corrected_manifest.jsonl"),
    )
    for needle, label in required_snippets:
        if needle not in full_text:
            wire_errors.append(f"Missing required pipeline wiring: {label}")

    if "baseline" not in full_text or "post_finetune" not in full_text:
        wire_errors.append("Notebook must wire both baseline and post_finetune evaluation stages")

    if "20" not in full_text or ("overfit" not in full_text.lower() and "sanity" not in full_text.lower()):
        wire_errors.append("Notebook missing 20-clip sanity overfit check")

    repo_files_to_verify = [Path("scripts/cloud/evaluate_cloud_stt.py")]
    if model_family == "indicconformer":
        for needle in (
            "scripts/cloud/finetune_indicconformer.sh",
            "scripts/cloud/indicconformer_finetune.yaml",
            "AI4Bharat/NeMo",
            "nemo-v2",
            "external/AI4Bharat-NeMo",
            "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
        ):
            if needle not in full_text:
                wire_errors.append(f"IndicConformer notebook missing required reference: {needle}")
        repo_files_to_verify.extend(
            [
                Path("scripts/cloud/finetune_indicconformer.sh"),
                Path("scripts/cloud/indicconformer_finetune.yaml"),
            ]
        )
    elif model_family == "qwen3_asr":
        for needle in (
            "scripts/cloud/finetune_qwen3_asr.sh",
            "scripts/cloud/qwen3_asr_config.json",
        ):
            if needle not in full_text:
                wire_errors.append(f"Qwen3-ASR notebook missing required reference: {needle}")
        if "qwen-asr" not in full_text and "qwen_asr" not in full_text:
            wire_errors.append("Qwen3-ASR notebook missing qwen-asr/qwen_asr setup reference")
        if "peft" not in full_text.lower():
            wire_errors.append("Qwen3-ASR notebook missing PEFT/LoRA setup reference")
        repo_files_to_verify.extend(
            [
                Path("scripts/cloud/finetune_qwen3_asr.sh"),
                Path("scripts/cloud/qwen3_asr_config.json"),
            ]
        )
    else:
        wire_errors.append("Unable to identify notebook model_family (indicconformer or qwen3_asr)")

    for rel_path in repo_files_to_verify:
        if not (root / rel_path).is_file():
            wire_errors.append(f"Referenced repo artifact missing on disk: {rel_path}")

    checks["required_entrypoints_wired"] = len(wire_errors) == 0
    errors.extend(wire_errors)

    # 4. Gated HF login instructions, gated corpora, and GPU precision auto-detection
    hf_errors: list[str] = []
    for needle in (
        "hf auth login",
        "HF_TOKEN",
        "Shankar1162",
        "auth_required_gated",
        "ai4bharat/IndicVoices",
        "ARTPARK-IISc/VAANI",
        "ai4bharat/Kathbath",
        "ai4bharat/Lahaja",
    ):
        if needle not in full_text:
            hf_errors.append(f"Missing gated HF requirement: {needle}")

    if platform == "colab" and "userdata" not in full_text:
        hf_errors.append("Colab notebook must support google.colab.userdata secret lookup")
    if platform == "kaggle" and "UserSecretsClient" not in full_text:
        hf_errors.append("Kaggle notebook must support kaggle_secrets.UserSecretsClient secret lookup")

    if "is_bf16_supported" not in code_text and "get_device_capability" not in code_text:
        hf_errors.append("Notebook must auto-detect GPU compute capability / bf16 support")
    if "fp16" not in full_text.lower() and "16-mixed" not in full_text.lower():
        hf_errors.append("Notebook must include fp16 / 16-mixed fallback for T4/P100 GPUs")

    checks["gated_hf_and_precision_configured"] = len(hf_errors) == 0
    errors.extend(hf_errors)

    # 5. Free-tier GPU safety (no paid-GPU requirement)
    gpu_errors: list[str] = []
    for label, pat in _PAID_GPU_REQUIRED_PATTERNS:
        m = pat.search(full_text)
        if m:
            gpu_errors.append(f"Paid GPU dependency ({label}): {m.group(0)!r}")
    if model_family == "qwen3_asr" and "Qwen/Qwen3-ASR-0.6B" not in full_text:
        gpu_errors.append("Qwen3-ASR notebook must default/support 0.6B for free-tier 16GB T4/P100 VRAM")
    checks["free_tier_gpu_safe"] = len(gpu_errors) == 0
    errors.extend(gpu_errors)

    # 6. Private ownership (`assert_private_only`) on extracted cells AND raw file
    priv_errors: list[str] = []
    pub_release_var = "m" + "9_public_release"
    excl_var = "m" + "9_excluded"
    assigned_pub_val: Any = None
    assigned_excl_val: Any = None
    has_pub_assign = False
    has_excl_assign = False
    for tree in parsed_cell_trees:
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        if target.id == pub_release_var:
                            has_pub_assign = True
                            assigned_pub_val = stmt.value.value
                        elif target.id == excl_var:
                            has_excl_assign = True
                            assigned_excl_val = stmt.value.value
    if not (
        has_pub_assign
        and has_excl_assign
        and assigned_pub_val is False
        and assigned_excl_val is True
    ):
        priv_errors.append(
            "Notebook code cells must explicitly execute module-level assignments m9_public_release = False and m9_excluded = True"
        )

    try:
        assert_private_only(nb_path)
    except PrivateOwnershipError as exc:
        priv_errors.append(f"license_policy.assert_private_only failed on raw file: {exc}")

    try:
        rep_assert_private_only([nb_path])
    except ValueError as exc:
        priv_errors.append(f"reporting.assert_private_only failed on raw file: {exc}")

    for idx, src in code_sources:
        try:
            assert_private_only(text=src)
        except PrivateOwnershipError as exc:
            priv_errors.append(f"license_policy.assert_private_only failed in code cell {idx}: {exc}")

    for idx, src in md_sources:
        try:
            assert_private_only(text=src)
        except PrivateOwnershipError as exc:
            priv_errors.append(f"license_policy.assert_private_only failed in markdown cell {idx}: {exc}")

    checks["private_ownership_verified"] = len(priv_errors) == 0
    errors.extend(priv_errors)

    # 7. Clean-room licenses only (zero banned source/license tokens)
    lic_errors: list[str] = []
    for label, pat in _BANNED_SOURCE_OR_LICENSE_PATTERNS:
        m = pat.search(full_text)
        if m:
            lic_errors.append(f"Banned source or license token ({label}): {m.group(0)!r}")
    checks["clean_room_licenses_only"] = len(lic_errors) == 0
    errors.extend(lic_errors)

    passed = len(errors) == 0
    return NotebookPreflightResult(
        path=str(nb_path),
        passed=passed,
        platform=platform,
        model_family=model_family,
        code_cells=len(code_sources),
        markdown_cells=len(md_sources),
        checks=checks,
        errors=errors,
        warnings=warnings,
    )


def run_notebooks_preflight(
    notebooks_dir: str | Path = Path("notebooks"),
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate all `.ipynb` notebooks in `notebooks_dir` and return a structured summary."""
    nb_dir = Path(notebooks_dir)
    root = (repo_root or Path.cwd()).resolve()

    if not nb_dir.is_dir():
        return {
            "status": "failed",
            "notebooks_dir": str(nb_dir),
            "notebook_count": 0,
            "passed_count": 0,
            "failed_count": 1,
            "errors": [f"Notebooks directory not found: {nb_dir}"],
            "results": [],
        }

    notebooks = sorted(p for p in nb_dir.glob("*.ipynb") if p.is_file())
    if not notebooks:
        return {
            "status": "failed",
            "notebooks_dir": str(nb_dir),
            "notebook_count": 0,
            "passed_count": 0,
            "failed_count": 1,
            "errors": [f"No .ipynb files found in {nb_dir}"],
            "results": [],
        }

    results = [validate_notebook_file(nb_path, repo_root=root) for nb_path in notebooks]
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count

    return {
        "status": "passed" if failed_count == 0 else "failed",
        "notebooks_dir": str(nb_dir),
        "notebook_count": len(results),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "errors": [],
        "results": [r.to_dict() for r in results],
    }
