from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

import pytest

from baatcheet_stt.data.license_policy import assert_private_only
from baatcheet_stt.training.notebook_preflight import (
    run_notebooks_preflight,
    sanitize_cell_source_for_ast,
    validate_notebook_file,
)
from baatcheet_stt.training.reporting import assert_private_only as rep_assert_private_only
from conftest import run_cli

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

EXPECTED_NOTEBOOKS = (
    "baatcheet_stt_colab_indicconformer.ipynb",
    "baatcheet_stt_colab_qwen3_asr.ipynb",
    "baatcheet_stt_kaggle_indicconformer.ipynb",
    "baatcheet_stt_kaggle_qwen3_asr.ipynb",
)


class TestShippedNotebooksPreflight:
    def test_all_four_notebooks_exist_and_pass_preflight(self) -> None:
        for fname in EXPECTED_NOTEBOOKS:
            assert (NOTEBOOKS_DIR / fname).is_file(), f"Missing shipped notebook: {fname}"

        summary = run_notebooks_preflight(NOTEBOOKS_DIR, repo_root=PROJECT_ROOT)
        assert summary["status"] == "passed", f"Preflight failed: {summary}"
        assert summary["notebook_count"] == 4
        assert summary["passed_count"] == 4
        assert summary["failed_count"] == 0
        for res in summary["results"]:
            assert res["passed"] is True, f"{res['path']} failed: {res['errors']}"
            assert all(res["checks"].values())

    def test_preflight_cli_passes_on_notebooks_dir(self) -> None:
        cli_script = PROJECT_ROOT / "scripts" / "cloud" / "preflight_notebooks.py"
        proc = run_cli(
            str(cli_script),
            ["--notebooks-dir", str(NOTEBOOKS_DIR)],
            cwd=PROJECT_ROOT,
            is_script=True,
        )
        assert proc.returncode == 0, f"CLI failed: {proc.stderr}\n{proc.stdout}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == "passed"
        assert payload["passed_count"] == 4

    @pytest.mark.parametrize("fname", EXPECTED_NOTEBOOKS)
    def test_each_notebook_passes_raw_and_extracted_private_ownership(self, fname: str) -> None:
        nb_path = NOTEBOOKS_DIR / fname
        assert assert_private_only(nb_path) is True
        assert rep_assert_private_only([nb_path])["passed"] is True

        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb_data["cells"]):
            text = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
            assert assert_private_only(text=text) is True, f"Cell {idx} failed privacy check in {fname}"

    def test_cloud_training_scripts_support_gpu_precision_and_preserve_contracts(self) -> None:
        qwen_sh = (PROJECT_ROOT / "scripts" / "cloud" / "finetune_qwen3_asr.sh").read_text(encoding="utf-8")
        indic_sh = (PROJECT_ROOT / "scripts" / "cloud" / "finetune_indicconformer.sh").read_text(encoding="utf-8")
        indic_yaml = (PROJECT_ROOT / "scripts" / "cloud" / "indicconformer_finetune.yaml").read_text(encoding="utf-8")

        for needle in ("set -euo pipefail", "PYTHONPATH", "2e-5", "PRECISION", "BF16", "FP16", "is_bf16_supported"):
            assert needle in qwen_sh

        for needle in (
            "set -euo pipefail",
            "PYTHONPATH",
            "HF_TOKEN",
            "Shankar1162",
            "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
            "PRECISION",
            'trainer.precision="$PRECISION"',
            "is_bf16_supported",
        ):
            assert needle in indic_sh

        for needle in ("lr: 5e-5", "weight_decay: 1e-3", "gradient_clip_val: 1.0", "CosineAnnealing"):
            assert needle in indic_yaml

        assert assert_private_only(PROJECT_ROOT / "scripts" / "cloud") is True


class TestPreflightValidatorEdgeAndFailureCases:
    def _copy_valid_notebook(self, tmp_path: Path, name: str = "baatcheet_stt_colab_qwen3_asr.ipynb") -> Path:
        dst = tmp_path / name
        shutil.copyfile(NOTEBOOKS_DIR / name, dst)
        return dst

    def test_sanitize_cell_source_for_ast_handles_magics_and_indented_shell(self) -> None:
        raw = "\n".join(
            [
                "%pip install -q qwen-asr",
                "if True:",
                "    !nvidia-smi",
                "    gpus = !nvidia-smi -L",
                "    x = 1 + 2",
            ]
        )
        sanitized = sanitize_cell_source_for_ast(raw)
        assert "pass  # !nvidia-smi" in sanitized
        assert "gpus = []" in sanitized
        import ast

        ast.parse(sanitized)

        bash_cell = "%%bash\necho hello\n"
        ast.parse(sanitize_cell_source_for_ast(bash_cell))

    def test_rejects_malformed_json_and_wrong_nbformat(self, tmp_path: Path) -> None:
        bad_json = tmp_path / "broken_colab_qwen3_asr.ipynb"
        bad_json.write_text("{not valid json", encoding="utf-8")
        res1 = validate_notebook_file(bad_json, repo_root=PROJECT_ROOT)
        assert res1.passed is False
        assert res1.checks["valid_json_and_nbformat"] is False

        nb_path = self._copy_valid_notebook(tmp_path)
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        data["nbformat"] = 3
        nb_path.write_text(json.dumps(data), encoding="utf-8")
        res2 = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res2.passed is False
        assert res2.checks["valid_json_and_nbformat"] is False

    def test_rejects_python_syntax_error_in_code_cell(self, tmp_path: Path) -> None:
        nb_path = self._copy_valid_notebook(tmp_path)
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        data["cells"].append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["def broken(:\n", "    pass\n"],
            }
        )
        nb_path.write_text(json.dumps(data), encoding="utf-8")
        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["valid_python_syntax"] is False

    def test_rejects_missing_entrypoint_or_hf_wiring(self, tmp_path: Path) -> None:
        nb_path = self._copy_valid_notebook(tmp_path)
        raw = nb_path.read_text(encoding="utf-8").replace("baatcheet_stt.data.cli", "removed_cli")
        raw = raw.replace("ai4bharat/IndicVoices", "removed_corpus")
        nb_path.write_text(raw, encoding="utf-8")
        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["required_entrypoints_wired"] is False
        assert res.checks["gated_hf_and_precision_configured"] is False

    @pytest.mark.parametrize(
        "banned_snippet",
        [
            "# Dataset: MUCS Hinglish",
            "# Dataset: HiACC benchmark",
            "# Source: SLR104",
            "# Source: SLR118",
            "# Tool: espeak-ng",
            "# License: CC-BY-NC-4.0",
            "# License: CC-BY-SA-4.0",
        ],
    )
    def test_rejects_banned_sources_and_licenses(self, tmp_path: Path, banned_snippet: str) -> None:
        nb_path = self._copy_valid_notebook(tmp_path)
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        data["cells"].append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [banned_snippet + "\n"],
            }
        )
        nb_path.write_text(json.dumps(data), encoding="utf-8")
        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["clean_room_licenses_only"] is False

    def test_rejects_paid_gpu_requirement(self, tmp_path: Path) -> None:
        nb_path = self._copy_valid_notebook(tmp_path)
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        data["cells"].append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["assert 'A100' in torch.cuda.get_device_name(0)\n"],
            }
        )
        nb_path.write_text(json.dumps(data), encoding="utf-8")
        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["free_tier_gpu_safe"] is False

    @pytest.mark.parametrize(
        "forbidden_cell_line",
        [
            "model.push_to_hub('public/baatcheet')\n",
            "!hf upload public/baatcheet checkpoints/\n",
            "m9_public_release = True\n",
        ],
    )
    def test_rejects_private_ownership_violations(self, tmp_path: Path, forbidden_cell_line: str) -> None:
        nb_path = self._copy_valid_notebook(tmp_path)
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        data_copy = copy.deepcopy(data)
        data_copy["cells"].append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [forbidden_cell_line],
            }
        )
        nb_path.write_text(json.dumps(data_copy), encoding="utf-8")
        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["private_ownership_verified"] is False

    def test_rejects_string_only_m9_declaration_bypass(self, tmp_path: Path) -> None:
        nb_path = self._copy_valid_notebook(tmp_path)
        raw = nb_path.read_text(encoding="utf-8")
        raw = raw.replace("m9_public_release = False", "dummy_pub = 'm9_public_release = False'")
        raw = raw.replace("m9_excluded = True", "dummy_excl = 'm9_excluded = True'")
        nb_path.write_text(raw, encoding="utf-8")
        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["private_ownership_verified"] is False

    def test_shipped_notebooks_align_gated_corpora_and_qwen_lora_consumption(self) -> None:
        registry = json.loads((PROJECT_ROOT / "data" / "registry" / "sources.json").read_text(encoding="utf-8"))
        by_id = {s["source_id"]: s for s in registry["sources"]}
        assert by_id["vaani_iisc"]["repo_id"] == "ARTPARK-IISc/VAANI"
        assert by_id["lahaja"]["license"] == "MIT"

        for fname in EXPECTED_NOTEBOOKS:
            nb_data = json.loads((NOTEBOOKS_DIR / fname).read_text(encoding="utf-8"))
            joined = "\n".join(
                "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
                for c in nb_data["cells"]
            )
            assert '"vaani_iisc"' in joined
            assert '("lahaja", "ai4bharat/Lahaja", "default", "train", "MIT"' in joined
            if "qwen3_asr" in fname:
                assert "get_peft_model(base_model, lora_cfg)" in joined
                assert "save_pretrained" in joined
