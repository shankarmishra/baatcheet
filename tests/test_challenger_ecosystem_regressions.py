"""Independent Gate 2 Challenger regression tests for Baatcheet ecosystem."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from baatcheet_stt.data.license_policy import (
    PrivateOwnershipError,
    assert_private_only,
    evaluate_source_policy,
    validate_manifest_record_license,
)
from baatcheet_stt.training.notebook_preflight import (
    sanitize_cell_source_for_ast,
    validate_notebook_file,
)
from baatcheet_stt.training.reporting import assert_private_only as rep_assert_private_only
from baatcheet_tts import T1TextBrain

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _minimal_valid_notebook_dict() -> dict:
    code = "\n".join(
        [
            "import torch",
            "m9_public_release = False",
            "m9_excluded = True",
            "precision = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'",
            "from google.colab import userdata",
            "# hf auth login Shankar1162 auth_required_gated",
            "# ai4bharat/IndicVoices ARTPARK-IISc/VAANI ai4bharat/Kathbath ai4bharat/Lahaja",
            "# evaluate_source_policy build_manifest_record corrected_manifest.jsonl",
            "# python -m baatcheet_stt.data.cli --verify-registry",
            "# python -m baatcheet_stt.training.cli --run-all",
            "# python scripts/cloud/evaluate_cloud_stt.py --stage baseline",
            "# 20 clip sanity overfit check",
            "# python scripts/cloud/evaluate_cloud_stt.py --stage post_finetune",
            "# qwen-asr peft Qwen/Qwen3-ASR-0.6B scripts/cloud/qwen3_asr_config.json scripts/cloud/finetune_qwen3_asr.sh",
        ]
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code,
            }
        ],
    }


class TestLicenseAndIpynbEvasion:
    @pytest.mark.parametrize(
        "banned_license",
        [
            "cc0-nc",
            "cc0-sa",
            "cc-by-nc-sa",
            "cc-by-nc-sa-4.0",
            "gpl-3.0",
            "agpl-3.0",
            "cc0%2Dnc",
            "cc0%252Dsa",
        ],
    )
    def test_rejects_tricky_banned_licenses(self, banned_license: str) -> None:
        decision = evaluate_source_policy(source_id="clean_src", raw_license=banned_license)
        assert decision.allowed is False

    @pytest.mark.parametrize(
        "banned_source",
        [
            "slr104",
            "slr%31%30%34",
            "https%3A%2F%2Fwww.openslr.org%2Fresources%2F104%2F",
            "https%253A%252F%252Fwww.openslr.org%252Fresources%252F104",
            "espeak%2Dng",
            "bodhan-ai%2Findic-transcribe-core",
            "mucs%20hinglish",
        ],
    )
    def test_rejects_url_encoded_banned_sources(self, banned_source: str) -> None:
        decision = evaluate_source_policy(source_id=banned_source, raw_license="CC-BY-4.0")
        assert decision.allowed is False
        rec_dec = validate_manifest_record_license(
            {
                "source_id": "clean_looking",
                "license": "CC-BY-4.0",
                "audio_filepath": "data/audio/sample.wav",
                "url": banned_source,
            }
        )
        assert rec_dec.allowed is False

    @pytest.mark.parametrize(
        "cell_source",
        [
            ["model.push_to_hub('org/repo')\n"],
            ["model.push_", "to_hub('org/repo')\n"],
            ["create_repo('org/repo', private=False)\n"],
            ['s = \'{"m9_public_release": true}\'\n'],
            ['cmd = "python -c \\"model.push_to_hub(\'a\')\\""\n'],
        ],
    )
    def test_ipynb_private_evasions_blocked_by_both_scanners(
        self, tmp_path: Path, cell_source: list[str]
    ) -> None:
        nb_path = tmp_path / "evasion.ipynb"
        nb_path.write_text(
            json.dumps(
                {
                    "nbformat": 4,
                    "nbformat_minor": 5,
                    "metadata": {},
                    "cells": [
                        {
                            "cell_type": "code",
                            "execution_count": None,
                            "metadata": {},
                            "outputs": [],
                            "source": cell_source,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(nb_path)
        with pytest.raises(ValueError):
            rep_assert_private_only([nb_path])

    def test_binary_assets_in_android_and_design_dirs_do_not_break_private_scan(self) -> None:
        """SPEC AC-7 requires assert_private_only to pass on android and design deliverable dirs."""
        wrapper_dir = PROJECT_ROOT / "android" / "gradle" / "wrapper"
        fonts_dir = PROJECT_ROOT / "design" / "figma" / "assets" / "fonts"
        screenshots_dir = PROJECT_ROOT / "design" / "figma" / "screenshots"

        assert (wrapper_dir / "gradle-wrapper.jar").is_file()
        assert (fonts_dir / "AnekDevanagari-Variable.woff2").is_file()
        assert any(screenshots_dir.glob("*.png"))

        assert assert_private_only(wrapper_dir) is True
        assert assert_private_only(fonts_dir) is True
        assert rep_assert_private_only([wrapper_dir, fonts_dir, screenshots_dir])["passed"] is True


class TestTtsT1AdversarialBoundaries:
    def test_boundary_inputs_and_pairs(self) -> None:
        brain = T1TextBrain()

        assert brain.normalize("₹0").normalized_text == "शून्य रुपये"
        assert brain.normalize("₹1,25,00,000").normalized_text == "एक करोड़ पच्चीस लाख रुपये"
        assert brain.normalize("1:30 PM").normalized_text == "दोपहर डेढ़ बजे"
        assert brain.normalize("2:30 AM").normalized_text == "रात ढाई बजे"
        assert brain.normalize("12:45").normalized_text == "पौने एक बजे"
        assert "बारह बजकर पांच मिनट" in brain.normalize("00:05").normalized_text
        assert brain.normalize("29/02/2024").normalized_text == "उनतीस फ़रवरी दो हज़ार चौबीस"
        assert "प्लस नौ एक" in brain.normalize("+91-9876543210").normalized_text

        otp_res = brain.normalize("OTP 482910 hai")
        assert "ओ टी पी" in otp_res.normalized_text and "चार आठ दो" in otp_res.normalized_text

        dr_res = brain.normalize("Dr. Sharma ne MRI & UPI check kiya")
        assert "डॉक्टर शर्मा" in dr_res.normalized_text
        assert "एम आर आई" in dr_res.normalized_text
        assert "यू पी आई" in dr_res.normalized_text

        # Empty, whitespace, emoji-only, malformed URLs must not crash
        for edge in ("", "   \t\n ", "😊🔥🚀🙏🏽", "http://", "https://", "www."):
            res = brain.normalize(edge)
            assert isinstance(res.normalized_text, str)

        # Schwa / nukta / nasal pairs
        assert brain.normalize("ज़रा").phonemes != brain.normalize("जरा").phonemes
        assert brain.normalize("ज\u093cरा").phonemes == brain.normalize("ज़रा").phonemes
        assert brain.normalize("हैं").phonemes != brain.normalize("है").phonemes
        assert brain.normalize("नमक").phonemes == "n a m a k"
        assert brain.normalize("समझना").phonemes == "s a m a jh n aa"


class TestNotebookPreflightBypassRegressions:
    def test_rejects_comment_only_m9_private_declaration_bypass(self, tmp_path: Path) -> None:
        """Comment-only `# m9_public_release = False` must NOT satisfy private declaration check."""
        nb = _minimal_valid_notebook_dict()
        src = nb["cells"][0]["source"]
        src = src.replace("m9_public_release = False", "# m9_public_release = False")
        src = src.replace("m9_excluded = True", "# m9_excluded = True")
        nb["cells"][0]["source"] = src

        nb_path = tmp_path / "baatcheet_stt_colab_qwen3_asr.ipynb"
        nb_path.write_text(json.dumps(nb), encoding="utf-8")

        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["private_ownership_verified"] is False

    def test_capture_cell_magic_must_still_validate_python_syntax(self, tmp_path: Path) -> None:
        """`%%capture` executes Python code in Jupyter, so syntax errors inside it must fail preflight."""
        sanitized = sanitize_cell_source_for_ast("%%capture cap\ndef broken(:\n    pass\n")
        with pytest.raises(SyntaxError):
            import ast

            ast.parse(sanitized)

        nb = _minimal_valid_notebook_dict()
        nb["cells"].append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["%%capture cap\n", "def broken(:\n", "    pass\n"],
            }
        )
        nb_path = tmp_path / "baatcheet_stt_colab_qwen3_asr.ipynb"
        nb_path.write_text(json.dumps(nb), encoding="utf-8")

        res = validate_notebook_file(nb_path, repo_root=PROJECT_ROOT)
        assert res.passed is False
        assert res.checks["valid_python_syntax"] is False


class TestUiOfflineIntegrity:
    def test_ui_artifacts_have_no_external_asset_loads_or_cobalt_leftovers(self) -> None:
        design_dir = PROJECT_ROOT / "design" / "figma"
        files = sorted((design_dir / "svg").glob("*.svg")) + [
            design_dir / "index.html",
            design_dir / "tokens.json",
            design_dir / "flow_manifest.json",
            design_dir / "assets" / "baatcheet-logo.svg",
        ]
        for fpath in files:
            raw = fpath.read_text(encoding="utf-8")
            assert "#2451f5" not in raw.lower(), f"Cobalt leftover in {fpath.name}"
            if fpath.name != "tokens.json":
                stripped_xmlns = re.sub(
                    r'xmlns(?::[a-z0-9]+)?="http://www\.w3\.org/[^"]*"',
                    "",
                    raw,
                    flags=re.IGNORECASE,
                )
                assert not re.search(r"https?://", stripped_xmlns, re.IGNORECASE), (
                    f"External URL in {fpath.name}"
                )
