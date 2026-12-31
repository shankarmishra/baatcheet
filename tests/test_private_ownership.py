from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from baatcheet_stt.data.license_policy import PrivateOwnershipError, assert_private_only
from baatcheet_stt.training.reporting import (
    assert_private_only as rep_assert_private_only,
    scan_private_only as rep_scan_private_only,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestAssertPrivateOnlyContract:
    @pytest.mark.parametrize(
        "forbidden_payload",
        [
            "model.push_to_hub('user/baatcheet-public')",
            "api.upload_folder(folder_path='out', repo_id='org/model')",
            "api.upload_file(path_or_fileobj='a.bin', repo_id='org/model')",
            "huggingface-cli upload org/baatcheet-public ./checkpoints",
            "hf upload org/baatcheet-public ./checkpoints",
            "Submit to Open ASR Leaderboard for M9",
            "Run step M9 to publish model",
            '{"m9_public_release": true}',
            '{"public_release": true}',
            '{"push_to_hub": true}',
            '{"baatcheet_stt_private": false}',
        ],
    )
    def test_rejects_forbidden_public_release_or_m9_text(self, forbidden_payload: str) -> None:
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(text=forbidden_payload)

    @pytest.mark.parametrize(
        "forbidden_dict",
        [
            {"m9_public_release": True},
            {"public_release": True},
            {"push_to_hub": True},
            {"upload_to_hub": True},
            {"private": False},
            {"baatcheet_stt_private": False},
            {"hub_repo_id": "public-user/baatcheet-stt"},
            {"hf_upload_target": "huggingface.co/public/baatcheet"},
        ],
    )
    def test_rejects_forbidden_dict_configs(self, forbidden_dict: dict) -> None:
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(forbidden_dict)

    def test_rejects_forbidden_file_in_directory(self, tmp_path: Path) -> None:
        cloud_dir = tmp_path / "scripts" / "cloud"
        cloud_dir.mkdir(parents=True)
        (cloud_dir / "clean.sh").write_text(
            "#!/usr/bin/env bash\n# Private Baatcheet-STT training; no public upload\necho ok\n",
            encoding="utf-8",
        )
        (cloud_dir / "bad_upload.sh").write_text(
            "#!/usr/bin/env bash\nhuggingface-cli upload public/repo ./ckpt\n",
            encoding="utf-8",
        )
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(cloud_dir)

    def test_accepts_clean_private_baatcheet_config(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "private_cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "project": "Baatcheet-STT",
                    "private_ownership": {
                        "baatcheet_stt_private": True,
                        "m9_public_release": False,
                    },
                    "output_dir": "checkpoints/private_baatcheet_stt",
                    "push_to_hub": False,
                    "m9_excluded": True,
                }
            ),
            encoding="utf-8",
        )
        assert assert_private_only(cfg_file) is True


class TestWorkspacePrivateOwnershipScan:
    def test_cloud_scripts_exist_and_are_100_percent_private(self) -> None:
        cloud_dir = PROJECT_ROOT / "scripts" / "cloud"
        assert cloud_dir.is_dir(), "scripts/cloud directory must exist"
        files = [p for p in cloud_dir.rglob("*") if p.is_file()]
        assert files, "scripts/cloud must contain cloud GPU scripts/configs"
        assert assert_private_only(cloud_dir) is True

    def test_src_modules_have_no_public_upload_calls_or_m9_release_steps(self) -> None:
        src_dir = PROJECT_ROOT / "src" / "baatcheet_stt"
        assert src_dir.is_dir()
        py_files = sorted(src_dir.rglob("*.py"))
        assert py_files

        # Check every source file outside the policy detector itself for any active upload/M9 release config
        active_upload_call = re.compile(
            r"(?<!['\"])\b(push_to_hub|upload_folder|upload_file)\s*\("
        )
        active_cli_upload = re.compile(
            r"(?:huggingface-cli|hf)\s+upload\b"
        )
        for py_file in py_files:
            if py_file.name == "license_policy.py":
                continue
            content = py_file.read_text(encoding="utf-8", errors="replace")
            assert not active_upload_call.search(content), f"Active HF upload call in {py_file}"
            assert not active_cli_upload.search(content), f"Active HF CLI upload in {py_file}"
            if py_file.suffix == ".py" and "m9_public_release" in content:
                # Only false/excluded references are allowed
                assert re.search(r'"m9_public_release"\s*:\s*False|m9_public_release.*False', content)

    def test_existing_manifests_and_reports_pass_private_only(self) -> None:
        for rel in ("data/manifests", "reports"):
            target = PROJECT_ROOT / rel
            if target.exists():
                assert assert_private_only(target) is True


class TestPrivateOwnershipParityContracts:
    @pytest.mark.parametrize(
        "forbidden_text",
        [
            'api.create_repo("org/repo")',
            'create_repo(repo_id="org/repo", exist_ok=True)',
            "hf repo create org/baatcheet-public",
            "huggingface-cli repo create org/baatcheet-public",
        ],
    )
    def test_rejects_public_repo_create_in_both_scanners(
        self,
        tmp_path: Path,
        forbidden_text: str,
    ) -> None:
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(text=forbidden_text)

        script = tmp_path / "repo_create.sh"
        script.write_text(forbidden_text, encoding="utf-8")
        scan_res = rep_scan_private_only([script])
        assert scan_res["passed"] is False
        with pytest.raises(ValueError):
            rep_assert_private_only([script])

    @pytest.mark.parametrize(
        "forbidden_cfg",
        [
            {"baatcheet_tts_private": False},
            {"baatcheet_brain_private": False},
            {"hub_private": False},
            {"m9_enabled": True},
        ],
    )
    def test_rejects_private_flag_violations_in_both_scanners(
        self,
        tmp_path: Path,
        forbidden_cfg: dict,
    ) -> None:
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(forbidden_cfg)

        cfg_file = tmp_path / "bad_private_cfg.json"
        cfg_file.write_text(json.dumps(forbidden_cfg), encoding="utf-8")
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(cfg_file)

        scan_res = rep_scan_private_only([cfg_file])
        assert scan_res["passed"] is False
        with pytest.raises(ValueError):
            rep_assert_private_only([cfg_file])

    def test_allows_explicit_private_create_repo(self, tmp_path: Path) -> None:
        safe_py = 'api.create_repo("org/baatcheet-private", private=True)'
        assert assert_private_only(text=safe_py) is True
        script = tmp_path / "safe_create.py"
        script.write_text(safe_py, encoding="utf-8")
        assert rep_scan_private_only([script])["passed"] is True

    @pytest.mark.parametrize(
        ("filename", "payload"),
        [
            ("create_comment.py", 'create_repo(\n repo_id="org/r",\n # private=True\n)'),
            ("upload_large.py", 'api.upload_large_folder(folder_path="out", repo_id="org/r")'),
            ("multiline_cli.sh", "huggingface-cli \\\n upload org/r ./ckpt"),
            ("nested_m9.json", '{"pipeline": {"stages": {"m9": {"enabled": true}}}}'),
            ("neg_false.json", '{"m9_excluded": false, "skip_m9": false}'),
            ("int_flags.json", '{"private": 0, "m9_public_release": 1}'),
            ("str_flags.json", '{"m9_public_release": "true", "private": "false"}'),
            ("yaml_flags.yaml", 'public_release: "true"\nprivate: "false"\nhub_private: 0'),
        ],
    )
    def test_rejects_multiline_nested_int_string_and_yaml_evasions_in_both_scanners(
        self,
        tmp_path: Path,
        filename: str,
        payload: str,
    ) -> None:
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(text=payload)

        target_file = tmp_path / filename
        target_file.write_text(payload, encoding="utf-8")
        with pytest.raises(PrivateOwnershipError):
            assert_private_only(target_file)

        scan_res = rep_scan_private_only([target_file])
        assert scan_res["passed"] is False
        with pytest.raises(ValueError):
            rep_assert_private_only([target_file])
