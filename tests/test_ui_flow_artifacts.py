from __future__ import annotations

import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pytest

from baatcheet_stt.data.license_policy import assert_private_only

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = PROJECT_ROOT / "design" / "figma"
SVG_DIR = DESIGN_DIR / "svg"
ASSETS_DIR = DESIGN_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
FONTS_DIR = ASSETS_DIR / "fonts"

EXPECTED_SVGS = [
    "01_onboarding_privacy.svg",
    "02_default_assistant_setup.svg",
    "03_home_idle_push_to_talk.svg",
    "04_listening_streaming_stt.svg",
    "05_fast_lane_action_proof.svg",
    "06_disambiguation_clarify.svg",
    "07_risk2_3_confirmation.svg",
    "08_trust_firewall_block.svg",
    "09_error_recovery_offline.svg",
    "10_memory_teach_settings.svg",
]

# Banned dark/rainbow/cobalt tokens replaced by the warm editorial flagship palette
BANNED_COLORS = (
    "#0B1220",
    "#111A2E",
    "#FF7A1A",
    "#14B8A6",
    "#EF4444",
    "#F97316",
    "#6366F1",
    "#D97706",
    "#2451F5",
)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF]")


class TestFigmaSvgArtifacts:
    def test_all_10_svgs_exist_and_follow_warm_editorial_palette(self) -> None:
        assert SVG_DIR.is_dir(), "design/figma/svg directory must exist"
        for filename in EXPECTED_SVGS:
            svg_path = SVG_DIR / filename
            assert svg_path.is_file(), f"Missing SVG artboard: {svg_path}"
            raw = svg_path.read_text(encoding="utf-8")

            root = ET.fromstring(raw)
            assert root.tag.endswith("svg"), f"{filename} root tag must be <svg>"
            assert root.attrib.get("width") == "390"
            assert root.attrib.get("height") == "844"
            assert root.attrib.get("viewBox") == "0 0 390 844"

            assert "<script" not in raw.lower()
            assert not re.search(r'(?:xlink:)?href\s*=\s*["\']https?://', raw, re.IGNORECASE)
            assert not EMOJI_RE.search(raw), f"{filename} must contain zero emojis"

            # v4.0 Saffron Ember + Espresso Obsidian palette check
            assert "#F6F2EC" in raw and "#EDE5DA" in raw
            assert "#141210" in raw
            assert "#FF6E30" in raw and "#E83E1C" in raw
            for banned in BANNED_COLORS:
                assert banned.lower() not in raw.lower(), f"{filename} contains banned token {banned}"

            group_ids = [
                elem.attrib["id"]
                for elem in root.iter()
                if (elem.tag.endswith("}g") or elem.tag == "g") and "id" in elem.attrib
            ]
            assert "status-bar" in group_ids
            assert "top-header" in group_ids
            assert len(group_ids) >= 4


class TestPermissiveAssetsAndTokens:
    def test_lucide_icons_ofl_fonts_and_license_attribution_exist(self) -> None:
        assert (DESIGN_DIR / "ASSET_LICENSES.md").is_file()
        assert (ASSETS_DIR / "baatcheet-logo.svg").is_file()
        logo_raw = (ASSETS_DIR / "baatcheet-logo.svg").read_text(encoding="utf-8")
        ET.fromstring(logo_raw)
        assert "#141210" in logo_raw and "#FF6E30" in logo_raw and "#E83E1C" in logo_raw

        icons = sorted(ICONS_DIR.glob("*.svg"))
        assert len(icons) >= 15, "Must collect real ISC Lucide icons"
        for icon in icons:
            ET.fromstring(icon.read_text(encoding="utf-8"))

        for font_file in (
            "PlusJakartaSans-Variable.woff2",
            "AnekDevanagari-Variable.woff2",
            "JetBrainsMono-Variable.woff2",
        ):
            fp = FONTS_DIR / font_file
            assert fp.is_file() and fp.stat().st_size > 10000, f"Missing local OFL font {font_file}"

    def test_tokens_json_is_valid_w3c_warm_editorial_spec(self) -> None:
        tokens_path = DESIGN_DIR / "tokens.json"
        assert tokens_path.is_file()
        tok = json.loads(tokens_path.read_text(encoding="utf-8"))
        assert tok["color"]["bg"]["canvas"]["$value"] == "#F6F2EC"
        assert tok["color"]["bg"]["canvasBottom"]["$value"] == "#EDE5DA"
        assert tok["color"]["bg"]["card"]["$value"] == "#FFFFFF"
        assert tok["color"]["bg"]["subtle"]["$value"] == "#EFE8DF"
        assert tok["color"]["border"]["hairline"]["$value"] == "#DFD6CA"
        assert tok["color"]["ink"]["primary"]["$value"] == "#141210"
        assert tok["color"]["brand"]["accentStart"]["$value"] == "#FF6E30"
        assert tok["color"]["brand"]["accentEnd"]["$value"] == "#E83E1C"
        assert "Plus Jakarta Sans" in tok["typography"]["fontFamily"]["latin"]["$value"]
        assert "Anek Devanagari" in tok["typography"]["fontFamily"]["devanagari"]["$value"]
        assert "JetBrains Mono" in tok["typography"]["fontFamily"]["mono"]["$value"]


class TestFlowManifestAndPrototype:
    def test_flow_manifest_is_complete_and_valid(self) -> None:
        manifest_path = DESIGN_DIR / "flow_manifest.json"
        assert manifest_path.is_file()
        data = json.loads(manifest_path.read_text(encoding="utf-8"))

        assert data["artboard"]["width"] == 390
        assert data["artboard"]["height"] == 844
        assert data["theme"] == "saffron-ember-obsidian"
        priv = data["private_ownership"]
        assert priv["baatcheet_stt_private"] is True
        assert priv["baatcheet_tts_private"] is True
        assert priv["baatcheet_brain_private"] is True

        tokens = data["design_tokens"]
        assert tokens["background_primary"] == "#F6F2EC"
        assert tokens["background_bottom"] == "#EDE5DA"
        assert tokens["surface_card"] == "#FFFFFF"
        assert tokens["surface_subtle"] == "#EFE8DF"
        assert tokens["border_hairline"] == "#DFD6CA"
        assert tokens["text_primary"] == "#141210"
        assert tokens["brand_accent_start"] == "#FF6E30"
        assert tokens["brand_accent_end"] == "#E83E1C"

        motion = data["motion_tokens"]
        assert "cubic-bezier" in motion["easing_default"]
        assert motion["durations_ms"]["preempt_stop_cancel"] == 300

        screens = data["screens"]
        assert len(screens) == 10
        screen_ids = {s["id"] for s in screens}
        assert len(screen_ids) == 10
        for idx, screen in enumerate(screens, start=1):
            assert screen["order"] == idx
            assert (DESIGN_DIR / screen["svg_path"]).is_file()
            assert "annotation" in screen and screen["annotation"]["rules"]
            for tr in screen["transitions"]:
                assert tr["target"] in screen_ids

    def test_index_html_is_self_contained_with_zero_external_cdn_links(self) -> None:
        index_path = DESIGN_DIR / "index.html"
        assert index_path.is_file()
        html_text = index_path.read_text(encoding="utf-8")

        assert not re.search(r"<script[^>]+src\s*=", html_text, re.IGNORECASE)
        assert not re.search(r"<link[^>]+href\s*=\s*[\x27\x22]https?://", html_text, re.IGNORECASE)
        assert not re.search(r"https?://", html_text, re.IGNORECASE)
        assert not EMOJI_RE.search(html_text), "index.html must contain zero emojis"

        for filename in EXPECTED_SVGS:
            assert f"svg/{filename}" in html_text

        assert "@font-face" in html_text
        assert "PlusJakartaSans-Variable.woff2" in html_text
        assert "AnekDevanagari-Variable.woff2" in html_text
        assert "JetBrainsMono-Variable.woff2" in html_text
        assert "#F6F2EC" in html_text and "#E83E1C" in html_text and "#141210" in html_text

    def test_readme_and_private_ownership_gate(self) -> None:
        assert (DESIGN_DIR / "README.md").is_file()
        assert assert_private_only(
            [
                DESIGN_DIR / "README.md",
                DESIGN_DIR / "ASSET_LICENSES.md",
                DESIGN_DIR / "FIGMA_AUTOMATION_REPORT.md",
                DESIGN_DIR / "tokens.json",
                DESIGN_DIR / "flow_manifest.json",
                DESIGN_DIR / "index.html",
            ]
        ) is True
        for svg_file in sorted(SVG_DIR.glob("*.svg")):
            cleaned_svg = re.sub(r'\bd="[^"]*"', 'd=""', svg_file.read_text(encoding="utf-8"))
            assert assert_private_only(text=cleaned_svg) is True
        assert assert_private_only(Path(__file__)) is True
