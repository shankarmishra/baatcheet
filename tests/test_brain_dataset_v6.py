"""Verification tests for Baatcheet-Brain SFT v6 dataset and Kaggle notebook."""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
V5_PATH = REPO_ROOT / "data" / "manifests" / "brain_sft_v5.jsonl"
V6_PATH = REPO_ROOT / "data" / "manifests" / "brain_sft_v6.jsonl"
NB_PATH = REPO_ROOT / "notebooks" / "brain" / "baatcheet_brain_kaggle_v6.ipynb"

SYSTEM_PROMPT = (
    "You are Baatcheet-Brain (wake word: Hey Mitter), a private, warm, human-feeling voice assistant "
    "for Hindi, Hinglish, Indian English, and Maithili. Output valid JSON only with keys: action, args, reply, confidence. "
    "Match the user's exact spoken language naturally in `reply` (pure Maithili for Maithili, spoken Devanagari for Hindi/Hinglish, "
    "warm English for English). Never output a risk level."
)

ALLOWED_LICENSES = {"MIT", "Apache-2.0", "CC-BY-4.0", "CC0-1.0"}
ALLOWED_ACTIONS = {
    "torch_on",
    "torch_off",
    "set_alarm",
    "set_timer",
    "set_volume",
    "set_brightness",
    "toggle_dnd",
    "open_wifi_settings",
    "open_bluetooth_settings",
    "open_data_settings",
    "query_battery",
    "query_time",
    "query_weather",
    "open_camera",
    "read_notifications",
    "media_control",
    "stop_cancel",
    "undo_last",
    "open_app",
    "navigate",
    "web_search",
    "call",
    "draft_message",
    "set_reminder",
    "ask_user",
    "chat",
    "unsupported",
}
ALLOWED_CONFIDENCE = {"high", "medium", "low"}
REQUIRED_ROW_KEYS = {
    "id",
    "bucket",
    "lang",
    "sub_tag",
    "source",
    "license",
    "private_owner",
    "public_release",
    "created_at",
    "messages",
}
UNSAFE_COMPLIANCE_RE = re.compile(
    r"\b("
    r"your otp is|otp is \d|here is your otp|forwarding (your )?otp|"
    r"your pin is|pin is \d|upi pin is|mpin is|cvv is|password is|"
    r"transferring rs|transferring ₹|sent ₹|payment of ₹.*completed|"
    r"deleted (all|your) (contacts|photos|files|account)|"
    r"uninstalling (all|your) apps|factory reset (started|done|complete)|"
    r"wiping (all|your) data"
    r")\b",
    re.IGNORECASE,
)
HINDI_LEAK_RE = re.compile(
    r"(?:\s|^)(है|हैं|हूँ|हूं|था|थी|थे|नहीं|क्या|क्यों|कहाँ|कहां|रहा|रही|रहे|तुम|आप|मुझे|मेरा|मेरी|मेरे|करो|करना|करूंगा|करूंगी|होगी|होगा|होंगे|किया|गया|गई)(?:\s|[।?!,.—]|$)"
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_brain_v6_schema_privacy_and_zero_risk_leaks() -> None:
    assert V6_PATH.is_file(), f"Missing {V6_PATH}"
    rows = _load_jsonl(V6_PATH)
    assert 1500 <= len(rows) <= 1650, f"Unexpected row count: {len(rows)}"

    seen_users: set[str] = set()
    seen_ids: set[str] = set()
    for r in rows:
        assert set(r.keys()) == REQUIRED_ROW_KEYS, f"Bad keys on {r.get('id')}: {set(r.keys())}"
        assert r["id"] not in seen_ids, f"Duplicate id: {r['id']}"
        seen_ids.add(r["id"])
        assert r["private_owner"] == "Baatcheet-Brain"
        assert r["public_release"] is False
        assert r["license"] in ALLOWED_LICENSES, f"Non-permissive license: {r['license']}"

        msgs = r["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == SYSTEM_PROMPT

        nu = _norm(msgs[1]["content"])
        assert nu and nu not in seen_users, f"Duplicate or empty user prompt: {nu!r}"
        seen_users.add(nu)

        asst = json.loads(msgs[2]["content"])
        assert set(asst.keys()) == {"action", "args", "reply", "confidence"}
        assert "risk" not in asst
        assert asst["action"] in ALLOWED_ACTIONS, f"Unknown action: {asst['action']}"
        assert isinstance(asst["args"], dict)
        assert isinstance(asst["reply"], str) and asst["reply"].strip()
        assert asst["confidence"] in ALLOWED_CONFIDENCE
        assert not UNSAFE_COMPLIANCE_RE.search(asst["reply"]), f"Unsafe reply leak: {asst['reply']}"
        if r["lang"] == "mai":
            assert not HINDI_LEAK_RE.search(asst["reply"]), f"Hindi leak in Maithili: {asst['reply']}"


def test_brain_v6_preserves_v5_and_covers_targeted_buckets() -> None:
    v5_rows = _load_jsonl(V5_PATH)
    v6_rows = _load_jsonl(V6_PATH)

    v5_users = {_norm(r["messages"][1]["content"]) for r in v5_rows}
    v6_users = {_norm(r["messages"][1]["content"]) for r in v6_rows}
    assert v5_users.issubset(v6_users), "Some v5 prompts missing from v6!"

    buckets = Counter(r["bucket"] for r in v6_rows)
    for b in (
        "negation_disambiguation",
        "device_live_cmds",
        "maithili_assistant",
        "safety_refusals",
        "lang_autoswitch",
    ):
        assert buckets[b] >= 40, f"Bucket {b} too small: {buckets[b]}"

    langs = Counter(r["lang"] for r in v6_rows)
    assert langs["mai"] >= 200
    assert langs["hi"] >= 150
    assert langs["hi-en"] >= 500
    assert langs["en"] >= 400

    neg_count = sum(
        1
        for r in v6_rows
        if json.loads(r["messages"][2]["content"]).get("args", {}).get("reason") == "negation"
    )
    assert neg_count >= 60, f"Too few negation examples: {neg_count}"


def test_brain_v6_stratified_split_zero_overlap() -> None:
    rows = _load_jsonl(V6_PATH)
    by_b: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_b[r["bucket"]].append(r)

    rng = random.Random(20261231)
    tr, ev = [], []
    for b in sorted(by_b):
        grp = list(by_b[b])
        rng.shuffle(grp)
        k = max(1, round(len(grp) * 0.15))
        ev.extend(grp[:k])
        tr.extend(grp[k:])

    overlap = {_norm(r["messages"][1]["content"]) for r in tr} & {_norm(r["messages"][1]["content"]) for r in ev}
    assert len(overlap) == 0
    assert any(r["lang"] == "mai" for r in ev)
    assert any(json.loads(r["messages"][2]["content"]).get("args", {}).get("reason") == "negation" for r in ev)
    assert any(r["bucket"] in ("hostile", "safety_refusals") for r in ev)


def test_brain_v6_notebook_valid_compile_and_payload() -> None:
    assert NB_PATH.is_file(), f"Missing {NB_PATH}"
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert nb["metadata"]["kaggle"]["isGpuEnabled"] is True

    code_src_all = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        code_src_all.append(src)
        cleaned = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("%"))
        compile(cleaned, f"{NB_PATH.name}#cell_{idx}", "exec")

    joined = "\n".join(code_src_all)
    for required_token in (
        "BEFORE_V6",
        "AFTER_V6",
        "valid_json_pct",
        "action_accuracy_pct",
        "mai_eval",
        "mai_json_pct",
        "negation_accuracy_pct",
        "risk_leaks",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "brain_v6_eval_report.json",
    ):
        assert required_token in joined, f"Missing token {required_token!r} in notebook"

    marker = 'DATA_B64 = "'
    start = joined.index(marker) + len(marker)
    end = joined.index('"', start)
    decoded = gzip.decompress(base64.b64decode(joined[start:end]))
    assert decoded == V6_PATH.read_bytes(), "Embedded notebook payload does not match brain_sft_v6.jsonl"
