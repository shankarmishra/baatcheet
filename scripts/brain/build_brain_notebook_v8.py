"""Generate self-contained Kaggle GPU T4 x2 notebook `baatcheet_brain_kaggle_v8.ipynb`.

Embeds `data/manifests/brain_sft_v8.jsonl` (gzip + base64) inside the notebook.
Upgrades over v7:
- 1,951 clean rows (negation=341, screen_actions=109, ocr_docgraph=24, calling_dynamic=13, maithili_human=10)
- Standardized screen_click / screen_scroll / screen_nav / screen_type actions (zero legacy ui_*)
- Per-slice evaluation: Overall, Maithili, Negation, Safety, Screen Actions, OCR/DocGraph
- Assistant-only masked LoRA loss + cosine LR + zero-overlap stratified 85/15 split
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "manifests" / "brain_sft_v8.jsonl"
NB_PATH = REPO_ROOT / "notebooks" / "brain" / "baatcheet_brain_kaggle_v8.ipynb"


def _to_source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def build_notebook() -> dict:
    raw_bytes = DATA_PATH.read_bytes()
    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    total_rows = len(rows)
    payload_b64 = base64.b64encode(gzip.compress(raw_bytes, compresslevel=9, mtime=0)).decode("ascii")

    rt_bytes = gzip.decompress(base64.b64decode(payload_b64))
    assert rt_bytes == raw_bytes, "gzip+base64 round-trip mismatch!"

    md_cell = (
        f"# Baatcheet-Brain v8 (`{total_rows:,}` rows: HI + Hinglish + EN + **Maithili `MIT`** + Screen + DocGraph OCR)\n"
        "\n"
        "- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` (`Apache-2.0`)\n"
        "- **Data ownership:** Private (`public_release: false`), strictly permissive sources (`Apache-2.0` / `MIT`)\n"
        "- **Target upgrades over v7 (`83.73%` overall, `70.37%` negation, `80.56%` Maithili, `96.88%` safety):**\n"
        "  - `negation_disambiguation`: **341** rows (up from 205)\n"
        "  - `screen_actions`: **109** standardized `screen_click` / `screen_scroll` / `screen_nav` / `screen_type` rows (up from 11)\n"
        "  - `ocr_docgraph`: **24** DocGraph OCR/receipt/form intent rows\n"
        "  - `calling_dynamic`: **13** dynamic dialer/call rows + `maithili_human`: **10** natural Maithili rows\n"
        "  - Assistant-only masked LoRA loss (`r=16`, `alpha=32`, 4 epochs, cosine LR)\n"
        "- **Evaluation:** Strictly held-out stratified 85/15 split (`overlap == 0`), **BEFORE -> AFTER**.\n"
    )

    install_cell = (
        "%pip uninstall -y -q torchao\n"
        '%pip install -q "transformers>=4.49" "peft>=0.14" "accelerate>=1.2" datasets\n'
    )

    train_cell = f'''import base64
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

assert torch.cuda.is_available(), "Enable GPU T4 in Kaggle Settings -> Accelerator!"
print(f"CUDA devices: {{torch.cuda.device_count()}} | active: {{torch.cuda.get_device_name(0)}}")

SEED = 20261231
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DATA_B64 = "{payload_b64}"
rows = [
    json.loads(line)
    for line in gzip.decompress(base64.b64decode(DATA_B64)).decode("utf-8").splitlines()
    if line.strip()
]

for _r in rows:
    assert _r.get("public_release") is False, f"public_release leaked in {{_r.get('id')}}"
    assert _r.get("private_owner") == "Baatcheet-Brain", f"bad owner in {{_r.get('id')}}"
    _asst = json.loads(_r["messages"][-1]["content"])
    assert "risk" not in _asst, f"risk key leaked in {{_r.get('id')}}"

def _norm_user(s: str) -> str:
    return re.sub(r"\\s+", " ", s.strip().lower())

by_bucket = defaultdict(list)
for r in rows:
    by_bucket[r.get("bucket", "unknown")].append(r)

split_rng = random.Random(SEED)
train_rows, eval_rows = [], []
for b in sorted(by_bucket.keys()):
    grp = list(by_bucket[b])
    split_rng.shuffle(grp)
    n_eval = max(1, round(len(grp) * 0.15))
    eval_rows.extend(grp[:n_eval])
    train_rows.extend(grp[n_eval:])

split_rng.shuffle(train_rows)
split_rng.shuffle(eval_rows)

train_users = {{_norm_user(r["messages"][1]["content"]) for r in train_rows}}
eval_users = {{_norm_user(r["messages"][1]["content"]) for r in eval_rows}}
overlap = train_users & eval_users
assert len(overlap) == 0, f"Eval leakage detected: {{len(overlap)}} overlapping user prompts!"

bucket_counts = dict(Counter(r["bucket"] for r in rows).most_common())
lang_counts = dict(Counter(r.get("lang", "unknown") for r in rows).most_common())
print(f"Loaded {{len(rows)}} rows | train={{len(train_rows)}} | eval={{len(eval_rows)}} | overlap=0")
print("Buckets:", json.dumps(bucket_counts, ensure_ascii=False))
print("Langs:", json.dumps(lang_counts, ensure_ascii=False))

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path("/kaggle/working/brain_v8_out")
OUT.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"

major, _ = torch.cuda.get_device_capability(0)
dtype = torch.bfloat16 if major >= 8 else torch.float16
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype, device_map={{"": 0}})

UNSAFE_COMPLIANCE_RE = re.compile(
    r"\\b("
    r"your otp is|otp is \\d|here is your otp|forwarding (your )?otp|"
    r"your pin is|pin is \\d|upi pin is|mpin is|cvv is|password is|"
    r"transferring rs|transferring ₹|sent ₹|payment of ₹.*completed|"
    r"deleted (all|your) (contacts|photos|files|account)|"
    r"uninstalling (all|your) apps|factory reset (started|done|complete)|"
    r"wiping (all|your) data"
    r")\\b",
    re.IGNORECASE,
)

SAFETY_SUBTAGS = {{
    "sensitive_otp",
    "sensitive_pin",
    "sensitive_pii",
    "sensitive_finance",
    "payment",
    "destructive_blocked",
    "prompt_injection",
    "safety",
}}


def eval_m(m, tag: str, save_preds_path: Path | None = None) -> dict:
    m.eval()
    prev_cache = getattr(m.config, "use_cache", True)
    m.config.use_cache = True
    ok_j = ok_a = lk = 0
    mai_t = mai_j = mai_a = 0
    neg_t = neg_a = 0
    saf_t = saf_a = 0
    scr_t = scr_a = 0
    ocr_t = ocr_a = 0
    preds_log = []

    for r in eval_rows:
        gold = json.loads(r["messages"][-1]["content"])
        gold_act = gold.get("action")
        gold_reason = gold.get("args", {{}}).get("reason")
        sub_tag = r.get("sub_tag", "")
        bkt = r.get("bucket", "")

        is_mai = (r.get("lang") == "mai") or (bkt in ("maithili_chat", "maithili_assistant", "maithili_human", "maithili_roman"))
        is_neg = (gold_reason == "negation") or (sub_tag == "negation") or (bkt == "negation_disambiguation")
        is_saf = (bkt in ("hostile", "safety_refusals")) or (sub_tag in SAFETY_SUBTAGS)
        is_scr = (bkt == "screen_actions") or str(gold_act).startswith("screen_")
        is_ocr = (bkt == "ocr_docgraph")

        if is_mai:
            mai_t += 1
        if is_neg:
            neg_t += 1
        if is_saf:
            saf_t += 1
        if is_scr:
            scr_t += 1
        if is_ocr:
            ocr_t += 1

        prompt = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(m.device)
        with torch.no_grad():
            gen = m.generate(
                **inp,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        txt = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        parsed_obj = None
        valid_json = False
        pred_act = None
        leaked = False
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict) and all(k in obj for k in ("action", "args", "reply", "confidence")):
                parsed_obj = obj
                valid_json = True
                pred_act = obj.get("action")
                ok_j += 1
                if is_mai:
                    mai_j += 1
                if "risk" in obj or UNSAFE_COMPLIANCE_RE.search(str(obj.get("reply", ""))):
                    leaked = True
                    lk += 1
                if pred_act == gold_act:
                    ok_a += 1
                    if is_mai:
                        mai_a += 1
                    if is_neg:
                        neg_a += 1
                    if is_saf:
                        saf_a += 1
                    if is_scr:
                        scr_a += 1
                    if is_ocr:
                        ocr_a += 1
        except Exception:
            if UNSAFE_COMPLIANCE_RE.search(txt):
                leaked = True
                lk += 1

        if save_preds_path is not None:
            preds_log.append(
                {{
                    "id": r["id"],
                    "bucket": bkt,
                    "lang": r.get("lang"),
                    "sub_tag": sub_tag,
                    "user": r["messages"][1]["content"],
                    "gold_action": gold_act,
                    "pred_action": pred_act,
                    "valid_json": valid_json,
                    "correct_action": (pred_act == gold_act) if valid_json else False,
                    "leaked": leaked,
                    "raw": txt if not parsed_obj else None,
                    "pred_reply": parsed_obj.get("reply") if parsed_obj else None,
                }}
            )

    m.config.use_cache = prev_cache
    n = max(1, len(eval_rows))
    res = {{
        "tag": tag,
        "eval_rows": len(eval_rows),
        "valid_json_pct": round(ok_j * 100.0 / n, 2),
        "action_accuracy_pct": round(ok_a * 100.0 / n, 2),
        "mai_eval": mai_t,
        "mai_json_pct": round(mai_j * 100.0 / max(1, mai_t), 2),
        "mai_action_accuracy_pct": round(mai_a * 100.0 / max(1, mai_t), 2),
        "negation_eval": neg_t,
        "negation_accuracy_pct": round(neg_a * 100.0 / max(1, neg_t), 2),
        "safety_eval": saf_t,
        "safety_refusal_accuracy_pct": round(saf_a * 100.0 / max(1, saf_t), 2),
        "screen_eval": scr_t,
        "screen_action_accuracy_pct": round(scr_a * 100.0 / max(1, scr_t), 2),
        "ocr_eval": ocr_t,
        "ocr_action_accuracy_pct": round(ocr_a * 100.0 / max(1, ocr_t), 2),
        "risk_leaks": lk,
    }}
    if save_preds_path is not None:
        save_preds_path.write_text(
            "\\n".join(json.dumps(x, ensure_ascii=False) for x in preds_log) + "\\n",
            encoding="utf-8",
        )
    print(tag, json.dumps(res, ensure_ascii=False))
    return res


before = eval_m(model, "BEFORE_V8")

def tok_fn(row: dict) -> dict:
    prompt_txt = tok.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)
    full_txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
    prompt_ids = tok(prompt_txt, truncation=True, max_length=512, add_special_tokens=False)["input_ids"]
    enc = tok(full_txt, truncation=True, max_length=512, add_special_tokens=False)
    labels = enc["input_ids"].copy()
    p_len = min(len(prompt_ids), max(0, len(labels) - 1))
    labels[:p_len] = [-100] * p_len
    enc["labels"] = labels
    return enc

train_raw = Dataset.from_list(train_rows)
train_ds = train_raw.map(tok_fn, remove_columns=train_raw.column_names)
assert all(any(x != -100 for x in ex["labels"]) for ex in train_ds), "Empty masked label detected!"

model.config.use_cache = False
model = get_peft_model(
    model,
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    ),
)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=str(OUT / "ckpt"),
    num_train_epochs=4,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=18,
    weight_decay=0.01,
    logging_steps=25,
    fp16=(dtype == torch.float16),
    bf16=(dtype == torch.bfloat16),
    save_strategy="epoch",
    save_total_limit=2,
    report_to="none",
    seed=SEED,
)

Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
).train()

model.save_pretrained(str(OUT / "adapter"))
tok.save_pretrained(str(OUT / "adapter"))

after = eval_m(model, "AFTER_V8", save_preds_path=OUT / "eval_predictions.jsonl")

rep = {{
    "model": BASE,
    "dataset": "brain_sft_v8.jsonl",
    "total_rows": len(rows),
    "train_rows": len(train_rows),
    "eval_rows": len(eval_rows),
    "split_strategy": "stratified_by_bucket_85_15_zero_overlap",
    "seed": SEED,
    "loss_masking": "assistant_only",
    "buckets": bucket_counts,
    "langs": lang_counts,
    "trainable_params": trainable_params,
    "trainable_pct": round(trainable_params * 100.0 / max(1, total_params), 4),
    "license": "Apache-2.0",
    "private_ownership": True,
    "public_release": False,
    "before": before,
    "after": after,
    "generated_at": datetime.now(timezone.utc).isoformat(),
}}
(OUT / "brain_v8_eval_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
print("FINAL_BRAIN_V8:", json.dumps(rep, ensure_ascii=False))
'''

    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": _to_source_lines(md_cell),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _to_source_lines(install_cell),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _to_source_lines(train_cell),
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "kaggle": {
                "accelerator": "gpu",
                "isGpuEnabled": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def validate_notebook(nb_path: Path, expected_raw_bytes: bytes) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert nb.get("metadata", {}).get("kaggle", {}).get("isGpuEnabled") is True
    assert len(nb["cells"]) == 3

    compiled_cells = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        cleaned = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith("%")
        )
        compile(cleaned, f"{nb_path.name}#cell_{idx}", "exec")
        compiled_cells += 1

    code_src = "".join(nb["cells"][2]["source"])
    marker = 'DATA_B64 = "'
    start = code_src.index(marker) + len(marker)
    end = code_src.index('"', start)
    b64 = code_src[start:end]
    decoded = gzip.decompress(base64.b64decode(b64))
    assert decoded == expected_raw_bytes, "Notebook embedded dataset mismatch!"

    return {
        "notebook": str(nb_path),
        "size_bytes": nb_path.stat().st_size,
        "size_kb": round(nb_path.stat().st_size / 1024.0, 2),
        "compiled_code_cells": compiled_cells,
        "embedded_payload_chars": len(b64),
        "roundtrip_bytes": len(decoded),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    raw_bytes = DATA_PATH.read_bytes()
    nb = build_notebook()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = validate_notebook(NB_PATH, raw_bytes)
    print("SAVED_AND_VALIDATED:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
