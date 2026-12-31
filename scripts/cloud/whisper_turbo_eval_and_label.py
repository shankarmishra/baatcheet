"""Non-gated MIT teacher STT evaluator & Hinglish auto-labeler (`openai/whisper-large-v3-turbo`).

Zero HF_TOKEN required (`gated: False`, `license: mit`).
Use on Kaggle T4 (fast FP16) or local CPU (quick subset check):
  1. Scores baseline WER / Word Accuracy % on `data/manifests/benchmark.jsonl` (`206` clips).
  2. Auto-drafts Hindi/Hinglish transcripts for the `130` `pending` YouTube CC-BY clips.
  3. Writes honest results to `reports/whisper_turbo_eval.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.scoring.metrics import cer, wer  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate & auto-label with MIT whisper-large-v3-turbo.")
    parser.add_argument("--model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--limit", type=int, default=20, help="Benchmark clips to score (use 0 for all).")
    parser.add_argument("--label-pending", action="store_true", help="Draft transcripts for pending Hinglish clips.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "whisper_turbo_eval.json")
    parser.add_argument("--drafts-out", type=Path, default=REPO_ROOT / "data" / "manifests" / "pending_hinglish_whisper_drafts.jsonl")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"Loading {args.model} on device={device} dtype={dtype} ...", flush=True)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(device)
    processor = AutoProcessor.from_pretrained(args.model)
    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device=device,
    )

    bench = _load_jsonl(REPO_ROOT / "data" / "manifests" / "benchmark.jsonl")
    if args.limit and args.limit > 0:
        bench = bench[: args.limit]

    wers: list[float] = []
    cers: list[float] = []
    samples: list[dict[str, object]] = []
    for i, rec in enumerate(bench, 1):
        wav = REPO_ROOT / str(rec.get("audio_filepath") or "")
        ref = str(rec.get("corrected_transcript") or rec.get("text") or "").strip()
        if not wav.is_file() or not ref:
            continue
        lang_mix = str(rec.get("lang_mix") or "").lower()
        gen_kw = {"language": "hi", "task": "transcribe"} if lang_mix in ("hi", "hi_deva") else {"task": "transcribe"}
        out = asr(str(wav), generate_kwargs=gen_kw)
        hyp = str(out.get("text") or "").strip()
        w = wer(ref, hyp)
        c = cer(ref, hyp)
        wers.append(w)
        cers.append(c)
        if len(samples) < 10:
            samples.append({"id": rec.get("id"), "ref": ref, "hyp": hyp, "wer": round(w, 4)})
        if i % 5 == 0 or i == len(bench):
            print(f"  scored {i}/{len(bench)} (running avg WER={sum(wers)/len(wers):.4f})", flush=True)

    avg_wer = round(sum(wers) / len(wers), 4) if wers else None
    avg_cer = round(sum(cers) / len(cers), 4) if cers else None
    report: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "license": "MIT",
        "gated": False,
        "private_ownership": True,
        "public_release": False,
        "device": device,
        "count": len(wers),
        "wer": avg_wer,
        "cer": avg_cer,
        "word_accuracy_pct": round(max(0.0, (1.0 - avg_wer) * 100.0), 2) if avg_wer is not None else None,
        "char_accuracy_pct": round(max(0.0, (1.0 - avg_cer) * 100.0), 2) if avg_cer is not None else None,
        "samples": samples,
    }

    if args.label_pending:
        queue = _load_jsonl(REPO_ROOT / "data" / "manifests" / "pending_hinglish_queue.jsonl")
        if not queue:
            cur = _load_jsonl(REPO_ROOT / "data" / "manifests" / "curated_manifest.jsonl")
            queue = [r for r in cur if r.get("verification_status") != "verified"]
        labeled_out = args.drafts_out
        labeled_out.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with labeled_out.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in queue:
                wav = REPO_ROOT / str(rec.get("audio_filepath") or "")
                if not wav.is_file():
                    continue
                out = asr(str(wav), generate_kwargs={"task": "transcribe"})
                rec["model_transcripts"] = {**(rec.get("model_transcripts") or {}), "whisper_large_v3_turbo": str(out.get("text") or "").strip()}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
        report["pending_hinglish_drafts"] = written
        report["pending_drafts_path"] = str(labeled_out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
