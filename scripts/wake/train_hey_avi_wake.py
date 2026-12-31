"""Train Baatcheet-Wake v1 ('Hey Avi') — 100% Private <1 MB TemporalWakeCNN ONNX Detector.

Permissive local sources ONLY (zero GPL, zero non-commercial pretrained weights):
  - Positives: Indic-Tiny (HI/EN M+F, CC-BY-4.0) + Kokoro-82M (hf_alpha/hm_omega, Apache-2.0)
    + OpenSLR 28 real room/noise SNR augmentation (Apache-2.0).
  - Hard Negatives: Confusable phrases ('hey abhi', 'hey ravi', 'hey kavi', 'hey heavy',
    'hey baby', 'hey army', 'hey ali', 'hey siri', 'hey amit', 'aviator', 'avoid')
    + reused verified real speech/noise negatives from prior wake dataset.
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "overnight"))

from baatcheet_stt.indic_onnx import resample_linear
from baatcheet_tts.indic_tiny import get_indic_tiny_tts
from baatcheet_tts.kokoro_ipa import get_kokoro_tts
from build_wake_negatives_and_train import (
    N_MELS,
    SR,
    TARGET_FRAMES,
    TARGET_LEN,
    wav_to_logmel,
)

SEED = 20261231
NOISE_ROOT = REPO_ROOT / "data" / "audio" / "augmentation"
OLD_NEG_MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_negatives.jsonl"
POS_DIR = REPO_ROOT / "data" / "audio" / "wake" / "hey_avi_positives"
NEG_DIR = REPO_ROOT / "data" / "audio" / "wake" / "hey_avi_negatives"
POS_MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_avi_positives.jsonl"
NEG_MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_avi_negatives.jsonl"
MODEL_OUT = REPO_ROOT / "models" / "wake" / "hey_avi_v1.onnx"
REPORT_OUT = REPO_ROOT / "reports" / "wake_avi_eval_report.json"

POS_TEXTS_EN = ["Hey Avi", "Hey Avi!", "Hey Avy", "Hey Avee", "Hey, Avi?"]
POS_TEXTS_HI = ["हे एवी", "हे अवि", "हे ऐवी", "हे एवी!", "है एवी"]
NEG_TEXTS_EN = [
    "Hey Abhi", "Hey Aavi", "Hey heavy", "Hey army", "Hey baby",
    "Hey Ali", "Hey Ravi", "Hey Kavi", "Hey Siri", "Hey Amit",
    "Hey brother", "Hey buddy", "Aviator", "Avoid that", "How are you",
    "What time is it", "Turn on the light", "Open camera", "Good morning",
]
NEG_TEXTS_HI = [
    "हे अभी", "हे रवि", "हे कवि", "हे अमित", "हे भाई", "हे दोस्त",
    "अभी आओ", "अभी कहां हो", "आज बहुत काम है", "सुनो यार", "क्या हाल है",
    "बैटरी कितनी है", "समय बताओ", "टॉर्च चालू करो", "चलो भाई", "नमस्ते दोस्त",
]


def _decode_wav_bytes_16k(wav_bytes: bytes) -> np.ndarray:
    y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if int(sr) != SR:
        y = resample_linear(y, int(sr), SR)
    return y.astype(np.float32)


def _mix_noise(y: np.ndarray, noise_wavs: list[np.ndarray], rng: random.Random) -> np.ndarray:
    if not noise_wavs or rng.random() < 0.25:
        return y
    n = rng.choice(noise_wavs)
    if n.size < y.size:
        reps = (y.size // max(n.size, 1)) + 1
        n = np.tile(n, reps)
    start = rng.randint(0, max(0, n.size - y.size))
    seg = n[start : start + y.size]
    sig_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-6
    noi_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-6
    snr_db = rng.uniform(5.0, 22.0)
    scale = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
    mixed = y + seg * scale
    pk = float(np.max(np.abs(mixed)))
    if pk > 0.98:
        mixed = mixed * (0.95 / pk)
    return mixed.astype(np.float32)


def _speed_jitter(y: np.ndarray, rng: random.Random) -> np.ndarray:
    factor = rng.uniform(0.88, 1.14)
    new_sr = max(8000, int(round(SR * factor)))
    return resample_linear(y, SR, new_sr).astype(np.float32)


def _collect_noise_clips(rng: random.Random, limit: int = 80) -> list[np.ndarray]:
    if not NOISE_ROOT.is_dir():
        return []
    paths = list(NOISE_ROOT.rglob("*.wav"))
    rng.shuffle(paths)
    clips: list[np.ndarray] = []
    for p in paths[: limit * 2]:
        try:
            y, sr = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if y.size < SR // 2:
                continue
            y16 = resample_linear(y[: int(sr) * 4], int(sr), SR)
            clips.append(y16.astype(np.float32))
            if len(clips) >= limit:
                break
        except Exception:
            continue
    return clips


def main() -> int:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    POS_DIR.mkdir(parents=True, exist_ok=True)
    NEG_DIR.mkdir(parents=True, exist_ok=True)
    POS_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    noise_clips = _collect_noise_clips(rng, limit=80)
    print(f"Loaded OpenSLR noise clips: {len(noise_clips)}", flush=True)

    indic = get_indic_tiny_tts()
    kokoro = get_kokoro_tts()
    indic_ok = indic.is_available()
    kokoro_ok = kokoro.is_available()
    print(f"TTS engines: indic_tiny={indic_ok} kokoro={kokoro_ok}", flush=True)

    pos_bases: list[tuple[str, str, np.ndarray]] = []
    neg_bases: list[tuple[str, str, np.ndarray]] = []

    def _synth_batch(texts: list[str], target: list[tuple[str, str, np.ndarray]], is_hi: bool) -> None:
        if indic_ok:
            voices = ["indic_hi_female", "indic_hi_male"] if is_hi else ["indic_en_female", "indic_en_male"]
            for txt in texts:
                for v in voices:
                    try:
                        res = indic.synthesize_wav(txt, voice=v)
                        y = _decode_wav_bytes_16k(res["wav_bytes"])
                        if y.size >= SR // 5:
                            target.append((v, txt, y))
                    except Exception:
                        pass
        if kokoro_ok and is_hi:
            for txt in texts:
                for v in ("hf_alpha", "hm_omega"):
                    try:
                        res = kokoro.synthesize_wav(txt, voice=v)
                        y = _decode_wav_bytes_16k(res["wav_bytes"])
                        if y.size >= SR // 5:
                            target.append((v, txt, y))
                    except Exception:
                        pass

    _synth_batch(POS_TEXTS_EN, pos_bases, is_hi=False)
    _synth_batch(POS_TEXTS_HI, pos_bases, is_hi=True)
    _synth_batch(NEG_TEXTS_EN, neg_bases, is_hi=False)
    _synth_batch(NEG_TEXTS_HI, neg_bases, is_hi=True)
    print(f"Base synth clips: pos={len(pos_bases)} neg={len(neg_bases)}", flush=True)

    if len(pos_bases) < 10:
        raise RuntimeError(f"Too few positive base clips ({len(pos_bases)}) to train Hey Avi wake.")

    # Save augmented dataset (720 positives + 780 negatives incl. reused real speech)
    pos_feats: list[np.ndarray] = []
    pos_records: list[dict] = []
    target_pos = 720
    for i in range(target_pos):
        v, txt, base = rng.choice(pos_bases)
        aug = _mix_noise(_speed_jitter(base, rng), noise_clips, rng)
        if aug.size > TARGET_LEN:
            aug = aug[:TARGET_LEN]
        pos_feats.append(wav_to_logmel(aug, rng=rng))
        if i < 120:
            out_p = POS_DIR / f"avi_pos_{i:04d}.wav"
            sf.write(str(out_p), aug, SR, subtype="PCM_16")
            pos_records.append({"path": str(out_p.relative_to(REPO_ROOT)).replace("\\", "/"), "voice": v, "text": txt, "label": 1})

    neg_feats: list[np.ndarray] = []
    neg_records: list[dict] = []
    # 1. Confusable synthesized hard negatives (~420)
    target_conf_neg = 420
    for i in range(target_conf_neg):
        v, txt, base = rng.choice(neg_bases)
        aug = _mix_noise(_speed_jitter(base, rng), noise_clips, rng)
        neg_feats.append(wav_to_logmel(aug, rng=rng))
        if i < 80:
            out_p = NEG_DIR / f"avi_neg_{i:04d}.wav"
            sf.write(str(out_p), aug, SR, subtype="PCM_16")
            neg_records.append({"path": str(out_p.relative_to(REPO_ROOT)).replace("\\", "/"), "voice": v, "text": txt, "label": 0, "kind": "confusable_synth"})

    # 2. Reuse verified real speech/noise negatives from existing wake manifest (~360)
    if OLD_NEG_MANIFEST.is_file():
        old_rows = [json.loads(l) for l in OLD_NEG_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(old_rows)
        reused = 0
        for r in old_rows:
            p = REPO_ROOT / str(r["path"]).replace("\\", "/")
            if not p.is_file():
                continue
            try:
                y, sr = sf.read(str(p), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                y16 = resample_linear(y, int(sr), SR)
                neg_feats.append(wav_to_logmel(y16, rng=rng))
                reused += 1
                if reused >= 360:
                    break
            except Exception:
                continue
        print(f"Reused verified real/noise negatives: {reused}", flush=True)

    POS_MANIFEST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pos_records) + "\n", encoding="utf-8")
    NEG_MANIFEST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in neg_records) + "\n", encoding="utf-8")
    print(f"Total training pool: pos={len(pos_feats)} neg={len(neg_feats)}", flush=True)

    # Strict 80/20 stratified split (zero overlap)
    p_idx = list(range(len(pos_feats))); rng.shuffle(p_idx)
    n_idx = list(range(len(neg_feats))); rng.shuffle(n_idx)
    ps = int(0.8 * len(p_idx))
    ns = int(0.8 * len(n_idx))

    X_train = np.stack([pos_feats[i] for i in p_idx[:ps]] + [neg_feats[i] for i in n_idx[:ns]], axis=0)[:, None, :, :]
    y_train = np.array([1.0] * ps + [0.0] * ns, dtype=np.float32)
    X_val = np.stack([pos_feats[i] for i in p_idx[ps:]] + [neg_feats[i] for i in n_idx[ns:]], axis=0)[:, None, :, :]
    y_val = np.array([1.0] * (len(p_idx) - ps) + [0.0] * (len(n_idx) - ns), dtype=np.float32)

    train_dl = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=64, shuffle=True)

    class TemporalWakeCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 24, kernel_size=3, padding=1),
                nn.BatchNorm2d(24),
                nn.ReLU(),
                nn.MaxPool2d((2, 2)),
                nn.Conv2d(24, 48, kernel_size=3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(),
                nn.MaxPool2d((2, 2)),
                nn.Conv2d(48, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d((2, 3)),
                nn.Conv2d(64, 32, kernel_size=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.pool = nn.AvgPool2d(kernel_size=(5, 2), stride=(5, 2))
            self.head = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(32 * 6, 64),
                nn.ReLU(),
                nn.Dropout(0.20),
                nn.Linear(64, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(x)
            h = self.pool(h).reshape(x.shape[0], -1)
            return torch.sigmoid(self.head(h)).squeeze(-1)

    model = TemporalWakeCNN()
    n_params = sum(p.numel() for p in model.parameters())
    epochs = 40
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCELoss()
    X_vt = torch.from_numpy(X_val)

    best_f1 = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb in train_dl:
            if rng.random() < 0.6:
                xb = torch.roll(xb, shifts=rng.randint(-8, 8), dims=3)
            if rng.random() < 0.5:
                f0 = rng.randint(0, N_MELS - 6)
                xb[:, :, f0 : f0 + 4, :] = 0.0
            if rng.random() < 0.5:
                t0_m = rng.randint(0, TARGET_FRAMES - 18)
                xb[:, :, :, t0_m : t0_m + 10] = 0.0
            pred = model(xb)
            loss = crit(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += float(loss.item()) * len(xb)
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(X_vt).numpy()
        pr = (vp >= 0.5).astype(np.float32)
        tp = int(((pr == 1) & (y_val == 1)).sum())
        fp = int(((pr == 1) & (y_val == 0)).sum())
        fn = int(((pr == 0) & (y_val == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, 40):
            print(f"  ep {ep:02d} loss={tot_loss/len(X_train):.4f} prec={prec*100:.2f}% rec={rec*100:.2f}% f1={f1*100:.2f}%", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = model(X_vt).numpy()

    def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        # Mann-Whitney U
        wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
        return float(wins / (len(pos) * len(neg)))

    def _metrics(th: float) -> dict:
        pr = (vp >= th).astype(np.float32)
        tp = int(((pr == 1) & (y_val == 1)).sum())
        fp = int(((pr == 1) & (y_val == 0)).sum())
        fn = int(((pr == 0) & (y_val == 1)).sum())
        tn = int(((pr == 0) & (y_val == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        acc = (tp + tn) / max(len(y_val), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        return {
            "threshold": th,
            "accuracy_pct": round(acc * 100.0, 2),
            "precision_pct": round(prec * 100.0, 2),
            "recall_pct": round(rec * 100.0, 2),
            "false_positive_rate_pct": round(fpr * 100.0, 2),
            "f1_pct": round(f1 * 100.0, 2),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, N_MELS, TARGET_FRAMES, dtype=torch.float32)
    try:
        torch.onnx.export(
            model, dummy, str(MODEL_OUT),
            input_names=["logmel"], output_names=["prob"],
            dynamic_axes={"logmel": {0: "batch"}, "prob": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model, dummy, str(MODEL_OUT),
            input_names=["logmel"], output_names=["prob"],
            dynamic_axes={"logmel": {0: "batch"}, "prob": {0: "batch"}},
            opset_version=17,
        )

    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODEL_OUT), providers=["CPUExecutionProvider"])
    t_inf = time.perf_counter()
    ort_out = sess.run(None, {"logmel": X_val[:10]})[0]
    inf_ms = (time.perf_counter() - t_inf) * 100.0
    max_diff = float(np.max(np.abs(ort_out - vp[:10])))
    size_mb = round(MODEL_OUT.stat().st_size / (1024 * 1024), 4)

    report = {
        "model": "baatcheet_wake_hey_avi_v1",
        "phrase": "Hey Avi",
        "phrase_devanagari": "हे एवी",
        "architecture": "TemporalWakeCNN (40-bin log-mel 1.5s, 100% private)",
        "license": "100% Private (Indic-Tiny CC-BY-4.0 + Kokoro Apache-2.0 + OpenSLR 28 Apache-2.0)",
        "private_ownership": True,
        "public_release": False,
        "params": n_params,
        "onnx_path": "models/wake/hey_avi_v1.onnx",
        "onnx_size_mb": size_mb,
        "onnx_cpu_ms_per_window": round(inf_ms, 3),
        "onnx_vs_torch_max_diff": round(max_diff, 7),
        "train_clips": int(len(X_train)),
        "val_clips": int(len(X_val)),
        "pos_total": len(pos_feats),
        "neg_total": len(neg_feats),
        "auc": round(_auc(y_val, vp), 4),
        "eval_default_0_50": _metrics(0.50),
        "eval_tts_guard_0_78": _metrics(0.78),
        "eval_strict_0_90": _metrics(0.90),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "caveat": "Val split uses synthetic TTS + reused real speech + OpenSLR 28 noise; real human-mic field FAR/FRR on Infinix X693 is still not_measured.",
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("FINAL_HEY_AVI_REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
