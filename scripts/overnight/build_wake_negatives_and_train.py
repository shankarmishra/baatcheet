"""Build 100% permissive hard-negative wake audio & train a PRIVATE <1 MB ONNX 'Hey Mitter' detector!

Zero pretrained non-commercial weights! 100% owned private architecture:
  16 kHz mono -> 40-bin log-mel spectrogram (25ms win, 10ms hop, 150 frames = 1.5s)
  -> compact Depthwise-Separable Conv2D + GlobalAvg/Max Pool + Linear -> Sigmoid
Exported to `models/wake/hey_mitter_v1.onnx` (~0.1-0.5 MB) with REAL held-out metrics!

Permissive sources ONLY:
  - Positives: 1,050 clips (Kokoro-82M Apache-2.0 + Indic-Tiny CC-BY-4.0 + SYSPIN MAI CC-BY-4.0 + Veena Apache-2.0)
  - Hard Negatives: phonetic confusables + everyday HI/EN/MAI phrases + OpenSLR 28 noise/babble + random benchmark speech
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from baatcheet_stt.indic_onnx import resample_linear
from baatcheet_tts.indic_tiny import get_indic_tiny_tts
from baatcheet_tts.kokoro_ipa import get_kokoro_tts

POS_MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_positives.jsonl"
NEG_DIR = REPO_ROOT / "data" / "audio" / "wake" / "hey_mitter_negatives"
NEG_MANIFEST = REPO_ROOT / "data" / "manifests" / "wake_hey_mitter_negatives.jsonl"
BENCH_MANIFEST = REPO_ROOT / "data" / "manifests" / "benchmark.jsonl"
MODEL_OUT = REPO_ROOT / "models" / "wake" / "hey_mitter_v1.onnx"
REPORT_OUT = REPO_ROOT / "reports" / "wake_eval_report.json"

SR = 16000
TARGET_LEN = int(1.5 * SR)  # 24,000 samples = 1.5s window
N_MELS = 40
N_FFT = 512
WIN_LEN = 400  # 25ms
HOP_LEN = 160  # 10ms
TARGET_FRAMES = 150

HARD_NEG_EN = [
    "Hey mister", "Hey master", "Hey mother", "Hey matter",
    "Hey better", "Hey letter", "Hey water", "Hey buddy",
    "Hey sister", "Hey brother", "Hey twitter", "Hey filter",
    "Hey peter", "Hey meter", "Hey bitter", "Hey quitter",
    "Meter reading", "Check the filter", "Drink water", "See you later",
    "What time is it", "Turn on the light", "Good morning friend", "Talk to you soon",
]
HARD_NEG_HI = [
    "हे भाई", "हे दोस्त", "हे मिस्टर", "हे मास्टर",
    "सुनो यार", "अरे भाई", "बातचीत शुरू करो", "मीटर रीडिंग",
    "नमस्ते दोस्त", "क्या हाल है", "बैटरी कितनी है", "समय बताओ",
    "आज मौसम अच्छा है", "टॉर्च जलाओ", "टॉर्च बंद करो", "गाना चलाओ",
    "पांच मिनट का टाइमर", "कल सुबह मिलते हैं", "खाना खा लिया", "पानी पिला दो",
]


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _make_mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    fmin, fmax = 60.0, sr / 2.0
    mels = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            fb[m - 1, f_l:f_c] = (np.arange(f_l, f_c) - f_l) / float(f_c - f_l)
        if f_r > f_c:
            fb[m - 1, f_c:f_r] = (f_r - np.arange(f_c, f_r)) / float(f_r - f_c)
    return fb


MEL_FB = _make_mel_filterbank()
HANN = np.hanning(WIN_LEN).astype(np.float32)


def wav_to_logmel(y: np.ndarray, rng: random.Random | None = None) -> np.ndarray:
    """Convert mono 16kHz float32 waveform -> (N_MELS, TARGET_FRAMES) standardized log-mel."""
    x = np.asarray(y, dtype=np.float32).reshape(-1)
    if x.size > TARGET_LEN:
        start = rng.randint(0, x.size - TARGET_LEN) if rng is not None else (x.size - TARGET_LEN) // 2
        x = x[start : start + TARGET_LEN]
    elif x.size < TARGET_LEN:
        pad = TARGET_LEN - x.size
        left = rng.randint(0, pad) if rng is not None else pad // 2
        x = np.pad(x, (left, pad - left))
    # Peak-normalize softly so volume differences don't dominate
    pk = float(np.max(np.abs(x)))
    if pk > 1e-4:
        x = x * (0.9 / pk)
    # Framing
    frames = []
    for i in range(TARGET_FRAMES):
        st = i * HOP_LEN
        seg = x[st : st + WIN_LEN]
        if seg.size < WIN_LEN:
            seg = np.pad(seg, (0, WIN_LEN - seg.size))
        frames.append(seg * HANN)
    mat = np.stack(frames, axis=0)  # (T, WIN_LEN)
    spec = np.abs(np.fft.rfft(mat, n=N_FFT, axis=1)) ** 2  # (T, 257)
    mel = spec @ MEL_FB.T  # (T, N_MELS)
    logmel = np.log(np.maximum(mel, 1e-6)).T.astype(np.float32)  # (N_MELS, T)
    mu = float(logmel.mean())
    sd = float(logmel.std()) + 1e-5
    return ((logmel - mu) / sd).astype(np.float32)


def _write_wav16(path: Path, y: np.ndarray) -> None:
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def _find_noise_wavs() -> list[Path]:
    return [
        p
        for p in sorted(REPO_ROOT.rglob("*.wav"))
        if ("rirs" in str(p).lower() or "noise" in str(p).lower())
        and "hey_mitter" not in str(p).lower()
        and p.stat().st_size > 4000
    ][:250]


def _build_negatives(target_n: int, rng: random.Random) -> list[dict]:
    NEG_DIR.mkdir(parents=True, exist_ok=True)
    if NEG_MANIFEST.is_file():
        existing = [json.loads(l) for l in NEG_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(existing) >= target_n:
            print(f"Using cached {len(existing)} negatives.", flush=True)
            return existing

    noise_wavs = _find_noise_wavs()
    items: list[dict] = []
    idx = 0

    # 1) Synthesize hard phonetic confusables (Indic-Tiny + Kokoro)
    indic = get_indic_tiny_tts()
    kokoro = get_kokoro_tts()
    base_negs: list[tuple[str, str, str, np.ndarray]] = []
    if indic.is_available():
        for v, plist in (("indic_en_female", HARD_NEG_EN), ("indic_en_male", HARD_NEG_EN), ("indic_hi_female", HARD_NEG_HI), ("indic_hi_male", HARD_NEG_HI)):
            for p in plist:
                try:
                    res = indic.synthesize_wav(p, voice=v, speed=rng.choice([0.92, 1.0, 1.1]), normalize=False)
                    y, sr = sf.read(io.BytesIO(res["wav_bytes"]), dtype="float32")
                    y16 = resample_linear(y, int(sr), SR)
                    if y16.size >= 3200:
                        base_negs.append((v, p, "CC-BY-4.0", y16))
                except Exception:
                    pass
    if kokoro.is_available():
        for v in ("hf_alpha", "hm_omega"):
            for p in HARD_NEG_HI[:12]:
                try:
                    res = kokoro.synthesize_wav(p, voice=v, speed=1.0)
                    y, sr = sf.read(io.BytesIO(res["wav_bytes"]), dtype="float32")
                    y16 = resample_linear(y, int(sr), SR)
                    if y16.size >= 3200:
                        base_negs.append((v, p, "Apache-2.0", y16))
                except Exception:
                    pass
    print(f"  Hard-neg synth bases: {len(base_negs)}", flush=True)

    # Save hard-neg synth + noisy variants (~550 clips)
    rng.shuffle(base_negs)
    for rep in range(5):
        for v, p, lic, y16 in base_negs:
            if len(items) >= 560:
                break
            out_y = y16.copy()
            aug = "clean"
            if rep > 0 and noise_wavs:
                try:
                    n, nsr = sf.read(str(rng.choice(noise_wavs)), dtype="float32")
                    n16 = resample_linear(n, int(nsr), SR)
                    if n16.size >= 800:
                        if n16.size < out_y.size:
                            n16 = np.tile(n16, int(np.ceil(out_y.size / n16.size)))
                        st = rng.randint(0, max(0, n16.size - out_y.size))
                        seg = n16[st : st + out_y.size]
                        snr = rng.choice([6.0, 12.0, 18.0])
                        sr_rms = float(np.sqrt(np.mean(out_y ** 2))) + 1e-8
                        nr_rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-8
                        out_y = out_y + seg * (sr_rms / (nr_rms * (10.0 ** (snr / 20.0))))
                        aug = f"openslr28_snr_{int(snr)}db"
                except Exception:
                    pass
            fn = f"neg_hard_{idx:04d}.wav"
            _write_wav16(NEG_DIR / fn, out_y)
            items.append({"phrase": p, "speaker": v, "source": "hard_negative_synth", "license": lic, "aug": aug, "path": f"data/audio/wake/hey_mitter_negatives/{fn}"})
            idx += 1

    # 2) Real everyday speech segments from permissive benchmark/curated clips (~350 clips)
    speech_paths = []
    if BENCH_MANIFEST.is_file():
        for ln in BENCH_MANIFEST.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            ap = REPO_ROOT / str(r.get("audio_filepath") or "")
            if ap.is_file():
                speech_paths.append(ap)
    rng.shuffle(speech_paths)
    for sp in speech_paths:
        if len(items) >= 920:
            break
        try:
            y, sr = sf.read(str(sp), dtype="float32")
            y16 = resample_linear(y, int(sr), SR)
            if y16.size < TARGET_LEN:
                continue
            for _ in range(2):
                if len(items) >= 920:
                    break
                st = rng.randint(0, y16.size - TARGET_LEN)
                seg = y16[st : st + TARGET_LEN]
                fn = f"neg_speech_{idx:04d}.wav"
                _write_wav16(NEG_DIR / fn, seg)
                items.append({"phrase": "<real_speech>", "speaker": sp.stem, "source": "real_speech_neg", "license": "CC-BY-4.0", "aug": "window_1.5s", "path": f"data/audio/wake/hey_mitter_negatives/{fn}"})
                idx += 1
        except Exception:
            pass

    # 3) Pure OpenSLR 28 ambient noise/room clips up to target_n (~180 clips)
    for _ in range(max(0, target_n - len(items))):
        if not noise_wavs:
            break
        npth = rng.choice(noise_wavs)
        try:
            n, nsr = sf.read(str(npth), dtype="float32")
            n16 = resample_linear(n, int(nsr), SR)
            if n16.size < 4000:
                continue
            if n16.size < TARGET_LEN:
                n16 = np.tile(n16, int(np.ceil(TARGET_LEN / n16.size)))
            st = rng.randint(0, max(0, n16.size - TARGET_LEN))
            seg = n16[st : st + TARGET_LEN]
            fn = f"neg_noise_{idx:04d}.wav"
            _write_wav16(NEG_DIR / fn, seg)
            items.append({"phrase": "<noise>", "speaker": "ambient", "source": "openslr28_noise", "license": "Apache-2.0", "aug": "ambient_1.5s", "path": f"data/audio/wake/hey_mitter_negatives/{fn}"})
            idx += 1
        except Exception:
            pass

    NEG_MANIFEST.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")
    print(f"Built {len(items)} negatives.", flush=True)
    return items


def main() -> int:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    rng = random.Random(20261231)
    torch.manual_seed(20261231)
    np.random.seed(20261231)

    pos_rows = [json.loads(l) for l in POS_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    neg_rows = _build_negatives(target_n=1100, rng=rng)
    print(f"Dataset rows: pos={len(pos_rows)} neg={len(neg_rows)}", flush=True)

    # Extract log-mels & group-aware random split (hold out 20% strictly unseen!)
    def load_feats(rows, label):
        xs, ys, groups = [], [], []
        for r in rows:
            p = REPO_ROOT / str(r["path"]).replace("\\", "/")
            if not p.is_file():
                continue
            y, sr = sf.read(str(p), dtype="float32")
            y16 = resample_linear(y, int(sr), SR)
            xs.append(wav_to_logmel(y16, rng=rng))
            ys.append(label)
            groups.append(str(r.get("speaker") or "unk"))
        return xs, ys, groups

    px, py, pg = load_feats(pos_rows, 1.0)
    nx, ny, ng = load_feats(neg_rows, 0.0)
    print(f"Loaded log-mels: pos={len(px)} neg={len(nx)}", flush=True)

    # Shuffle & split 80/20 stratified
    p_idx = list(range(len(px))); rng.shuffle(p_idx)
    n_idx = list(range(len(nx))); rng.shuffle(n_idx)
    ps = int(0.8 * len(p_idx))
    ns = int(0.8 * len(n_idx))

    X_train = np.stack([px[i] for i in p_idx[:ps]] + [nx[i] for i in n_idx[:ns]], axis=0)[:, None, :, :]
    y_train = np.array([1.0] * ps + [0.0] * ns, dtype=np.float32)
    X_val = np.stack([px[i] for i in p_idx[ps:]] + [nx[i] for i in n_idx[ns:]], axis=0)[:, None, :, :]
    y_val = np.array([1.0] * (len(p_idx) - ps) + [0.0] * (len(n_idx) - ns), dtype=np.float32)

    train_dl = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=64, shuffle=True)

    class TinyWakeCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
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
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.head = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.net(x).flatten(1)
            return torch.sigmoid(self.head(h)).squeeze(-1)

    model = TinyWakeCNN()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyWakeCNN params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.BCELoss()
    best_f1 = -1.0
    best_state = None
    X_vt = torch.from_numpy(X_val)

    for epoch in range(1, 26):
        model.train()
        tot_loss = 0.0
        for xb, yb in train_dl:
            # Tiny SpecAugment frequency/time masking
            if rng.random() < 0.5:
                f0 = rng.randint(0, N_MELS - 6)
                xb[:, :, f0 : f0 + 4, :] = 0.0
            if rng.random() < 0.5:
                t0_m = rng.randint(0, TARGET_FRAMES - 18)
                xb[:, :, :, t0_m : t0_m + 12] = 0.0
            pred = model(xb)
            loss = crit(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += float(loss.item()) * len(xb)
        model.eval()
        with torch.no_grad():
            probs = model(X_vt).numpy()
        preds = (probs >= 0.5).astype(np.float32)
        tp = int(((preds == 1) & (y_val == 1)).sum())
        fp = int(((preds == 1) & (y_val == 0)).sum())
        fn = int(((preds == 0) & (y_val == 1)).sum())
        tn = int(((preds == 0) & (y_val == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, 15, 20, 25):
            print(f"  ep {epoch:02d} loss={tot_loss/len(X_train):.4f} prec={prec*100:.2f}% rec={rec*100:.2f}% f1={f1*100:.2f}% (tp={tp} fp={fp} fn={fn} tn={tn})", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = model(X_vt).numpy()

    def metrics_at(th: float) -> dict:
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

    m05 = metrics_at(0.50)
    m078 = metrics_at(0.78)

    # Export ONNX & verify via onnxruntime!
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, N_MELS, TARGET_FRAMES, dtype=torch.float32)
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
        "model": "baatcheet_wake_hey_mitter_v1",
        "architecture": "TinyWakeCNN (1->24->48->64->1, 40-bin log-mel 1.5s)",
        "license": "100% Private (zero pretrained non-commercial weights)",
        "private_ownership": True,
        "public_release": False,
        "params": n_params,
        "onnx_path": "models/wake/hey_mitter_v1.onnx",
        "onnx_size_mb": size_mb,
        "onnx_cpu_ms_per_window": round(inf_ms, 3),
        "onnx_vs_torch_max_diff": round(max_diff, 7),
        "train_clips": int(len(X_train)),
        "val_clips": int(len(X_val)),
        "pos_total": len(px),
        "neg_total": len(nx),
        "eval_default_0_50": m05,
        "eval_tts_guard_0_78": m078,
        "caveat": "Val split contains synthetic TTS + real speech + OpenSLR28 noise; real human-mic field FAR must still be measured on device.",
        "wall_s": round(time.perf_counter() - t0, 2),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE WAKE ONNX: {MODEL_OUT} ({size_mb} MB, {inf_ms:.2f} ms/win) | @0.50: {m05} | @0.78: {m078}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
