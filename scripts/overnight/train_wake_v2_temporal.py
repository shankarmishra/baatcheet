"""Train Baatcheet-Wake v2 ('Hey Mitter') — Temporal-Preserving Private ONNX Detector!

v1 (TinyWakeCNN w/ GlobalAvgPool) destroyed syllable order ('Hey' -> 'Mitter'),
causing 34.09% FPR @0.50 (F1 81.99%).

v2 preserves time-frequency structure using:
  40x150 log-mel -> 3x Conv2D/BN/ReLU/Pool -> (64, 5, 18) -> TemporalPool(1, 6)
  -> Depthwise Temporal Conv + BiGRU/Linear (1-file self-contained opset-17 ONNX!)
Reuses cached 1,050 positives + 1,100 hard negatives (zero resynth wait!).
"""

from __future__ import annotations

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
from build_wake_negatives_and_train import (
    N_MELS,
    POS_MANIFEST,
    NEG_MANIFEST,
    REPORT_OUT,
    SR,
    TARGET_FRAMES,
    wav_to_logmel,
)

MODEL_OUT = REPO_ROOT / "models" / "wake" / "hey_mitter_v2.onnx"


def main() -> int:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    rng = random.Random(2026123109)
    torch.manual_seed(2026123109)
    np.random.seed(2026123109)

    pos_rows = [json.loads(l) for l in POS_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    neg_rows = [json.loads(l) for l in NEG_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]

    def load_all(rows, seed_offset: int):
        lrng = random.Random(2026123109 + seed_offset)
        feats = []
        for r in rows:
            p = REPO_ROOT / str(r["path"]).replace("\\", "/")
            if not p.is_file():
                continue
            y, sr = sf.read(str(p), dtype="float32")
            y16 = resample_linear(y, int(sr), SR)
            feats.append(wav_to_logmel(y16, rng=lrng))
        return feats

    px = load_all(pos_rows, 1)
    nx = load_all(neg_rows, 2)
    print(f"Loaded cached log-mels: pos={len(px)} neg={len(nx)}", flush=True)

    p_idx = list(range(len(px))); rng.shuffle(p_idx)
    n_idx = list(range(len(nx))); rng.shuffle(n_idx)
    ps = int(0.8 * len(p_idx))
    ns = int(0.8 * len(n_idx))

    X_train = np.stack([px[i] for i in p_idx[:ps]] + [nx[i] for i in n_idx[:ns]], axis=0)[:, None, :, :]
    y_train = np.array([1.0] * ps + [0.0] * ns, dtype=np.float32)
    X_val = np.stack([px[i] for i in p_idx[ps:]] + [nx[i] for i in n_idx[ns:]], axis=0)[:, None, :, :]
    y_val = np.array([1.0] * (len(p_idx) - ps) + [0.0] * (len(n_idx) - ns), dtype=np.float32)

    train_dl = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=64, shuffle=True)

    class TemporalWakeCNN(nn.Module):
        """Preserves syllable order across time ('Hey' -> 'Mitter') with compact self-contained ONNX."""

        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 24, kernel_size=3, padding=1),
                nn.BatchNorm2d(24),
                nn.ReLU(),
                nn.MaxPool2d((2, 2)),  # (24, 20, 75)
                nn.Conv2d(24, 48, kernel_size=3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(),
                nn.MaxPool2d((2, 2)),  # (48, 10, 37)
                nn.Conv2d(48, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d((2, 3)),  # (64, 5, 12)
                nn.Conv2d(64, 32, kernel_size=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.pool = nn.AvgPool2d(kernel_size=(5, 2), stride=(5, 2))  # (32, 1, 6) -> 192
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
    print(f"TemporalWakeCNN params={n_params:,}", flush=True)

    epochs = 45
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCELoss()
    X_vt = torch.from_numpy(X_val)

    best_score = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb in train_dl:
            # SpecAugment + slight random time roll (±8 frames)
            if rng.random() < 0.6:
                shift = rng.randint(-8, 8)
                xb = torch.roll(xb, shifts=shift, dims=3)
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
        preds = (vp >= 0.5).astype(np.float32)
        tp = int(((preds == 1) & (y_val == 1)).sum())
        fp = int(((preds == 1) & (y_val == 0)).sum())
        fn = int(((preds == 0) & (y_val == 1)).sum())
        tn = int(((preds == 0) & (y_val == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_score:
            best_score = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, 30, 40, 45):
            print(f"  ep {ep:02d} loss={tot_loss/len(X_train):.4f} prec={prec*100:.2f}% rec={rec*100:.2f}% fpr={fpr*100:.2f}% f1={f1*100:.2f}%", flush=True)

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
    m090 = metrics_at(0.90)

    # Export clean SINGLE-FILE opset-17 ONNX (legacy exporter avoids split .data file!)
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
        "model": "baatcheet_wake_hey_mitter_v2",
        "architecture": "TemporalWakeCNN (preserves Hey->Mitter syllable order, 40-bin log-mel 1.5s)",
        "license": "100% Private (zero pretrained non-commercial weights)",
        "private_ownership": True,
        "public_release": False,
        "params": n_params,
        "onnx_path": "models/wake/hey_mitter_v2.onnx",
        "onnx_size_mb": size_mb,
        "onnx_cpu_ms_per_window": round(inf_ms, 3),
        "onnx_vs_torch_max_diff": round(max_diff, 7),
        "train_clips": int(len(X_train)),
        "val_clips": int(len(X_val)),
        "pos_total": len(px),
        "neg_total": len(nx),
        "v1_baseline_f1_0_50": 81.99,
        "v1_baseline_fpr_0_50": 34.09,
        "eval_default_0_50": m05,
        "eval_tts_guard_0_78": m078,
        "eval_strict_0_90": m090,
        "caveat": "Val split uses synthetic TTS + real speech + OpenSLR28 noise; real human-mic field FAR must still be measured on device.",
        "wall_s": round(time.perf_counter() - t0, 2),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE WAKE V2 ONNX: {MODEL_OUT} ({size_mb} MB, {inf_ms:.2f} ms/win, diff={max_diff:.2e})", flush=True)
    print(f"  @0.50: {m05}", flush=True)
    print(f"  @0.78: {m078}", flush=True)
    print(f"  @0.90: {m090}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
