"""Read-only Hugging Face metadata checks, yt-dlp CC-BY collector, and consented-dir collector."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .audio_prep import (
    chunk_wav_if_needed,
    evaluate_audio_qc,
    inspect_wav,
    transcode_to_canonical_wav,
)
from .license_policy import (
    BANNED_LICENSES,
    _url_unquote,
    canonicalize_license,
    evaluate_source_policy,
    validate_consent_sidecar,
)
from .manifest import build_manifest_record
from .source_registry import DEFAULT_REGISTRY_PATH, get_source, load_registry

AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".aac"})


def resolve_hf_token() -> str | None:
    """Resolve Hugging Face token from environment or local HF CLI cache without exposing it."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        val = token_file.read_text(encoding="utf-8", errors="replace").strip()
        if val:
            return val
    return None


def _http_get_json(url: str, *, token: str | None = None, timeout_sec: int = 15) -> tuple[int, Any, str]:
    headers = {"User-Agent": "Baatcheet-STT/0.1 (read-only metadata check)"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body), ""
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return exc.code, None, body[:300]
    except urllib.error.URLError as exc:
        return 0, None, str(exc.reason)
    except Exception as exc:
        return 0, None, str(exc)


def _extract_hf_license(meta: dict[str, Any]) -> str | None:
    card = meta.get("cardData")
    if isinstance(card, dict):
        lic = card.get("license")
        if isinstance(lic, list) and lic:
            return str(lic[0])
        if isinstance(lic, str) and lic.strip():
            return lic.strip()
    tags = meta.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("license:"):
                return tag.split(":", 1)[1].strip()
    return None


def check_hf_source_metadata(
    source_entry: dict[str, Any],
    *,
    token: str | None = None,
    api_base: str = "https://huggingface.co",
) -> dict[str, Any]:
    """Perform read-only Hugging Face API license and gated check for a dataset/model entry."""
    source_id = str(source_entry.get("source_id") or "")
    repo_id = str(source_entry.get("repo_id") or "")
    repo_type = str(source_entry.get("repo_type") or "datasets")
    hf_account = str(source_entry.get("hf_account") or "Shankar1162")
    registry_license = str(source_entry.get("license") or "")
    effective_token = token if token is not None else resolve_hf_token()

    url = f"{api_base.rstrip('/')}/api/{repo_type}/{repo_id}"
    status_code, meta, err_detail = _http_get_json(url, token=effective_token)

    if status_code == 0:
        return {
            "source_id": source_id,
            "repo_id": repo_id,
            "hf_account": hf_account,
            "status": "network_unavailable",
            "http_status": 0,
            "license": canonicalize_license(registry_license),
            "gated": source_entry.get("gated", False),
            "detail": err_detail or "Could not reach Hugging Face Hub API.",
        }

    if status_code in (401, 403):
        return {
            "source_id": source_id,
            "repo_id": repo_id,
            "hf_account": hf_account,
            "status": "auth_required_gated",
            "http_status": status_code,
            "license": canonicalize_license(registry_license),
            "gated": True,
            "detail": f"HF authentication/access required for {repo_id} (account {hf_account}).",
        }

    if status_code != 200 or not isinstance(meta, dict):
        return {
            "source_id": source_id,
            "repo_id": repo_id,
            "hf_account": hf_account,
            "status": "metadata_unavailable",
            "http_status": status_code,
            "license": canonicalize_license(registry_license),
            "gated": source_entry.get("gated", False),
            "detail": f"HF API returned HTTP {status_code}: {err_detail}",
        }

    remote_license = _extract_hf_license(meta)
    effective_license = remote_license or registry_license
    decision = evaluate_source_policy(
        source_id=source_id,
        repo_or_url=repo_id,
        raw_license=effective_license,
    )
    if not decision.allowed:
        return {
            "source_id": source_id,
            "repo_id": repo_id,
            "hf_account": hf_account,
            "status": "rejected_license",
            "http_status": status_code,
            "license": decision.canonical_license,
            "remote_license": remote_license,
            "gated": meta.get("gated", False),
            "detail": decision.reason,
        }

    gated_value = meta.get("gated", False)
    if gated_value not in (False, None, "false", "False"):
        if not effective_token:
            return {
                "source_id": source_id,
                "repo_id": repo_id,
                "hf_account": hf_account,
                "status": "auth_required_gated",
                "http_status": status_code,
                "license": decision.canonical_license,
                "remote_license": remote_license,
                "gated": gated_value,
                "detail": f"HF_TOKEN unset for gated repo {repo_id} (account {hf_account}); skipping download.",
            }
        # Probe tree endpoint with token to confirm access grant on account
        tree_url = f"{api_base.rstrip('/')}/api/{repo_type}/{repo_id}/tree/main"
        tree_code, _, tree_err = _http_get_json(tree_url, token=effective_token)
        if tree_code in (401, 403):
            return {
                "source_id": source_id,
                "repo_id": repo_id,
                "hf_account": hf_account,
                "status": "auth_required_gated",
                "http_status": tree_code,
                "license": decision.canonical_license,
                "remote_license": remote_license,
                "gated": gated_value,
                "detail": f"Gated repo {repo_id} denied access for provided token (HTTP {tree_code}): {tree_err}",
            }

    return {
        "source_id": source_id,
        "repo_id": repo_id,
        "hf_account": hf_account,
        "status": "accessible",
        "http_status": status_code,
        "license": decision.canonical_license,
        "remote_license": remote_license,
        "gated": gated_value,
        "detail": "License verified and HF metadata accessible.",
    }


def verify_registry_sources(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    *,
    token: str | None = None,
) -> dict[str, Any]:
    """Verify all registry sources against license policy and probe HF metadata read-only."""
    registry = load_registry(registry_path)
    results: list[dict[str, Any]] = []
    for entry in registry.get("sources", []):
        source_id = str(entry.get("source_id") or "")
        source_type = str(entry.get("type") or "")
        if source_type == "hf_dataset":
            results.append(check_hf_source_metadata(entry, token=token))
        elif source_type == "user_consent":
            decision = evaluate_source_policy(
                source_id=source_id,
                repo_or_url=str(entry.get("repo_id") or ""),
                raw_license=str(entry.get("license") or ""),
                consent_id="__registry_check__",
                consent_sidecar={
                    "consent_id": "__registry_check__",
                    "commercial_ai_training": True,
                    "withdrawal_supported": True,
                },
            )
            results.append(
                {
                    "source_id": source_id,
                    "repo_id": entry.get("repo_id"),
                    "status": "policy_verified" if decision.allowed else "rejected_license",
                    "license": decision.canonical_license,
                    "gated": False,
                    "detail": decision.reason,
                }
            )
        else:
            decision = evaluate_source_policy(
                source_id=source_id,
                repo_or_url=str(entry.get("repo_id") or ""),
                raw_license=str(entry.get("license") or ""),
            )
            results.append(
                {
                    "source_id": source_id,
                    "repo_id": entry.get("repo_id"),
                    "status": "policy_verified" if decision.allowed else "rejected_license",
                    "license": decision.canonical_license,
                    "gated": bool(entry.get("gated", False)),
                    "detail": decision.reason,
                }
            )
    return {
        "registry_path": str(registry_path).replace("\\", "/"),
        "hf_token_present": bool(token if token is not None else resolve_hf_token()),
        "sources": results,
    }


def is_youtube_cc_by_license(raw_license: str | None) -> tuple[bool, str]:
    """Verify YouTube metadata indicates Creative Commons Attribution reuse-allowed (non-SA, non-NC, non-ND)."""
    if not raw_license or not isinstance(raw_license, str):
        return False, "missing_youtube_license_metadata"
    decoded = _url_unquote(raw_license.strip())
    canonical = canonicalize_license(decoded)
    if canonical in BANNED_LICENSES:
        return False, f"banned_cc_modifier:{raw_license}"

    lowered = decoded.lower()
    collapsed = re.sub(r"[^a-z0-9]+", "", lowered)
    tokens = set(re.findall(r"[a-z0-9]+", lowered))
    if (
        any(
            bad in lowered
            for bad in (
                "sharealike",
                "share-alike",
                "share alike",
                "by-sa",
                "noncommercial",
                "non-commercial",
                "non commercial",
                "no-commercial",
                "no commercial",
                "non-profit",
                "non profit",
                "noderivs",
                "noderiv",
                "noderivatives",
                "noderivative",
                "no-deriv",
                "no deriv",
                "no-derivatives",
                "no derivatives",
                "by-nd",
                "academic",
                "research",
            )
        )
        or any(
            bad in collapsed
            for bad in (
                "sharealike",
                "noncommercial",
                "nocommercial",
                "nonprofit",
                "noderiv",
                "academiconly",
                "academicuse",
                "researchonly",
                "researchuse",
            )
        )
        or bool(re.search(r"(?:4\.0|3\.0|4|3|by)\s*[-_/()]*(?:(?:nc|sa|nd)\s*[-_/()]*)*(?:nc|sa|nd)(?![a-z])", lowered))
        or bool(tokens & {"sa", "nc", "nd", "noderiv", "noderivs", "noderivatives", "noderivative", "sharealike", "noncommercial", "nonprofit", "academic", "research"})
    ):
        return False, f"banned_cc_modifier:{raw_license}"
    if "creative commons attribution" in lowered and ("reuse allowed" in lowered or "cc-by" in lowered or "4.0" in lowered or "3.0" in lowered or lowered.endswith("attribution license")):
        return True, "CC-BY-YOUTUBE"
    if canonical == "CC-BY-YOUTUBE":
        return True, "CC-BY-YOUTUBE"
    return False, f"not_cc_by_youtube:{raw_license}"


def collect_youtube_cc_by(
    url: str,
    *,
    raw_dir: str | Path = "data/audio/raw/youtube",
    processed_dir: str | Path = "data/audio/processed/youtube",
    yt_dlp_bin: str = "yt-dlp",
    ffmpeg_bin: str = "ffmpeg",
    max_clips: int = 10,
    timeout_sec: int = 180,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect a YouTube URL with yt-dlp; download, transcode, chunk, and QC only if CC-BY."""
    curated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    meta_cmd = [yt_dlp_bin, "--dump-single-json", "--no-playlist", url]
    meta_proc = subprocess.run(
        meta_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if meta_proc.returncode != 0:
        rejected.append(
            {
                "source_id": "youtube_cc_by",
                "url": url,
                "license": "UNKNOWN",
                "verification_status": "rejected",
                "rejection_reason": f"yt_dlp_metadata_failed:{meta_proc.stderr.strip()[:240]}",
            }
        )
        return curated, rejected

    try:
        meta = json.loads(meta_proc.stdout)
    except json.JSONDecodeError as exc:
        rejected.append(
            {
                "source_id": "youtube_cc_by",
                "url": url,
                "license": "UNKNOWN",
                "verification_status": "rejected",
                "rejection_reason": f"yt_dlp_invalid_json:{exc}",
            }
        )
        return curated, rejected

    yt_license = meta.get("license")
    ok_cc_by, lic_reason = is_youtube_cc_by_license(yt_license)
    if not ok_cc_by:
        rejected.append(
            {
                "source_id": "youtube_cc_by",
                "url": url,
                "video_id": meta.get("id"),
                "title": meta.get("title"),
                "license": str(yt_license or "UNKNOWN"),
                "verification_status": "rejected",
                "rejection_reason": lic_reason,
            }
        )
        return curated, rejected

    video_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(meta.get("id") or "yt_clip"))
    raw_out_dir = Path(raw_dir)
    proc_out_dir = Path(processed_dir)
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    proc_out_dir.mkdir(parents=True, exist_ok=True)

    raw_template = str(raw_out_dir / f"{video_id}.%(ext)s")
    dl_cmd = [yt_dlp_bin, "--no-playlist", "-f", "bestaudio/best", "-o", raw_template, url]
    dl_proc = subprocess.run(
        dl_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if dl_proc.returncode != 0:
        rejected.append(
            {
                "source_id": "youtube_cc_by",
                "url": url,
                "video_id": video_id,
                "license": "CC-BY-YOUTUBE",
                "verification_status": "rejected",
                "rejection_reason": f"yt_dlp_download_failed:{dl_proc.stderr.strip()[:240]}",
            }
        )
        return curated, rejected

    downloaded_files = sorted(raw_out_dir.glob(f"{video_id}.*"))
    if not downloaded_files:
        rejected.append(
            {
                "source_id": "youtube_cc_by",
                "url": url,
                "video_id": video_id,
                "license": "CC-BY-YOUTUBE",
                "verification_status": "rejected",
                "rejection_reason": "yt_dlp_no_output_file",
            }
        )
        return curated, rejected

    raw_file = downloaded_files[0]
    canonical_wav = proc_out_dir / f"yt_{video_id}.wav"
    try:
        transcode_to_canonical_wav(raw_file, canonical_wav, ffmpeg_bin=ffmpeg_bin, timeout_sec=timeout_sec)
    except Exception as exc:
        rejected.append(
            {
                "source_id": "youtube_cc_by",
                "url": url,
                "video_id": video_id,
                "audio_filepath": str(raw_file).replace("\\", "/"),
                "license": "CC-BY-YOUTUBE",
                "verification_status": "rejected",
                "rejection_reason": f"ffmpeg_transcode_error:{exc}",
            }
        )
        return curated, rejected

    chunks = chunk_wav_if_needed(canonical_wav, proc_out_dir, stem_prefix=f"yt_{video_id}")
    speaker = str(meta.get("channel_id") or meta.get("uploader_id") or f"yt_{video_id}")
    session = f"yt_ses_{video_id}"

    for chunk in chunks[:max_clips]:
        metrics = inspect_wav(chunk["audio_filepath"])
        qc = evaluate_audio_qc(metrics, text="", lang_mix="hi-en", verification_status="pending")
        if not qc.passed:
            rejected.append(
                {
                    "id": Path(chunk["audio_filepath"]).stem,
                    "audio_filepath": chunk["audio_filepath"],
                    "source_id": "youtube_cc_by",
                    "license": "CC-BY-YOUTUBE",
                    "verification_status": "rejected",
                    "rejection_reason": ",".join(qc.reasons),
                }
            )
            continue

        curated.append(
            build_manifest_record(
                {
                    "id": Path(chunk["audio_filepath"]).stem,
                    "audio_filepath": chunk["audio_filepath"],
                    "duration": metrics.duration,
                    "sample_rate": metrics.sample_rate,
                    "channels": metrics.channels,
                    "bit_depth": metrics.bit_depth,
                    "audio_sha256": metrics.audio_sha256,
                    "text": "",
                    "speaker": speaker,
                    "session": session,
                    "channel": "youtube_audio",
                    "snr_db": metrics.snr_db,
                    "clipping_ratio": metrics.clipping_ratio,
                    "speech_ratio": metrics.speech_ratio,
                    "chars_per_sec": 0.0,
                    "lang_mix": "hi-en",
                    "slices": ["youtube_cc_by"],
                    "source_id": "youtube_cc_by",
                    "license": "CC-BY-YOUTUBE",
                    "consent_id": None,
                    "tts_ready": False,
                    "verification_status": "pending",
                    "lineage": chunk["lineage"],
                }
            )
        )
    return curated, rejected


def _find_consent_sidecar(audio_path: Path, root_dir: Path) -> Path | None:
    candidates = [
        audio_path.with_suffix(".consent.json"),
        audio_path.parent / f"{audio_path.stem}_consent.json",
        audio_path.parent / "consent.json",
        root_dir / "consent.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _load_clip_metadata(root_dir: Path) -> dict[str, dict[str, Any]]:
    meta_by_key: dict[str, dict[str, Any]] = {}
    jsonl_path = root_dir / "metadata.jsonl"
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                for key_field in ("filename", "audio_filepath", "id"):
                    if item.get(key_field):
                        meta_by_key[str(item[key_field])] = item
                        meta_by_key[Path(str(item[key_field])).name] = item
                        meta_by_key[Path(str(item[key_field])).stem] = item
    json_path = root_dir / "metadata.json"
    if json_path.is_file():
        raw = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        items = raw if isinstance(raw, list) else raw.get("clips", []) if isinstance(raw, dict) else []
        for item in items:
            if isinstance(item, dict):
                for key_field in ("filename", "audio_filepath", "id"):
                    if item.get(key_field):
                        meta_by_key[str(item[key_field])] = item
                        meta_by_key[Path(str(item[key_field])).name] = item
                        meta_by_key[Path(str(item[key_field])).stem] = item
    return meta_by_key


def collect_consented_directory(
    consented_dir: str | Path,
    *,
    processed_dir: str | Path = "data/audio/processed/consented",
    ffmpeg_bin: str = "ffmpeg",
    max_clips: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ingest user-consented recordings requiring verified consent.json sidecar."""
    root = Path(consented_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Consented directory does not exist: {root}")

    proc_out_dir = Path(processed_dir)
    proc_out_dir.mkdir(parents=True, exist_ok=True)
    meta_lookup = _load_clip_metadata(root)

    audio_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )

    curated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, src_audio in enumerate(audio_files):
        if len(curated) >= max_clips:
            break

        sidecar_path = _find_consent_sidecar(src_audio, root)
        if sidecar_path is None:
            rejected.append(
                {
                    "id": src_audio.stem,
                    "audio_filepath": str(src_audio).replace("\\", "/"),
                    "source_id": "user_consented_hinglish",
                    "license": "OWN-CONSENT-V3",
                    "verification_status": "rejected",
                    "rejection_reason": "missing_consent_sidecar",
                }
            )
            continue

        clip_meta = (
            meta_lookup.get(src_audio.name)
            or meta_lookup.get(src_audio.stem)
            or {}
        )
        per_file_json = src_audio.with_suffix(".json")
        if not clip_meta and per_file_json.is_file() and per_file_json.name != "consent.json":
            try:
                loaded_meta = json.loads(per_file_json.read_text(encoding="utf-8", errors="replace"))
                if isinstance(loaded_meta, dict):
                    clip_meta = loaded_meta
            except json.JSONDecodeError:
                clip_meta = {}

        ok_consent, consent_reason, consent_obj = validate_consent_sidecar(
            sidecar_path,
            expected_consent_id=clip_meta.get("consent_id"),
        )
        if not ok_consent or consent_obj is None:
            rejected.append(
                {
                    "id": src_audio.stem,
                    "audio_filepath": str(src_audio).replace("\\", "/"),
                    "source_id": "user_consented_hinglish",
                    "license": "OWN-CONSENT-V3",
                    "verification_status": "rejected",
                    "rejection_reason": consent_reason,
                }
            )
            continue

        consent_id = str(consent_obj["consent_id"]).strip()
        decision = evaluate_source_policy(
            source_id=str(clip_meta.get("source_id") or "user_consented_hinglish"),
            repo_or_url=str(src_audio),
            raw_license=str(clip_meta.get("license") or "OWN-CONSENT-V3"),
            consent_id=consent_id,
            consent_sidecar=consent_obj,
        )
        if not decision.allowed:
            rejected.append(
                {
                    "id": src_audio.stem,
                    "audio_filepath": str(src_audio).replace("\\", "/"),
                    "source_id": str(clip_meta.get("source_id") or "user_consented_hinglish"),
                    "license": decision.canonical_license,
                    "consent_id": consent_id,
                    "verification_status": "rejected",
                    "rejection_reason": decision.reason,
                }
            )
            continue

        clip_id = str(clip_meta.get("id") or f"consented_{idx:06d}_{src_audio.stem}")
        target_wav = proc_out_dir / f"{clip_id}.wav"
        try:
            transcode_to_canonical_wav(src_audio, target_wav, ffmpeg_bin=ffmpeg_bin)
        except Exception as exc:
            rejected.append(
                {
                    "id": clip_id,
                    "audio_filepath": str(src_audio).replace("\\", "/"),
                    "source_id": "user_consented_hinglish",
                    "license": decision.canonical_license,
                    "consent_id": consent_id,
                    "verification_status": "rejected",
                    "rejection_reason": f"ffmpeg_transcode_error:{exc}",
                }
            )
            continue

        chunks = chunk_wav_if_needed(target_wav, proc_out_dir, stem_prefix=clip_id)
        text = str(clip_meta.get("text") or "").strip()
        lang_mix = str(clip_meta.get("lang_mix") or "hi-en")
        verification_status = str(clip_meta.get("verification_status") or "pending")

        for chunk in chunks:
            if len(curated) >= max_clips:
                break
            chunk_text = text if len(chunks) == 1 else ""
            metrics = inspect_wav(chunk["audio_filepath"])
            qc = evaluate_audio_qc(
                metrics,
                text=chunk_text,
                lang_mix=lang_mix,
                verification_status=verification_status,
                snr_db_override=clip_meta.get("snr_db"),
            )
            if not qc.passed:
                rejected.append(
                    {
                        "id": Path(chunk["audio_filepath"]).stem,
                        "audio_filepath": chunk["audio_filepath"],
                        "source_id": "user_consented_hinglish",
                        "license": decision.canonical_license,
                        "consent_id": consent_id,
                        "verification_status": "rejected",
                        "rejection_reason": ",".join(qc.reasons),
                    }
                )
                continue

            curated.append(
                {
                    **build_manifest_record(
                        {
                            **clip_meta,
                            "id": Path(chunk["audio_filepath"]).stem if len(chunks) > 1 else clip_id,
                            "audio_filepath": chunk["audio_filepath"],
                            "duration": metrics.duration,
                            "sample_rate": metrics.sample_rate,
                            "channels": metrics.channels,
                            "bit_depth": metrics.bit_depth,
                            "audio_sha256": metrics.audio_sha256,
                            "text": chunk_text,
                            "speaker": str(clip_meta.get("speaker") or consent_obj.get("speaker") or f"spk_{consent_id}"),
                            "session": str(clip_meta.get("session") or f"ses_{consent_id}"),
                            "snr_db": clip_meta.get("snr_db") if clip_meta.get("snr_db") is not None else metrics.snr_db,
                            "clipping_ratio": metrics.clipping_ratio,
                            "speech_ratio": metrics.speech_ratio,
                            "chars_per_sec": qc.chars_per_sec,
                            "lang_mix": lang_mix,
                            "source_id": "user_consented_hinglish",
                            "license": decision.canonical_license,
                            "consent_id": consent_id,
                            "tts_ready": qc.tts_ready,
                            "verification_status": verification_status,
                            "lineage": chunk["lineage"],
                        }
                    ),
                    "consent_sidecar_path": str(sidecar_path),
                }
            )

    return curated, rejected


def collect_hf_source(
    source_id: str,
    *,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    token: str | None = None,
) -> dict[str, Any]:
    """Check HF source policy + gated access status without crashing when HF_TOKEN is unset."""
    entry = get_source(source_id, path=registry_path)
    if entry is None:
        return {
            "source_id": source_id,
            "status": "unknown_source",
            "detail": f"Source '{source_id}' not found in {registry_path}.",
        }
    return check_hf_source_metadata(entry, token=token)
