"""Extensible custom pronunciation and expansion exception dictionary for Baatcheet-TTS."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Sequence
import unicodedata

DEFAULT_SEED_PATH: Path = Path(__file__).resolve().parent / "data" / "exceptions_seed.json"


@dataclass(frozen=True)
class ExceptionEntry:
    """Single exception dictionary rule mapping a surface token to spoken text/phonemes."""

    token: str
    spoken: str
    phonemes: str | None = None
    lang: str = "hi_deva"
    category: str = "general"
    case_sensitive: bool = False


class ExceptionDictionary:
    """O(1)-lookup exception dictionary supporting seed JSON and JSON/TSV overlays."""

    def __init__(self, entries: Iterable[ExceptionEntry] | None = None) -> None:
        self._exact_map: dict[str, ExceptionEntry] = {}
        self._lower_map: dict[str, ExceptionEntry] = {}
        self._all_entries: dict[tuple[str, bool], ExceptionEntry] = {}
        if entries is not None:
            self.add_entries(entries)

    @classmethod
    def default(cls) -> ExceptionDictionary:
        """Load the built-in seed exception dictionary."""
        return cls.from_files(seed_path=DEFAULT_SEED_PATH)

    @classmethod
    def from_files(
        cls,
        seed_path: Path | str | None = DEFAULT_SEED_PATH,
        overlay_paths: Sequence[Path | str] | None = None,
    ) -> ExceptionDictionary:
        """Build a dictionary from a seed JSON file and optional JSON/TSV overlays."""
        dictionary = cls()
        if seed_path is not None:
            path = Path(seed_path)
            if path.is_file():
                dictionary.load_file(path)
        for overlay in overlay_paths or ():
            dictionary.load_file(Path(overlay))
        return dictionary

    def __len__(self) -> int:
        return len(self._all_entries)

    def __contains__(self, token: str) -> bool:
        return self.lookup(token) is not None

    def add_entry(self, entry: ExceptionEntry) -> None:
        """Insert or override a single exception entry in O(1)."""
        norm_token = unicodedata.normalize("NFC", entry.token.strip())
        if not norm_token:
            return
        norm_spoken = unicodedata.normalize("NFC", entry.spoken.strip())
        normalized_entry = ExceptionEntry(
            token=norm_token,
            spoken=norm_spoken,
            phonemes=entry.phonemes.strip() if entry.phonemes else None,
            lang=entry.lang.strip() or "hi_deva",
            category=entry.category.strip() or "general",
            case_sensitive=bool(entry.case_sensitive),
        )
        self._all_entries[(norm_token, normalized_entry.case_sensitive)] = normalized_entry
        if normalized_entry.case_sensitive:
            self._exact_map[norm_token] = normalized_entry
        else:
            self._exact_map[norm_token] = normalized_entry
            self._lower_map[norm_token.lower()] = normalized_entry

    def add_entries(self, entries: Iterable[ExceptionEntry]) -> None:
        """Bulk-insert exception entries."""
        for entry in entries:
            self.add_entry(entry)

    def lookup(self, token: str) -> ExceptionEntry | None:
        """Lookup a token in O(1), honoring case-sensitive rules first."""
        if not token:
            return None
        norm = unicodedata.normalize("NFC", token.strip())
        if not norm:
            return None

        exact = self._exact_map.get(norm)
        if exact is not None:
            return exact

        lowered = norm.lower()
        ci = self._lower_map.get(lowered)
        if ci is not None:
            return ci

        # Fallback for dotted abbreviations when passed without trailing punctuation or vice-versa
        if norm.endswith("."):
            stripped = norm[:-1]
            exact_no_dot = self._exact_map.get(stripped)
            if exact_no_dot is not None and not exact_no_dot.case_sensitive:
                return exact_no_dot
            ci_no_dot = self._lower_map.get(stripped.lower())
            if ci_no_dot is not None:
                return ci_no_dot
        return None

    def load_file(self, path: Path | str) -> int:
        """Load entries from a `.json` or `.tsv` file; returns number of entries loaded."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Exception dictionary file not found: {target}")
        suffix = target.suffix.lower()
        if suffix == ".tsv":
            return self.load_tsv(target)
        return self.load_json(target)

    def load_json(self, path: Path | str) -> int:
        """Load entries from a JSON file (list of objects, `{entries: [...]}`, or `{tok: val}`)."""
        target = Path(path)
        raw: Any = json.loads(target.read_text(encoding="utf-8"))
        loaded = 0

        if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
            items = raw["entries"]
        elif isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict):
            items = []
            for tok, val in raw.items():
                if isinstance(val, str):
                    items.append({"token": tok, "spoken": val})
                elif isinstance(val, dict):
                    items.append({"token": tok, **val})
        else:
            raise ValueError(f"Unsupported JSON exception dictionary schema in {target}")

        for item in items:
            if not isinstance(item, dict):
                continue
            token = str(item.get("token") or "").strip()
            spoken = str(item.get("spoken") or "").strip()
            if not token or not spoken:
                continue
            self.add_entry(
                ExceptionEntry(
                    token=token,
                    spoken=spoken,
                    phonemes=str(item["phonemes"]).strip() if item.get("phonemes") else None,
                    lang=str(item.get("lang") or "hi_deva"),
                    category=str(item.get("category") or "general"),
                    case_sensitive=bool(item.get("case_sensitive", False)),
                )
            )
            loaded += 1
        return loaded

    def load_tsv(self, path: Path | str) -> int:
        """Load entries from a TSV file: `token<TAB>spoken[<TAB>phonemes[<TAB>category[<TAB>lang[<TAB>case_sensitive]]]]`."""
        target = Path(path)
        loaded = 0
        for line_no, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cols = raw_line.split("\t")
            if line_no == 1 and cols[0].strip().lower() == "token":
                continue
            if len(cols) < 2:
                continue
            token = cols[0].strip()
            spoken = cols[1].strip()
            if not token or not spoken:
                continue
            phonemes = cols[2].strip() if len(cols) > 2 and cols[2].strip() else None
            category = cols[3].strip() if len(cols) > 3 and cols[3].strip() else "general"
            lang = cols[4].strip() if len(cols) > 4 and cols[4].strip() else "hi_deva"
            case_sensitive = (
                cols[5].strip().lower() in {"1", "true", "yes"}
                if len(cols) > 5 and cols[5].strip()
                else False
            )
            self.add_entry(
                ExceptionEntry(
                    token=token,
                    spoken=spoken,
                    phonemes=phonemes,
                    lang=lang,
                    category=category,
                    case_sensitive=case_sensitive,
                )
            )
            loaded += 1
        return loaded
