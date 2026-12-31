"""Pure-Python Indian number, currency, time, date, phone, and unit normalizer in Hindi."""

from __future__ import annotations

import re

PLACE_VALUE_NAMES: tuple[str, ...] = (
    "इकाई",
    "दहाई",
    "सैकड़ा",
    "हज़ार",
    "लाख",
    "करोड़",
    "अरब",
)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_UNITS_0_TO_99: tuple[str, ...] = (
    "शून्य", "एक", "दो", "तीन", "चार", "पांच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
)

_DIGIT_WORDS: tuple[str, ...] = _UNITS_0_TO_99[:10]

_HINDI_MONTHS: dict[int, str] = {
    1: "जनवरी",
    2: "फ़रवरी",
    3: "मार्च",
    4: "अप्रैल",
    5: "मई",
    6: "जून",
    7: "जुलाई",
    8: "अगस्त",
    9: "सितंबर",
    10: "अक्टूबर",
    11: "नवंबर",
    12: "दिसंबर",
}

_SCALE_WORD_MAP: dict[str, str] = {
    "hundred": "सौ",
    "सौ": "सौ",
    "thousand": "हज़ार",
    "हज़ार": "हज़ार",
    "हजार": "हज़ार",
    "k": "हज़ार",
    "lakh": "लाख",
    "lakhs": "लाख",
    "lac": "लाख",
    "lacs": "लाख",
    "लाख": "लाख",
    "crore": "करोड़",
    "crores": "करोड़",
    "cr": "करोड़",
    "करोड़": "करोड़",
    "करोड": "करोड़",
    "arab": "अरब",
    "अरब": "अरब",
    "kharab": "खरब",
    "खरब": "खरब",
}

_UNIT_MAP: dict[str, str] = {
    "km/h": "किलोमीटर प्रति घंटा",
    "kmph": "किलोमीटर प्रति घंटा",
    "km": "किलोमीटर",
    "cm": "सेंटीमीटर",
    "mm": "मिलीमीटर",
    "m": "मीटर",
    "kg": "किलोग्राम",
    "mg": "मिलीग्राम",
    "g": "ग्राम",
    "gm": "ग्राम",
    "gms": "ग्राम",
    "ml": "मिलीलीटर",
    "l": "लीटर",
    "ltr": "लीटर",
    "hr": "घंटे",
    "hrs": "घंटे",
    "min": "मिनट",
    "mins": "मिनट",
    "sec": "सेकंड",
    "secs": "सेकंड",
    "gb": "जी बी",
    "mb": "एम बी",
    "kb": "के बी",
    "tb": "टी बी",
    "mbps": "एम बी पी एस",
    "kbps": "के बी पी एस",
    "hz": "हर्ट्ज़",
    "khz": "किलोहर्ट्ज़",
    "mah": "एम ए एच",
    "°c": "डिग्री सेल्सियस",
    "°f": "डिग्री फ़ारेनहाइट",
}


def normalize_digits(text: str) -> str:
    """Convert Devanagari digits (०-९) to ASCII digits (0-9)."""
    return text.translate(_DEVANAGARI_DIGITS)


def _int_below_1000(n: int) -> str:
    if n < 100:
        return _UNITS_0_TO_99[n]
    hundreds, rem = divmod(n, 100)
    parts = [f"{_UNITS_0_TO_99[hundreds]} सौ"]
    if rem:
        parts.append(_UNITS_0_TO_99[rem])
    return " ".join(parts)


def number_to_hindi(n: int) -> str:
    """Convert an integer into Hindi words using the Indian place-value system."""
    if n < 0:
        return f"माइनस {number_to_hindi(-n)}"
    if n < 100:
        return _UNITS_0_TO_99[n]
    if n < 1000:
        return _int_below_1000(n)

    parts: list[str] = []
    units: list[tuple[int, str]] = [
        (10**11, "खरब"),
        (10**9, "अरब"),
        (10**7, "करोड़"),
        (10**5, "लाख"),
        (10**3, "हज़ार"),
    ]
    rem = n
    for divisor, label in units:
        if rem >= divisor:
            q, rem = divmod(rem, divisor)
            if q >= 1000:
                parts.append(f"{number_to_hindi(q)} {label}")
            else:
                parts.append(f"{_int_below_1000(q)} {label}")
    if rem > 0:
        parts.append(_int_below_1000(rem))
    return " ".join(parts)


def digits_to_hindi(digits: str) -> str:
    """Convert a sequence of digits into space-separated Hindi digit words."""
    ascii_digits = normalize_digits(digits)
    return " ".join(_DIGIT_WORDS[int(ch)] for ch in ascii_digits if ch.isdigit())


def decimal_to_hindi(num_str: str) -> str:
    """Convert a decimal or integer string into Hindi words."""
    clean = normalize_digits(num_str).replace(",", "").strip()
    if clean.startswith("-"):
        return f"माइनस {decimal_to_hindi(clean[1:])}"
    if "." not in clean:
        return number_to_hindi(int(clean))
    int_part, frac_part = clean.split(".", 1)
    int_words = number_to_hindi(int(int_part or "0"))
    if not frac_part:
        return int_words
    frac_words = digits_to_hindi(frac_part)
    return f"{int_words} दशमलव {frac_words}"


def _scaled_fraction_to_hindi(num_str: str, scale_hi: str) -> str:
    """Format idiomatic Hindi fractions (डेढ़, ढाई, साढ़े, सवा, पौने) with a scale unit."""
    clean = normalize_digits(num_str).replace(",", "").strip()
    if "." not in clean:
        return f"{number_to_hindi(int(clean))} {scale_hi}"

    int_s, frac_s = clean.split(".", 1)
    whole = int(int_s or "0")
    frac_norm = frac_s.rstrip("0")

    if frac_norm == "5":
        if whole == 1:
            return f"डेढ़ {scale_hi}"
        if whole == 2:
            return f"ढाई {scale_hi}"
        if whole >= 3:
            return f"साढ़े {number_to_hindi(whole)} {scale_hi}"
    if frac_norm == "25" and whole >= 1:
        if whole == 1:
            return f"सवा {scale_hi}"
        return f"सवा {number_to_hindi(whole)} {scale_hi}"
    if frac_norm == "75" and whole >= 1:
        return f"पौने {number_to_hindi(whole + 1)} {scale_hi}"

    return f"{decimal_to_hindi(clean)} {scale_hi}"


# --- Currency ---
_CURRENCY_RE = re.compile(
    r"(?:₹|Rs\.?|INR)\s*([0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?)"
    r"(?:\s*(hundred|thousand|lakhs?|lacs?|crores?|arab|kharab|cr|k|सौ|हज़ार|हजार|लाख|करोड़|करोड|अरब|खरब)(?![A-Za-z0-9\u0900-\u097F]))?"
    r"(?:\s*/-)?"
    r"(?:\s+(?:रुपये|रुपया|रुपए|rupees?|rupaye)(?![A-Za-z0-9\u0900-\u097F]))?",
    re.IGNORECASE,
)


def expand_currency(text: str) -> str:
    """Expand Indian currency expressions (₹, Rs., INR) into Hindi words."""

    def _repl(match: re.Match[str]) -> str:
        raw_num = normalize_digits(match.group(1)).replace(",", "")
        raw_scale = match.group(2)
        if raw_scale:
            scale_hi = _SCALE_WORD_MAP.get(raw_scale.lower(), raw_scale)
            return f"{_scaled_fraction_to_hindi(raw_num, scale_hi)} रुपये"

        if "." in raw_num:
            int_s, frac_s = raw_num.split(".", 1)
            rupees = int(int_s or "0")
            paise_str = (frac_s + "00")[:2]
            paise = int(paise_str)
            r_unit = "रुपया" if rupees == 1 else "रुपये"
            if paise == 0:
                return f"{number_to_hindi(rupees)} {r_unit}"
            p_unit = "पैसा" if paise == 1 else "पैसे"
            return f"{number_to_hindi(rupees)} {r_unit} {number_to_hindi(paise)} {p_unit}"

        rupees = int(raw_num)
        r_unit = "रुपया" if rupees == 1 else "रुपये"
        return f"{number_to_hindi(rupees)} {r_unit}"

    return _CURRENCY_RE.sub(_repl, text)


# --- Dates (Indian DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, and ISO YYYY-MM-DD) ---
_DATE_DMY_RE = re.compile(
    r"(?<![\d/.-])([0-3]?[0-9०-९])[/\-.]([0-1]?[0-9०-९])[/\-.]([0-9०-९]{4})(?![\d/.-])"
)
_DATE_ISO_RE = re.compile(
    r"(?<![\d/.-])([0-9०-९]{4})-([0-1]?[0-9०-९])-([0-3]?[0-9०-९])(?![\d/.-])"
)


def _format_hindi_date(day: int, month: int, year: int) -> str | None:
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    month_hi = _HINDI_MONTHS[month]
    return f"{number_to_hindi(day)} {month_hi} {number_to_hindi(year)}"


def expand_dates(text: str) -> str:
    """Expand Indian DD/MM/YYYY (and ISO YYYY-MM-DD) dates to Hindi words."""

    def _repl_iso(match: re.Match[str]) -> str:
        y = int(normalize_digits(match.group(1)))
        m = int(normalize_digits(match.group(2)))
        d = int(normalize_digits(match.group(3)))
        formatted = _format_hindi_date(d, m, y)
        return formatted if formatted is not None else match.group(0)

    def _repl_dmy(match: re.Match[str]) -> str:
        d = int(normalize_digits(match.group(1)))
        m = int(normalize_digits(match.group(2)))
        y = int(normalize_digits(match.group(3)))
        formatted = _format_hindi_date(d, m, y)
        return formatted if formatted is not None else match.group(0)

    out = _DATE_ISO_RE.sub(_repl_iso, text)
    return _DATE_DMY_RE.sub(_repl_dmy, out)


# --- Time (12h/24h, AM/PM, irregular Hindi idioms) ---
_TIME_RE = re.compile(
    r"(?<![\d:])([0-2]?[0-9०-९]):([0-5][0-9०-९])(?::([0-5][0-9०-९]))?"
    r"(?:\s*(a\.?m\.?|p\.?m\.?|AM|PM|am|pm))?(?![\d:])"
)


def _time_period_prefix(hour_24: int) -> str:
    if 4 <= hour_24 < 12:
        return "सुबह"
    if 12 <= hour_24 < 16:
        return "दोपहर"
    if 16 <= hour_24 < 20:
        return "शाम"
    return "रात"


def format_hindi_time(
    hour: int,
    minute: int,
    second: int | None = None,
    meridiem: str | None = None,
) -> str | None:
    """Convert clock time to idiomatic Hindi words."""
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    if second is not None and not (0 <= second <= 59):
        return None

    prefix = ""
    if meridiem:
        mer_clean = meridiem.replace(".", "").lower()
        if mer_clean == "am":
            h24 = 0 if hour == 12 else hour
            prefix = _time_period_prefix(h24)
            h12 = 12 if hour == 0 else (hour if hour <= 12 else hour % 12)
        else:
            h24 = hour if hour >= 12 else hour + 12
            prefix = _time_period_prefix(h24)
            h12 = 12 if hour in (0, 12) else hour % 12
    else:
        if hour >= 13:
            prefix = _time_period_prefix(hour)
            h12 = hour - 12
        elif hour == 0:
            h12 = 12
        else:
            h12 = hour

    next_h12 = 1 if h12 == 12 else h12 + 1
    if second is None:
        if minute == 0:
            core = f"{number_to_hindi(h12)} बजे"
        elif minute == 15:
            core = f"सवा {number_to_hindi(h12)} बजे"
        elif minute == 30:
            if h12 == 1:
                core = "डेढ़ बजे"
            elif h12 == 2:
                core = "ढाई बजे"
            else:
                core = f"साढ़े {number_to_hindi(h12)} बजे"
        elif minute == 45:
            core = f"पौने {number_to_hindi(next_h12)} बजे"
        else:
            core = f"{number_to_hindi(h12)} बजकर {number_to_hindi(minute)} मिनट"
    else:
        core = (
            f"{number_to_hindi(h12)} बजकर {number_to_hindi(minute)} मिनट "
            f"{number_to_hindi(second)} सेकंड"
        )

    return f"{prefix} {core}".strip()


def expand_times(text: str) -> str:
    """Expand clock time expressions into idiomatic Hindi words."""

    def _repl(match: re.Match[str]) -> str:
        h = int(normalize_digits(match.group(1)))
        m = int(normalize_digits(match.group(2)))
        s = int(normalize_digits(match.group(3))) if match.group(3) is not None else None
        mer = match.group(4)
        formatted = format_hindi_time(h, m, s, mer)
        return formatted if formatted is not None else match.group(0)

    out = _TIME_RE.sub(_repl, text)
    # Collapse redundant trailing "baje" / "बजे" after a time expression already emitted "बजे"
    return re.sub(r"\bबजे\s+(?:baje|बजे)(?![A-Za-z0-9\u0900-\u097F])", "बजे", out, flags=re.IGNORECASE)


# --- Phone numbers & OTP / PIN digit grouping ---
_INTL_INDIAN_PHONE_RE = re.compile(
    r"(?<!\d)(\+91)[\s-]*([6-9]\d{4})[\s-]?(\d{5})(?!\d)"
)
_INDIAN_MOBILE_RE = re.compile(
    r"(?<!\d)([6-9]\d{4})[\s-]?(\d{5})(?!\d)"
)
_LANDLINE_RE = re.compile(
    r"(?<!\d)(0\d{2,4})[\s-]+(\d{6,8})(?!\d)"
)
_OTP_PIN_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"']))(OTP|PIN|ओटीपी|पिन|code|कोड)(\s*(?:is|है|:|-)?\s*)([0-9०-९](?:[\s-]?[0-9०-९]){3,7})(?=$|[\s,।?!.)\]\"'])",
    re.IGNORECASE,
)


def group_digits_with_pause(digits: str, pause_token: str = "<pause>") -> str:
    """Format a digit sequence with natural Hindi pause boundaries."""
    clean = "".join(ch for ch in normalize_digits(digits) if ch.isdigit())
    n = len(clean)
    if n == 10:
        return f"{digits_to_hindi(clean[:5])} {pause_token} {digits_to_hindi(clean[5:])}"
    if n >= 6:
        mid = n // 2
        return f"{digits_to_hindi(clean[:mid])} {pause_token} {digits_to_hindi(clean[mid:])}"
    if n == 5:
        return f"{digits_to_hindi(clean[:2])} {pause_token} {digits_to_hindi(clean[2:])}"
    return digits_to_hindi(clean)


def expand_phones_and_otps(text: str, pause_token: str = "<pause>") -> str:
    """Expand phone numbers and OTP/PIN codes into digit-by-digit groups with pauses."""

    def _repl_intl(match: re.Match[str]) -> str:
        return (
            f"प्लस नौ एक {pause_token} "
            f"{digits_to_hindi(match.group(2))} {pause_token} {digits_to_hindi(match.group(3))}"
        )

    def _repl_mobile(match: re.Match[str]) -> str:
        return f"{digits_to_hindi(match.group(1))} {pause_token} {digits_to_hindi(match.group(2))}"

    def _repl_landline(match: re.Match[str]) -> str:
        return f"{digits_to_hindi(match.group(1))} {pause_token} {digits_to_hindi(match.group(2))}"

    def _repl_otp(match: re.Match[str]) -> str:
        keyword = match.group(1)
        sep = match.group(2)
        grouped = group_digits_with_pause(match.group(3), pause_token=pause_token)
        if not sep or sep.strip() in {":", "-"}:
            sep = " "
        return f"{keyword}{sep}{grouped}"

    out = _INTL_INDIAN_PHONE_RE.sub(_repl_intl, text)
    out = _INDIAN_MOBILE_RE.sub(_repl_mobile, out)
    out = _LANDLINE_RE.sub(_repl_landline, out)
    out = _OTP_PIN_RE.sub(_repl_otp, out)
    return out


# --- Percentages, Scaled Numbers, Units, and Remaining Numbers ---
_PERCENT_RE = re.compile(r"(-?[0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?)\s*%")
_SCALED_NUMBER_RE = re.compile(
    r"([0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?)\s*"
    r"(hundred|thousand|lakhs?|lacs?|crores?|arab|kharab|सौ|हज़ार|हजार|लाख|करोड़|करोड|अरब|खरब)(?![A-Za-z0-9\u0900-\u097F])",
    re.IGNORECASE,
)
_UNIT_NUMBER_RE = re.compile(
    r"(-?[0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?)\s*"
    r"(km/h|kmph|kbps|mbps|mah|khz|km|cm|mm|kg|mg|gms?|ml|ltr|hrs?|mins?|secs?|gb|mb|kb|tb|hz|°c|°f|m|g|l)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_PLAIN_NUMBER_RE = re.compile(r"(?<![A-Za-z\d.])(-?[0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?)(?![A-Za-z\d.])")


def expand_percentages_and_units(text: str) -> str:
    """Expand percentages, scaled numbers, units, and standalone numbers."""

    def _repl_pct(match: re.Match[str]) -> str:
        return f"{decimal_to_hindi(match.group(1))} प्रतिशत"

    def _repl_scaled(match: re.Match[str]) -> str:
        scale_hi = _SCALE_WORD_MAP.get(match.group(2).lower(), match.group(2))
        return _scaled_fraction_to_hindi(match.group(1), scale_hi)

    def _repl_unit(match: re.Match[str]) -> str:
        unit_hi = _UNIT_MAP.get(match.group(2).lower(), match.group(2))
        return f"{decimal_to_hindi(match.group(1))} {unit_hi}"

    def _repl_plain(match: re.Match[str]) -> str:
        raw = normalize_digits(match.group(1)).replace(",", "")
        if len(raw.lstrip("-")) > 11 and "." not in raw:
            return digits_to_hindi(raw)
        return decimal_to_hindi(raw)

    out = _PERCENT_RE.sub(_repl_pct, text)
    out = _SCALED_NUMBER_RE.sub(_repl_scaled, out)
    out = _UNIT_NUMBER_RE.sub(_repl_unit, out)
    out = _PLAIN_NUMBER_RE.sub(_repl_plain, out)
    return out


def expand_all_numbers(text: str, *, pause_token: str = "<pause>") -> str:
    """Run full numeric/date/time/currency/phone expansion in safe precedence order."""
    if not text:
        return ""
    out = expand_currency(text)
    out = expand_dates(out)
    out = expand_times(out)
    out = expand_phones_and_otps(out, pause_token=pause_token)
    out = expand_percentages_and_units(out)
    return " ".join(out.split())
