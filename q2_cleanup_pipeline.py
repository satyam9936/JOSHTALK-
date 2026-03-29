"""
QUESTION 2 — ASR Cleanup Pipeline
==================================
Two operations on raw Whisper ASR output:
  a) Number Normalization  — Hindi number words → digits
  b) English Word Detection — tag English words in Hindi transcript

Install:
    pip install indic-transliteration requests pandas

Usage:
    from q2_cleanup_pipeline import cleanup_pipeline
    result = cleanup_pipeline("मुझे पाँच सौ रुपये चाहिए")
    print(result)
"""

import re
import json
from dataclasses import dataclass, field
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# PART A — NUMBER NORMALIZATION
# ══════════════════════════════════════════════════════════════════════════════

# ── Core number word tables ────────────────────────────────────────────────

ONES = {
    "शून्य": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4,
    "पाँच": 5, "पांच": 5, "छह": 6, "छः": 6,
    "सात": 7, "आठ": 8, "नौ": 9,
}

TEENS = {
    "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13,
    "चौदह": 14, "पंद्रह": 15, "सोलह": 16, "सत्रह": 17,
    "अठारह": 18, "उन्नीस": 19,
}

TENS = {
    "बीस": 20, "तीस": 30, "चालीस": 40, "पचास": 50,
    "साठ": 60, "सत्तर": 70, "अस्सी": 80, "नब्बे": 90,
}

# Compound tens (21–99 that have unique forms in Hindi)
COMPOUND_TENS = {
    "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24, "पच्चीस": 25,
    "छब्बीस": 26, "सत्ताईस": 27, "अट्ठाईस": 28, "उनतीस": 29,
    "इकतीस": 31, "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34, "पैंतीस": 35,
    "छत्तीस": 36, "सैंतीस": 37, "अड़तीस": 38, "उनतालीस": 39,
    "इकतालीस": 41, "बयालीस": 42, "तैंतालीस": 43, "चौवालीस": 44,
    "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47, "अड़तालीस": 48,
    "उनचास": 49, "इक्यावन": 51, "बावन": 52, "तिरपन": 53, "चौवन": 54,
    "पचपन": 55, "छप्पन": 56, "सत्तावन": 57, "अट्ठावन": 58, "उनसठ": 59,
    "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "चौसठ": 64, "पैंसठ": 65,
    "छियासठ": 66, "सड़सठ": 67, "अड़सठ": 68, "उनहत्तर": 69,
    "इकहत्तर": 71, "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74,
    "पचहत्तर": 75, "छिहत्तर": 76, "सतहत्तर": 77, "अठहत्तर": 78,
    "उन्यासी": 79, "इक्यासी": 81, "बयासी": 82, "तिरासी": 83,
    "चौरासी": 84, "पचासी": 85, "छियासी": 86, "सत्तासी": 87,
    "अट्ठासी": 88, "नवासी": 89, "इक्यानवे": 91, "बानवे": 92,
    "तिरानवे": 93, "चौरानवे": 94, "पचानवे": 95, "छियानवे": 96,
    "सत्तानवे": 97, "अट्ठानवे": 98, "निन्यानवे": 99,
}

MULTIPLIERS = {
    "सौ":     100,
    "हज़ार":   1_000,
    "हजार":   1_000,
    "लाख":    100_000,
    "करोड़":  10_000_000,
    "करोड":  10_000_000,
    "अरब":    1_000_000_000,
}

# All number word lookup (fastest lookup: O(1))
ALL_NUMBER_WORDS = {}
ALL_NUMBER_WORDS.update(ONES)
ALL_NUMBER_WORDS.update(TEENS)
ALL_NUMBER_WORDS.update(TENS)
ALL_NUMBER_WORDS.update(COMPOUND_TENS)
ALL_NUMBER_WORDS.update(MULTIPLIERS)


# ── Idiom / phrase safeguards ──────────────────────────────────────────────
# These are patterns where number words should NOT be converted.
IDIOM_PATTERNS = [
    # "दो-चार" type paired idioms meaning "a few"
    re.compile(r"(दो|तीन|चार|पाँच|पांच)[\s-]+(दो|तीन|चार|पाँच|पांच)\s+(बातें?|लोग|दिन|साल|महीने?|काम|चीज़ें?)"),
    # "एक दिन / एक बार" — temporal/count expressions that are idiomatic
    re.compile(r"एक\s+(दिन|बार|तरफ|पल|पल्लू|जगह)"),
    # "चार चाँद" — figurative
    re.compile(r"चार\s+चाँद"),
    # "दो टूक" — plain-speaking idiom
    re.compile(r"दो\s+टूक"),
]


def is_in_idiom(text: str, start: int, end: int) -> bool:
    """Check if the span [start:end] is part of a known idiom."""
    context = text[max(0, start - 5): min(len(text), end + 30)]
    return any(p.search(context) for p in IDIOM_PATTERNS)


# ── Tokenize Hindi text ────────────────────────────────────────────────────

def tokenize_hindi(text: str) -> list:
    """Split text into tokens, preserving whitespace and punctuation positions."""
    return re.findall(r'\S+|\s+', text)


# ── Core number parsing ────────────────────────────────────────────────────

def parse_number_sequence(tokens: list, start: int) -> tuple[Optional[int], int]:
    """
    Greedy parse a Hindi number expression starting at tokens[start].
    Returns (numeric_value, end_index+1) or (None, start) if not a number.

    Handles patterns like:
      तीन सौ चौवन  → 354
      एक हज़ार पाँच सौ → 1500
      पच्चीस → 25
    """
    pos = start
    n   = len(tokens)

    def cur():
        return tokens[pos].strip() if pos < n else None

    value  = 0
    found  = False

    # Single unique word (teens, compound-tens, ones)
    word = cur()
    if word in ALL_NUMBER_WORDS and word not in MULTIPLIERS:
        value = ALL_NUMBER_WORDS[word]
        pos  += 1
        found = True
    elif word in MULTIPLIERS:
        # e.g. "सौ" alone = 100 only if no preceding number
        value = MULTIPLIERS[word]
        pos  += 1
        found = True

    # Handle multipliers after a base number: e.g. "तीन सौ"
    while pos < n:
        next_word = tokens[pos].strip() if pos < n else None
        if next_word in MULTIPLIERS:
            mult  = MULTIPLIERS[next_word]
            value = (value if found else 1) * mult
            pos  += 1
            found = True
            # After a multiplier, check for additive part: "तीन सौ चौवन"
            if pos < n:
                additive_word = tokens[pos].strip()
                if additive_word in ALL_NUMBER_WORDS and additive_word not in MULTIPLIERS:
                    value += ALL_NUMBER_WORDS[additive_word]
                    pos   += 1
        else:
            break

    if found:
        return value, pos
    return None, start


def normalize_numbers(text: str) -> tuple[str, list]:
    """
    Replace Hindi number words with digits.
    Returns (normalized_text, list_of_changes).
    Skips spans that are part of idioms.
    """
    tokens   = tokenize_hindi(text)
    result   = list(tokens)
    changes  = []
    i        = 0
    skip_set = set()  # indices of tokens already consumed

    while i < len(tokens):
        token = tokens[i].strip()
        if not token or token in skip_set:
            i += 1
            continue

        if token in ALL_NUMBER_WORDS:
            # Check idiom guard using character offset
            char_offset = len("".join(tokens[:i]))
            if is_in_idiom(text, char_offset, char_offset + len(token)):
                i += 1
                continue

            value, end_i = parse_number_sequence(tokens, i)
            if value is not None:
                # Collect original words
                orig_words = "".join(tokens[i:end_i]).strip()
                digit_str  = str(value)

                changes.append({
                    "original":  orig_words,
                    "converted": digit_str,
                    "token_idx": i,
                })

                # Replace first token, blank out the rest
                result[i] = digit_str
                for j in range(i + 1, end_i):
                    result[j] = ""
                    skip_set.add(j)
                i = end_i
                continue
        i += 1

    normalized = "".join(result)
    return normalized, changes


# ── Example demonstration ──────────────────────────────────────────────────

EXAMPLE_INPUTS = [
    # (text, expected_note)
    ("मुझे पाँच सौ रुपये चाहिए",       "500 → straightforward"),
    ("वहाँ तीन सौ चौवन लोग थे",        "354 → compound number"),
    ("एक हज़ार रुपये का नोट",          "1000 → simple compound"),
    ("पच्चीस बच्चे स्कूल गए",          "25 → unique compound word"),
    ("उसने बीस लाख का घर खरीदा",      "2000000 → large number"),
    # Edge cases
    ("दो-चार बातें करनी हैं",           "IDIOM — should stay as-is"),
    ("एक दिन सब ठीक हो जाएगा",        "IDIOM — temporal, keep"),
    ("चार चाँद लगा दिए",              "IDIOM — figurative"),
]


def demo_number_normalization():
    print("\n" + "=" * 65)
    print("NUMBER NORMALIZATION — Before / After Examples")
    print("=" * 65)
    for text, note in EXAMPLE_INPUTS:
        normalized, changes = normalize_numbers(text)
        status = "✓ CONVERTED" if changes else "— KEPT (idiom/guard)"
        print(f"\nInput   : {text}")
        print(f"Output  : {normalized}")
        print(f"Note    : {note}  [{status}]")
        if changes:
            for c in changes:
                print(f"  Change: '{c['original']}' → '{c['converted']}'")


# ══════════════════════════════════════════════════════════════════════════════
# PART B — ENGLISH WORD DETECTION
# ══════════════════════════════════════════════════════════════════════════════

# ── Known English loanwords transliterated into Devanagari ────────────────
# Per transcription guidelines: English words spoken in conversation
# should appear in Devanagari → count as CORRECT, but still tag them
# so downstream systems know they're loanwords.

ENGLISH_LOANWORDS_DEVANAGARI = {
    # Technology
    "इंटरव्यू", "इन्टरव्यू",
    "कंप्यूटर", "कम्प्यूटर",
    "मोबाइल", "फोन", "ईमेल",
    "इंटरनेट", "इन्टरनेट",
    "प्रोब्लम", "प्रॉब्लम",
    "सॉल्व",
    "ऑफिस", "आफिस",
    "मीटिंग", "मीटींग",
    "प्रोजेक्ट", "प्रॉजेक्ट",
    "टीम", "टीम्",
    # Jobs / Society
    "जॉब", "जाब",
    "सैलरी", "तनख्वाह",
    "इंजीनियर", "इन्जीनियर",
    "डॉक्टर", "मैनेजर",
    "सर्टिफिकेट", "डिग्री",
    "कॉलेज", "स्कूल",
    "क्लास", "क्लाआस",
    "स्टूडेंट", "स्टुडेंट",
    # Common loanwords
    "बस", "ट्रेन", "कार",
    "पार्क", "मार्केट",
    "प्लान", "टाइम",
    "रिपोर्ट", "फॉर्म",
    "चेक", "बैंक",
    "लोन", "ब्याज",
    "पेपर", "फाइल",
    # Social media / modern
    "पोस्ट", "लाइक", "शेयर",
    "वीडियो", "फोटो",
    "चैट", "ग्रुप",
    "अपडेट", "सिस्टम",
    "अकाउंट",
}

# ── Detect Roman-script tokens ─────────────────────────────────────────────

ROMAN_PATTERN = re.compile(r'^[A-Za-z][A-Za-z\'\-]*$')


def is_roman_english(word: str) -> bool:
    """True if the word is written in Roman/Latin script."""
    return bool(ROMAN_PATTERN.match(word))


def is_devanagari_loanword(word: str) -> bool:
    """True if the word is a known English loanword written in Devanagari."""
    return word in ENGLISH_LOANWORDS_DEVANAGARI


# ── Hindi dictionary check ─────────────────────────────────────────────────
# Ideally load a proper wordlist. Here we use a minimal set as demonstration.
# In production: use pyiwn (IndoWordNet), or a scraped Hindi dictionary.

HINDI_COMMON_WORDS = {
    "मैं", "तुम", "वह", "हम", "आप", "यह", "वो",
    "है", "हैं", "था", "थे", "होना", "करना",
    "और", "लेकिन", "क्योंकि", "अगर", "तो", "भी", "ही",
    "का", "की", "के", "को", "से", "में", "पर", "पे",
    "नहीं", "नही", "हाँ", "हां",
    "अच्छा", "बड़ा", "छोटा", "नया", "पुराना",
    "घर", "स्कूल", "काम", "लोग", "दिन", "साल",
    "कहना", "जाना", "आना", "देखना", "सुनना",
    "बहुत", "थोड़ा", "ज्यादा", "कम",
    "यहाँ", "वहाँ", "कहाँ", "कब", "क्या", "कैसे", "क्यों",
    "मुझे", "उसे", "हमें", "उन्हें",
    "मेरा", "तेरा", "उसका", "हमारा",
    "बात", "बातें", "पैसा", "रुपये",
    "अब", "तब", "फिर", "पहले", "बाद",
    "सब", "कुछ", "कोई", "कभी",
}


def is_hindi_word(word: str) -> bool:
    """Check if word is clearly Hindi (not English loanword)."""
    # If it's in our common Hindi vocabulary → Hindi
    if word in HINDI_COMMON_WORDS:
        return True
    # If it contains only Devanagari characters and is not a known loanword
    devanagari_only = re.match(r'^[\u0900-\u097F\u0964\u0965]+$', word)
    if devanagari_only and word not in ENGLISH_LOANWORDS_DEVANAGARI:
        return True
    return False


def detect_english_words(text: str) -> tuple[str, list]:
    """
    Identify English words in a Hindi transcript and wrap them in [EN]...[/EN] tags.

    Detection logic (in priority order):
      1. Roman-script token           → definitely English
      2. Known Devanagari loanword    → English (per transcription guidelines)
      3. Devanagari word not in dict  → possible English, flag if looks borrowed
           (heuristic: starts with ऑ/आ/ई + is short + ends in common English endings)

    Returns:
      tagged_text: text with [EN]word[/EN] around detected English words
      detected:    list of detected English words with their detection reason
    """
    tokens   = re.split(r'(\s+|[।,.?!\-])', text)
    result   = []
    detected = []

    for token in tokens:
        word = token.strip()
        if not word:
            result.append(token)
            continue

        if is_roman_english(word):
            result.append(f"[EN]{token}[/EN]")
            detected.append({"word": word, "reason": "Roman script"})

        elif is_devanagari_loanword(word):
            result.append(f"[EN]{token}[/EN]")
            detected.append({"word": word, "reason": "Known Devanagari loanword"})

        elif not is_hindi_word(word) and looks_like_english_loanword(word):
            result.append(f"[EN]{token}[/EN]")
            detected.append({"word": word, "reason": "Heuristic: likely loanword"})

        else:
            result.append(token)

    return "".join(result), detected


# ── Loanword heuristic ─────────────────────────────────────────────────────

LOANWORD_STARTERS = {"ऑ", "आ"}       # ऑ is almost always English origin
LOANWORD_SUFFIXES = ["िंग", "शन", "टी", "नल"]  # -ing, -tion, -ty, -nal


def looks_like_english_loanword(word: str) -> bool:
    """
    Simple heuristics for Devanagari words that are probably English:
      - Starts with ऑ (almost uniquely English loans in Hindi)
      - Ends with transliterated English suffixes (-ing → िंग, -tion → शन)
      - Short word (≤ 3 chars) not in Hindi common vocab
    """
    if any(word.startswith(s) for s in LOANWORD_STARTERS):
        return True
    if any(word.endswith(suf) for suf in LOANWORD_SUFFIXES):
        return True
    return False


# ── Examples ──────────────────────────────────────────────────────────────

DETECTION_EXAMPLES = [
    "मेरा इंटरव्यू बहुत अच्छा गया और मुझे जॉब मिल गई",
    "यह problem solve नहीं हो रहा है",
    "कंप्यूटर पर काम करना है",
    "मेरा interview कल है",
    "हम meeting में बात करेंगे",
    "उसका account बंद हो गया",
]


def demo_english_detection():
    print("\n" + "=" * 65)
    print("ENGLISH WORD DETECTION — Examples")
    print("=" * 65)
    for text in DETECTION_EXAMPLES:
        tagged, detected = detect_english_words(text)
        print(f"\nInput  : {text}")
        print(f"Tagged : {tagged}")
        if detected:
            for d in detected:
                print(f"  [{d['reason']}] → {d['word']}")


# ══════════════════════════════════════════════════════════════════════════════
# COMBINED PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CleanupResult:
    original:       str
    after_numbers:  str
    after_english:  str
    number_changes: list = field(default_factory=list)
    english_tags:   list = field(default_factory=list)


def cleanup_pipeline(raw_asr_text: str) -> CleanupResult:
    """
    Full cleanup pipeline:
      Step 1: Number normalization
      Step 2: English word detection (on number-normalized text)
    """
    # Step 1
    after_numbers, number_changes = normalize_numbers(raw_asr_text)

    # Step 2
    after_english, english_tags = detect_english_words(after_numbers)

    return CleanupResult(
        original       = raw_asr_text,
        after_numbers  = after_numbers,
        after_english  = after_english,
        number_changes = number_changes,
        english_tags   = english_tags,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PROCESS ACTUAL DATASET (use after Q1 data download)
# ══════════════════════════════════════════════════════════════════════════════

def process_dataset_asr_outputs(transcriptions_dir: str,
                                  output_path: str = "q2_pipeline_results.json"):
    """
    Run cleanup pipeline on all raw ASR transcripts in a directory.
    Each file is a JSON with keys: recording_id, raw_asr, reference
    """
    import os
    results = []
    for fname in os.listdir(transcriptions_dir):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(transcriptions_dir, fname)) as f:
            data = json.load(f)

        raw_asr   = data.get("raw_asr", "")
        reference = data.get("reference", "")

        cr = cleanup_pipeline(raw_asr)

        results.append({
            "recording_id":  data.get("recording_id", fname),
            "reference":     reference,
            "raw_asr":       raw_asr,
            "after_numbers": cr.after_numbers,
            "after_english": cr.after_english,
            "num_changes":   cr.number_changes,
            "en_tags":       cr.english_tags,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"✓ Processed {len(results)} transcripts → {output_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    demo_number_normalization()
    demo_english_detection()

    # Example with a combined input
    print("\n" + "=" * 65)
    print("FULL PIPELINE — Combined Example")
    print("=" * 65)
    test = "मुझे पाँच सौ रुपये चाहिए थे और मेरा interview कल है"
    result = cleanup_pipeline(test)
    print(f"Original      : {result.original}")
    print(f"After numbers : {result.after_numbers}")
    print(f"After English : {result.after_english}")
    print(f"Num changes   : {result.number_changes}")
    print(f"EN tags       : {result.english_tags}")
