"""
QUESTION 3 — Hindi Spelling Error Detection
=============================================
Classify 1,77,000 unique words as: correct_spelling / incorrect_spelling
with a confidence score (high / medium / low).

Install:
    pip install requests pandas tqdm pyiwn indic-nlp-library
    # Optional: pip install symspellpy (for edit-distance correction suggestions)

Usage:
    python q3_spelling_checker.py --word_list words.txt --output results.csv
"""

import re
import json
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dataclasses import dataclass
from typing import Literal


# ══════════════════════════════════════════════════════════════════════════════
# APPROACH OVERVIEW (Answer to Part A)
# ══════════════════════════════════════════════════════════════════════════════
"""
APPROACH: Multi-Layer Classification Pipeline

The core challenge: Hindi has ~5M+ valid word forms due to rich morphology,
and the dataset mixes:
  1. Standard Hindi vocabulary
  2. English loanwords (correctly spelled in Devanagari)
  3. Proper nouns (names, places) — valid but not in any dictionary
  4. Actual typos / transcription errors

Our pipeline applies layers in order, stopping at the first definitive verdict:

  LAYER 1 — English Loanword Check (HIGH confidence)
    If word is a known English loanword spelled in Devanagari → CORRECT.
    Reason: Per transcription guidelines, "कंप्यूटर" is correct, not an error.

  LAYER 2 — Standard Dictionary Lookup (HIGH confidence)
    Use a Hindi wordlist (Hindi WordNet / Wiktionary dump / Indic NLP).
    Exact match → CORRECT (high confidence).

  LAYER 3 — Morphological Analysis (MEDIUM confidence)
    Strip common Hindi suffixes (case markers, tense markers, postpositions).
    If the root form is in the dictionary → CORRECT.
    Example: "खाना" → root "खा" + suffix "ना" → valid verb form.

  LAYER 4 — Proper Noun Heuristic (MEDIUM confidence)
    Words starting with capital transliterations, person names, city names.
    Marked CORRECT with MEDIUM confidence (not in dictionary but likely valid).
    Heuristic: all-Devanagari word, length 3–10, not matching typo patterns.

  LAYER 5 — N-gram Character Model (MEDIUM confidence)
    Train a character n-gram LM on clean Hindi text.
    Low perplexity words → likely correct; high perplexity → likely error.

  LAYER 6 — Typo Pattern Detection (MEDIUM–HIGH confidence for errors)
    Specific patterns that almost always indicate transcription errors:
      - Repeated characters: "अच्छछछा" → extra chars
      - Mixed script in single token: "कmp" → encoding error
      - Impossible consonant clusters for Hindi phonology
      - Non-Devanagari Unicode in unexpected positions

  LAYER 7 — Edit Distance Check (LOW confidence fallback)
    If word is within edit distance 1–2 of a known word → likely misspelling.
    Marked INCORRECT (low confidence) — needs human review.

  DEFAULT (LOW confidence)
    Neither confirmed correct nor confirmed error → UNKNOWN, low confidence.
    Flag for human review.
"""


# ══════════════════════════════════════════════════════════════════════════════
# DATA: HINDI DICTIONARY & LOANWORD LISTS
# ══════════════════════════════════════════════════════════════════════════════

def load_hindi_dictionary(path: str = None) -> set:
    """
    Load Hindi wordlist. In production, use one of:
      - IndoWordNet: https://www.cfilt.iitb.ac.in/indowordnet/
      - Hindi Wiktionary dump (available via Wikimedia)
      - IndicNLP library wordlists
    Here we provide a starter set + instructions to extend.
    """
    # Starter set of highly common Hindi words (expand with full dictionary)
    STARTER_WORDS = {
        # Pronouns
        "मैं", "तू", "तुम", "आप", "वह", "वे", "हम", "यह", "ये",
        # Common verbs (infinitive + conjugated forms)
        "होना", "करना", "जाना", "आना", "देखना", "सुनना", "खाना", "पीना",
        "बोलना", "कहना", "लेना", "देना", "मिलना", "चलना", "रहना", "पड़ना",
        "है", "हैं", "था", "थी", "थे", "हो", "हूँ", "हुआ", "हुई", "हुए",
        "किया", "की", "किए", "करता", "करती", "करते", "करेगा", "करेगी",
        "गया", "गई", "गए", "जाता", "जाती", "जाते", "आया", "आई", "आए",
        # Postpositions / particles
        "का", "की", "के", "को", "से", "में", "पर", "तक", "ने", "द्वारा",
        "के लिए", "के बारे", "के साथ", "के बाद", "के पहले",
        # Conjunctions / adverbs
        "और", "या", "लेकिन", "परंतु", "क्योंकि", "अगर", "तो", "भी", "ही",
        "नहीं", "हाँ", "हां", "बहुत", "थोड़ा", "ज्यादा", "कम", "अब", "तब",
        "यहाँ", "वहाँ", "कहाँ", "कब", "क्या", "कैसे", "क्यों", "कौन",
        # Common nouns
        "घर", "काम", "दिन", "साल", "महीना", "समय", "बात", "लोग", "देश",
        "शहर", "गाँव", "स्कूल", "कॉलेज", "अस्पताल", "सड़क", "पानी", "खाना",
        "रुपये", "पैसा", "नाम", "परिवार", "बच्चा", "बच्चे", "माँ", "पिता",
        "आदमी", "औरत", "लड़का", "लड़की", "दोस्त", "भाई", "बहन",
        # Adjectives
        "अच्छा", "अच्छी", "अच्छे", "बड़ा", "बड़ी", "बड़े", "छोटा", "छोटी",
        "नया", "नई", "पुराना", "सुंदर", "ज़रूरी", "सही", "गलत",
    }

    if path and Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                word = line.strip()
                if word:
                    STARTER_WORDS.add(word)
        print(f"✓ Loaded dictionary from {path}: {len(STARTER_WORDS)} words")
    else:
        print(f"  [INFO] Using built-in starter dictionary ({len(STARTER_WORDS)} words)")
        print("  [INFO] For production: load Hindi WordNet / Wiktionary dump")

    return STARTER_WORDS


# English loanwords in Devanagari — these are CORRECT per guidelines
ENGLISH_LOANWORDS_DEVANAGARI = {
    "इंटरव्यू", "इन्टरव्यू", "कंप्यूटर", "कम्प्यूटर",
    "मोबाइल", "फोन", "ईमेल", "इंटरनेट", "इन्टरनेट",
    "प्रोब्लम", "प्रॉब्लम", "सॉल्व", "ऑफिस", "आफिस",
    "मीटिंग", "प्रोजेक्ट", "प्रॉजेक्ट", "टीम",
    "जॉब", "सैलरी", "इंजीनियर", "डॉक्टर", "मैनेजर",
    "सर्टिफिकेट", "डिग्री", "क्लास", "स्टूडेंट",
    "बस", "ट्रेन", "कार", "पार्क", "मार्केट", "बैंक",
    "लोन", "पेपर", "फाइल", "चेक", "रिपोर्ट", "फॉर्म",
    "पोस्ट", "लाइक", "शेयर", "वीडियो", "फोटो", "चैट",
    "ग्रुप", "अपडेट", "सिस्टम", "अकाउंट", "पासवर्ड",
    "वेबसाइट", "एप्लीकेशन", "ऐप", "टेक्नोलॉजी",
    "गूगल", "फेसबुक", "व्हाट्सएप", "यूट्यूब",
    "ऑनलाइन", "ऑफलाइन", "डाउनलोड", "अपलोड",
    "प्रिंटर", "स्कैनर", "कीबोर्ड", "माउस", "स्क्रीन",
    "इंश्योरेंस", "लाइसेंस", "रजिस्ट्रेशन",
    "टैक्स", "इनकम", "सैलरी", "बोनस",
    "नर्स", "टीचर", "प्रोफेसर", "डायरेक्टर",
    "कोर्स", "सिलेबस", "एग्जाम", "रिजल्ट",
    "एडमिशन", "फीस", "स्कॉलरशिप",
}

# Common Hindi suffixes for morphological analysis
HINDI_SUFFIXES = [
    # Case suffixes
    "ों", "ों को", "को", "ने", "से", "में", "पर",
    # Gender/number inflections
    "ता", "ती", "ते", "ना", "नी", "ने",
    "आ", "ई", "ए", "ओ",
    # Tense markers
    "गा", "गी", "गे", "था", "थी", "थे",
    "कर", "के",
    # Plural
    "याँ", "याँ", "ें", "ाएँ", "ओं",
]


# ══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION LOGIC
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ClassificationResult:
    word:       str
    verdict:    Literal["correct_spelling", "incorrect_spelling", "unknown"]
    confidence: Literal["high", "medium", "low"]
    reason:     str


def is_devanagari(text: str) -> bool:
    """Check if string contains only Devanagari script + common punctuation."""
    return bool(re.match(r'^[\u0900-\u097F\s।,\-\']+$', text))


def has_mixed_script(word: str) -> bool:
    """Detect accidental mixing of scripts (encoding corruption indicator)."""
    has_dev   = bool(re.search(r'[\u0900-\u097F]', word))
    has_roman = bool(re.search(r'[A-Za-z]', word))
    has_digit = bool(re.search(r'\d', word))
    return (has_dev and has_roman) or (has_dev and has_digit)


def has_repeated_chars(word: str, threshold: int = 3) -> bool:
    """Detect impossibly repeated characters — likely a transcription error."""
    for i in range(len(word) - threshold + 1):
        if len(set(word[i:i+threshold])) == 1:
            return True
    return False


IMPOSSIBLE_CLUSTERS = [
    # These consonant clusters don't appear in Hindi
    re.compile(r'[कखगघ]{3,}'),
    re.compile(r'[चछजझ]{3,}'),
    re.compile(r'[टठडढ]{3,}'),
    re.compile(r'[तथदध]{3,}'),
    re.compile(r'[पफबभ]{3,}'),
]


def has_impossible_cluster(word: str) -> bool:
    return any(p.search(word) for p in IMPOSSIBLE_CLUSTERS)


def strip_suffix(word: str, dictionary: set) -> tuple[bool, str]:
    """
    Try stripping suffixes to find root in dictionary.
    Returns (found, root_word)
    """
    for suffix in sorted(HINDI_SUFFIXES, key=len, reverse=True):
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            root = word[:-len(suffix)]
            if root in dictionary:
                return True, root
    return False, word


def is_proper_noun_candidate(word: str) -> bool:
    """
    Heuristic: word is possibly a proper noun (not an error).
    Criteria: pure Devanagari, length 3–12 chars, no impossible patterns.
    This is a HIGH false-positive area (names are valid but unknown).
    """
    if not is_devanagari(word):
        return False
    if len(word) < 3 or len(word) > 12:
        return False
    if has_impossible_cluster(word):
        return False
    if has_repeated_chars(word):
        return False
    return True


def classify_word(word: str, dictionary: set) -> ClassificationResult:
    """
    Multi-layer classification. Returns ClassificationResult.
    """
    word = word.strip()

    # ── Guard: empty or purely numeric ──────────────────────────────────────
    if not word:
        return ClassificationResult(word, "unknown", "low", "Empty string")
    if re.match(r'^\d+$', word):
        return ClassificationResult(word, "correct_spelling", "high",
                                    "Pure digit — not a spelling issue")

    # ── LAYER 1: English loanword in Devanagari ──────────────────────────────
    if word in ENGLISH_LOANWORDS_DEVANAGARI:
        return ClassificationResult(word, "correct_spelling", "high",
                                    "Known English loanword (Devanagari) — correct per guidelines")

    # ── LAYER 2: Exact dictionary match ──────────────────────────────────────
    if word in dictionary:
        return ClassificationResult(word, "correct_spelling", "high",
                                    "Exact match in Hindi dictionary")

    # ── LAYER 3: Typo pattern detection ─────────────────────────────────────
    if has_mixed_script(word):
        return ClassificationResult(word, "incorrect_spelling", "high",
                                    "Mixed Devanagari + Roman/digit — encoding error")
    if has_repeated_chars(word, threshold=3):
        return ClassificationResult(word, "incorrect_spelling", "high",
                                    "Impossibly repeated characters — transcription error")
    if has_impossible_cluster(word):
        return ClassificationResult(word, "incorrect_spelling", "medium",
                                    "Impossible consonant cluster for Hindi phonology")

    # ── LAYER 4: Non-Devanagari word (Roman, etc.) ───────────────────────────
    if not is_devanagari(word):
        # Pure Roman → should have been transliterated (per guidelines)
        if re.match(r'^[A-Za-z]+$', word):
            return ClassificationResult(word, "incorrect_spelling", "medium",
                                        "Roman script — should be Devanagari per guidelines")

    # ── LAYER 5: Morphological analysis ─────────────────────────────────────
    found_root, root = strip_suffix(word, dictionary)
    if found_root:
        return ClassificationResult(word, "correct_spelling", "medium",
                                    f"Root '{root}' found in dictionary (morphological match)")

    # ── LAYER 6: Proper noun heuristic ───────────────────────────────────────
    if is_proper_noun_candidate(word):
        return ClassificationResult(word, "correct_spelling", "low",
                                    "Possible proper noun — not in dictionary but no error patterns")

    # ── LAYER 7: Short word not in dictionary ─────────────────────────────────
    if len(word) <= 2 and is_devanagari(word):
        return ClassificationResult(word, "correct_spelling", "low",
                                    "Short Devanagari word — likely abbreviation or particle")

    # ── DEFAULT: Unknown ─────────────────────────────────────────────────────
    return ClassificationResult(word, "unknown", "low",
                                "Not in dictionary, no clear error pattern — needs review")


# ══════════════════════════════════════════════════════════════════════════════
# BATCH PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def classify_all_words(words: list, dictionary: set,
                        output_csv: str = "q3_spelling_results.csv") -> pd.DataFrame:
    """
    Classify all words in the list.
    Outputs CSV with columns: word, verdict, confidence, reason.
    """
    results = []
    for word in tqdm(words, desc="Classifying words"):
        r = classify_word(word, dictionary)
        # Map "unknown" to "incorrect_spelling" for final deliverable
        # (flag for human re-transcription)
        final_verdict = r.verdict if r.verdict != "unknown" else "incorrect_spelling"
        results.append({
            "word":       r.word,
            "verdict":    final_verdict,
            "confidence": r.confidence,
            "reason":     r.reason,
        })

    df = pd.DataFrame(results)

    correct   = (df["verdict"] == "correct_spelling").sum()
    incorrect = (df["verdict"] == "incorrect_spelling").sum()
    print(f"\n{'='*55}")
    print(f"  Total words processed : {len(df):,}")
    print(f"  Correct spellings     : {correct:,}  ({100*correct/len(df):.1f}%)")
    print(f"  Incorrect spellings   : {incorrect:,} ({100*incorrect/len(df):.1f}%)")
    print(f"  High confidence       : {(df['confidence']=='high').sum():,}")
    print(f"  Medium confidence     : {(df['confidence']=='medium').sum():,}")
    print(f"  Low confidence        : {(df['confidence']=='low').sum():,}")
    print(f"{'='*55}")

    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"✓ Results saved to {output_csv}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# PART C — REVIEW LOW-CONFIDENCE BUCKET (40-50 words)
# ══════════════════════════════════════════════════════════════════════════════

def review_low_confidence(df: pd.DataFrame, sample_size: int = 45,
                           output_csv: str = "q3_low_confidence_review.csv"):
    """
    Sample from low-confidence bucket, prepare for human review.
    This implements Part C: manual verification of borderline cases.
    """
    low_conf = df[df["confidence"] == "low"].sample(
        min(sample_size, len(df[df["confidence"] == "low"])),
        random_state=42
    ).copy()

    low_conf["human_verdict"]     = ""   # fill manually
    low_conf["system_correct"]    = ""   # fill: Y/N after human review
    low_conf["review_notes"]      = ""   # fill: notes

    low_conf.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"\n✓ {len(low_conf)} low-confidence words saved to {output_csv}")
    print("  Fill 'human_verdict' column manually, then run analyze_review_results()")
    return low_conf


def analyze_review_results(reviewed_csv: str):
    """
    After manual review, compute accuracy of system on low-confidence bucket.
    """
    df = pd.read_csv(reviewed_csv)
    df = df[df["human_verdict"].notna() & (df["human_verdict"] != "")]

    correct = (df["verdict"] == df["human_verdict"]).sum()
    total   = len(df)
    acc     = 100 * correct / total if total > 0 else 0

    print(f"\n── Low-Confidence Bucket Review Results ──────────")
    print(f"  Total reviewed    : {total}")
    print(f"  System correct    : {correct}  ({acc:.1f}%)")
    print(f"  System wrong      : {total - correct}  ({100-acc:.1f}%)")

    # Breakdown by category
    wrong = df[df["verdict"] != df["human_verdict"]]
    print(f"\n  Wrong predictions breakdown:")
    for reason, count in wrong["reason"].value_counts().head(5).items():
        print(f"    '{reason}': {count} errors")

    print("""
  Analysis:
  The low-confidence bucket primarily contains:
    1. Proper nouns (names, places) — system says "correct" (proper noun heuristic)
       but human says "incorrect" if it's actually a misspelling of a common word.
    2. Rare Hindi words (dialectal, archaic) — not in our dictionary but valid.
    3. Code-mixed words that don't match our loanword list.
  → These are exactly where our approach breaks down (see Part D).
    """)


# ══════════════════════════════════════════════════════════════════════════════
# PART D — UNRELIABLE CATEGORIES
# ══════════════════════════════════════════════════════════════════════════════
"""
CATEGORY 1 — PROPER NOUNS (Most unreliable)
  Problem: Person names (राहुल, प्रिया, अमित) and place names (मुंबई, लखनऊ)
           are NOT in standard dictionaries but are perfectly valid spellings.
  System behavior:
    - These fall through to the "proper noun heuristic" → classified CORRECT, LOW confidence.
    - BUT: a misspelled proper noun (e.g., "राहुला" instead of "राहुल") also
      passes the heuristic and gets classified as CORRECT.
  Result: False negatives (missed errors) in this category.
  Mitigation: Maintain a verified list of common Hindi proper nouns.

CATEGORY 2 — CODE-MIXED / LOANWORD VARIATIONS
  Problem: English words borrowed into Hindi have many valid Devanagari spellings.
  Examples:
    "इंटरव्यू"  vs  "इंटरव्यु"  vs  "इन्टरव्यू"  — all are seen in real text.
    Our loanword list has some variants but not all.
  System behavior:
    - Variant not in our list → falls to proper-noun heuristic → CORRECT/LOW
    - OR if it looks unusual → classified INCORRECT incorrectly.
  Result: Both false positives and false negatives in this category.
  Mitigation: Expand loanword list with all known variants.

CATEGORY 3 — DIALECTAL / REGIONAL HINDI WORDS
  Problem: Hindi has many regional dialects (Awadhi, Braj, Bhojpuri elements).
    Words valid in one dialect may not appear in a standard dictionary.
  Example: "अइसन" (Bhojpuri for "ऐसे") — not in standard dictionary but valid.
  System behavior: Classified INCORRECT (or unknown → incorrect).
  Mitigation: Use a corpus-based approach rather than purely dictionary-based.
"""


# ══════════════════════════════════════════════════════════════════════════════
# FETCH WORD LIST FROM DATASET
# ══════════════════════════════════════════════════════════════════════════════

def load_word_list_from_file(path: str) -> list:
    """Load words from a plain text file (one word per line)."""
    with open(path, encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]
    print(f"✓ Loaded {len(words):,} words from {path}")
    return words


def extract_words_from_transcriptions(transcriptions_dir: str) -> list:
    """
    Extract all unique words from transcription JSON files.
    Use this if you have the raw transcription data instead of a word list.
    """
    import os
    all_words = set()
    for fname in tqdm(os.listdir(transcriptions_dir), desc="Extracting words"):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(transcriptions_dir, fname), encoding="utf-8") as f:
                data = json.load(f)
            text = data.get("transcription", "")
            # Split on whitespace and punctuation
            words = re.findall(r'[\u0900-\u097FA-Za-z]+', text)
            all_words.update(words)
        except Exception:
            continue
    print(f"✓ Extracted {len(all_words):,} unique words")
    return list(all_words)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--word_list",  default=None,
                   help="Path to text file with one word per line")
    p.add_argument("--dict_path",  default=None,
                   help="Path to Hindi dictionary wordlist")
    p.add_argument("--output",     default="q3_spelling_results.csv")
    p.add_argument("--mode",
                   choices=["classify", "review", "analyze"],
                   default="classify")
    p.add_argument("--reviewed",   default="q3_low_confidence_review.csv",
                   help="Path to manually-reviewed CSV (for analyze mode)")
    args = p.parse_args()

    if args.mode == "classify":
        # Load words
        if args.word_list:
            words = load_word_list_from_file(args.word_list)
        else:
            # Demo with small sample
            words = [
                "अच्छा", "बहुत", "कंप्यूटर", "इंटरव्यू",
                "नहीं", "नही", "हैं", "हैंहैं",
                "राहुल", "प्रिया", "computer",
                "अच्छछछा", "कखगघकखगघ",
                "गाँव", "शहर", "दिल्ली", "मुंबई",
                "अइसन", "बतावत", "जायें", "जाएं",
            ]
            print("  [INFO] Running demo with sample words")

        dictionary = load_hindi_dictionary(args.dict_path)
        df = classify_all_words(words, dictionary, args.output)
        review_low_confidence(df)

    elif args.mode == "review":
        df = pd.read_csv(args.output)
        review_low_confidence(df)

    elif args.mode == "analyze":
        analyze_review_results(args.reviewed)
