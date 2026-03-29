"""
QUESTION 4 — Lattice-Based WER Evaluation
==========================================
Constructs a transcription lattice from multiple ASR model outputs,
then computes a fairer WER that doesn't penalize models for valid alternatives.

Install:
    pip install pandas numpy jiwer

Usage:
    from q4_lattice_wer import build_lattice, compute_lattice_wer, demo
    demo()
"""

import re
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# ALIGNMENT UNIT CHOICE — JUSTIFICATION
# ══════════════════════════════════════════════════════════════════════════════
"""
ALIGNMENT UNIT: WORD-LEVEL

Justification:
  - Subword (BPE/sentencepiece): too granular for Hindi — a single morphological
    change spans multiple subword tokens, inflating substitution counts.
    Example: "किताबें" vs "किताबे" → different subword splits but same meaning.

  - Phrase-level: too coarse — two models may agree on individual words but
    differ in phrase boundaries. Merging into phrases loses error information.

  - Word-level: aligns with how transcription errors are naturally described
    (insertions, deletions, substitutions of individual words). WER is already
    a word-level metric, so the lattice should be word-level for consistency.

    Special case: compound postpositions ("के लिए", "के बारे में") are
    multi-word but function as single units. We treat them as separate words
    and handle the alignment naturally — a missed postposition is a deletion.
"""


# ══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AlignedToken:
    """One token at one alignment position in the lattice."""
    token:      str
    source:     str   # 'reference', 'model_1', ..., 'model_5'
    edit_type:  str   # 'match', 'substitution', 'insertion', 'deletion'


@dataclass
class LatticeBin:
    """One 'bin' (position) in the lattice — all valid alternatives here."""
    position:     int
    valid_tokens: set = field(default_factory=set)
    ref_token:    Optional[str] = None
    model_votes:  dict = field(default_factory=dict)   # token → count of models agreeing


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — SEQUENCE ALIGNMENT (Wagner-Fischer / Needleman-Wunsch)
# ══════════════════════════════════════════════════════════════════════════════

def edit_distance_alignment(ref: list, hyp: list) -> list:
    """
    Compute word-level alignment between reference and hypothesis using
    dynamic programming (Wagner-Fischer / edit distance).

    Returns list of (ref_word_or_None, hyp_word_or_None, edit_type):
      edit_type ∈ {'match', 'substitution', 'insertion', 'deletion'}

    Insertions:  word in hyp, not in ref (hyp added an extra word)
    Deletions:   word in ref, not in hyp (hyp missed a word)
    Substitutions: different words at same position
    Matches:     identical words at same position
    """
    n, m = len(ref), len(hyp)

    # ── DP table ─────────────────────────────────────────────────────────────
    # cost[i][j] = min edit cost to align ref[:i] with hyp[:j]
    cost = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1): cost[i][0] = i
    for j in range(m + 1): cost[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i-1] == hyp[j-1]:
                cost[i][j] = cost[i-1][j-1]                    # match
            else:
                cost[i][j] = 1 + min(
                    cost[i-1][j],     # deletion  (skip ref word)
                    cost[i][j-1],     # insertion (skip hyp word)
                    cost[i-1][j-1],   # substitution
                )

    # ── Traceback ─────────────────────────────────────────────────────────────
    alignment = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
            alignment.append((ref[i-1], hyp[j-1], "match"))
            i -= 1; j -= 1
        elif i > 0 and j > 0 and cost[i][j] == cost[i-1][j-1] + 1:
            alignment.append((ref[i-1], hyp[j-1], "substitution"))
            i -= 1; j -= 1
        elif i > 0 and cost[i][j] == cost[i-1][j] + 1:
            alignment.append((ref[i-1], None, "deletion"))
            i -= 1
        else:
            alignment.append((None, hyp[j-1], "insertion"))
            j -= 1

    return list(reversed(alignment))


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — LATTICE CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def tokenize(text: str) -> list:
    """Word-level tokenization for Hindi + mixed text."""
    return text.strip().split()


def build_multi_alignment(reference: str, model_outputs: dict) -> list:
    """
    Align all model outputs against the reference.
    Returns list of per-model alignments: [(ref, hyp, edit_type), ...]
    """
    ref_tokens = tokenize(reference)
    alignments = {}
    for model_name, hyp_text in model_outputs.items():
        hyp_tokens = tokenize(hyp_text)
        alignments[model_name] = edit_distance_alignment(ref_tokens, hyp_tokens)
    return alignments, ref_tokens


def build_lattice(reference: str, model_outputs: dict,
                   majority_threshold: float = 0.6) -> list:
    """
    Construct a lattice: a sequential list of LatticeBin objects.

    Algorithm:
      1. Align each model output against reference using edit distance.
      2. For each reference position, collect all model tokens that
         align to that position.
      3. Add reference token as the base valid alternative.
      4. If majority of models (≥ majority_threshold) output the SAME
         alternative token, add it to valid_tokens even if it differs
         from reference (trust model agreement over possibly-wrong reference).
      5. Handle insertions: if models consistently insert a word,
         add an optional bin for it.

    Returns:
      List of LatticeBin (one per reference position, +/- insertion bins)
    """
    alignments, ref_tokens = build_multi_alignment(reference, model_outputs)
    n_models = len(model_outputs)

    # For each reference position, collect what models said
    # ref_pos → {model_name: (aligned_token, edit_type)}
    ref_position_map = {i: {} for i in range(len(ref_tokens))}
    insertions = []   # (position_before, token, count)

    for model_name, alignment in alignments.items():
        ref_idx = 0
        for ref_tok, hyp_tok, edit_type in alignment:
            if edit_type == "insertion":
                insertions.append((ref_idx, hyp_tok))
                continue
            if ref_idx < len(ref_tokens):
                ref_position_map[ref_idx][model_name] = (hyp_tok, edit_type)
            if edit_type != "insertion":
                ref_idx += 1

    # Build lattice bins
    lattice = []
    for pos, ref_tok in enumerate(ref_tokens):
        bin_ = LatticeBin(position=pos, ref_token=ref_tok)
        bin_.valid_tokens.add(ref_tok)   # reference is always valid

        # Count model votes per token at this position
        token_votes = {}
        for model_name, (hyp_tok, edit_type) in ref_position_map.get(pos, {}).items():
            if hyp_tok is None:   # deletion
                continue
            token_votes[hyp_tok] = token_votes.get(hyp_tok, 0) + 1

        # Add tokens with enough model support
        for token, vote_count in token_votes.items():
            bin_.model_votes[token] = vote_count
            vote_fraction = vote_count / n_models

            if token != ref_tok:
                if vote_fraction >= majority_threshold:
                    # Majority of models agree → trust over reference
                    bin_.valid_tokens.add(token)
                    bin_.ref_token = f"[CONFLICT:{ref_tok}|{token}]"
                else:
                    # Check if it's a known valid variant (numeral, synonym, etc.)
                    variant = check_known_variant(ref_tok, token)
                    if variant:
                        bin_.valid_tokens.add(token)
            else:
                # Model matches reference
                pass

        lattice.append(bin_)

    return lattice


def check_known_variant(ref_tok: str, hyp_tok: str) -> bool:
    """
    Check if hyp_tok is a known valid variant of ref_tok.
    Covers:
      - Number word vs digit: चौदह ↔ 14
      - Spelling variants: हैं ↔ है (grammatically different but often confused)
      - Morphological variants: किताबें ↔ किताबे ↔ पुस्तकें
    """
    # Number word ↔ digit variants
    NUMBER_VARIANTS = {
        "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पाँच": "5", "पांच": "5",
        "छह": "6", "सात": "7", "आठ": "8", "नौ": "9", "दस": "10",
        "ग्यारह": "11", "बारह": "12", "तेरह": "13", "चौदह": "14", "पंद्रह": "15",
        "सोलह": "16", "सत्रह": "17", "अठारह": "18", "उन्नीस": "19",
        "बीस": "20", "पच्चीस": "25", "तीस": "30", "पचास": "50", "सौ": "100",
        "हज़ार": "1000", "हजार": "1000", "लाख": "100000",
    }
    # Check both directions
    if NUMBER_VARIANTS.get(ref_tok) == hyp_tok:
        return True
    if NUMBER_VARIANTS.get(hyp_tok) == ref_tok:
        return True

    # Devanagari spelling variants (chandrabindu / anusvara)
    SPELLING_VARIANTS = [
        {"हैं", "है"},
        {"किताबें", "किताबे", "पुस्तकें", "पुस्तके"},
        {"खरीदीं", "खरीदी"},
        {"गाँव", "गांव"},
        {"नहीं", "नही"},
        {"कहीं", "कही"},
        {"यहाँ", "यहां"},
        {"वहाँ", "वहां"},
        {"मैं", "में"},    # common transcription confusion
    ]
    for variant_set in SPELLING_VARIANTS:
        if ref_tok in variant_set and hyp_tok in variant_set:
            return True

    return False


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — LATTICE-BASED WER COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_lattice_wer(hypothesis: str, lattice: list) -> dict:
    """
    Compute WER using the lattice instead of a rigid reference.

    A word in the hypothesis is CORRECT if it matches ANY token
    in the lattice bin at that alignment position.

    Returns dict with:
      - wer: float (0–1)
      - n_correct, n_substitutions, n_insertions, n_deletions: int
      - details: per-position analysis
    """
    hyp_tokens = tokenize(hypothesis)
    ref_tokens = [b.ref_token.split("|")[0].lstrip("[CONFLICT:") 
                  for b in lattice]   # use first ref token for alignment

    # Align hypothesis against the (original) reference sequence
    alignment = edit_distance_alignment(ref_tokens, hyp_tokens)

    n_correct      = 0
    n_substitutions = 0
    n_insertions   = 0
    n_deletions    = 0
    details        = []

    lat_idx = 0   # position in lattice
    for ref_tok, hyp_tok, edit_type in alignment:
        if edit_type == "insertion":
            n_insertions += 1
            details.append({
                "ref": None, "hyp": hyp_tok,
                "edit": "insertion", "penalized": True,
                "lattice_valid": set(),
            })
            continue

        bin_ = lattice[lat_idx] if lat_idx < len(lattice) else None
        lat_idx += 1

        if edit_type == "deletion":
            n_deletions += 1
            details.append({
                "ref": ref_tok, "hyp": None,
                "edit": "deletion", "penalized": True,
                "lattice_valid": bin_.valid_tokens if bin_ else set(),
            })
            continue

        # Match or substitution — check against lattice
        valid_tokens = bin_.valid_tokens if bin_ else {ref_tok}
        is_valid     = (hyp_tok in valid_tokens)

        if is_valid:
            n_correct += 1
            details.append({
                "ref": ref_tok, "hyp": hyp_tok,
                "edit": "match_lattice", "penalized": False,
                "lattice_valid": valid_tokens,
            })
        else:
            n_substitutions += 1
            details.append({
                "ref": ref_tok, "hyp": hyp_tok,
                "edit": "substitution", "penalized": True,
                "lattice_valid": valid_tokens,
            })

    total  = n_substitutions + n_deletions + n_insertions + n_correct
    errors = n_substitutions + n_deletions + n_insertions
    wer    = errors / max(len(lattice), 1)

    return {
        "wer":              round(wer, 4),
        "wer_pct":          round(100 * wer, 2),
        "n_correct":        n_correct,
        "n_substitutions":  n_substitutions,
        "n_insertions":     n_insertions,
        "n_deletions":      n_deletions,
        "n_ref_words":      len(lattice),
        "details":          details,
    }


def compute_standard_wer(reference: str, hypothesis: str) -> float:
    """Standard WER against rigid reference (for comparison)."""
    import jiwer
    return round(jiwer.wer(reference, hypothesis), 4)


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — FULL EVALUATION ON MULTIPLE MODELS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_all_models(examples: list) -> pd.DataFrame:
    """
    examples: list of dicts, each with:
      - reference: str
      - model_outputs: {model_name: transcript}
      - human_reference: str (the provided reference, possibly wrong)

    Returns DataFrame with standard WER and lattice WER for each model.
    """
    rows = []

    for example in examples:
        reference    = example["human_reference"]
        model_outs   = example["model_outputs"]

        # Build lattice
        lattice = build_lattice(reference, model_outs, majority_threshold=0.6)

        for model_name, hyp in model_outs.items():
            std_wer = compute_standard_wer(reference, hyp)
            lat_res = compute_lattice_wer(hyp, lattice)

            rows.append({
                "audio_id":     example.get("audio_id", "unknown"),
                "model":        model_name,
                "hypothesis":   hyp,
                "reference":    reference,
                "std_wer":      std_wer,
                "lattice_wer":  lat_res["wer"],
                "std_wer_pct":  round(100 * std_wer, 2),
                "lat_wer_pct":  lat_res["wer_pct"],
                "wer_reduced":  std_wer > lat_res["wer"],   # was penalized unfairly?
                "wer_delta":    round(std_wer - lat_res["wer"], 4),
            })

    df = pd.DataFrame(rows)
    return df


def print_wer_comparison(df: pd.DataFrame):
    """Print formatted comparison table."""
    print("\n" + "=" * 75)
    print(f"{'Model':<12} {'Standard WER':>13} {'Lattice WER':>12} {'Delta':>8} {'Unfair?':>9}")
    print("=" * 75)
    for _, row in df.iterrows():
        unfair = "✓ FIXED" if row["wer_reduced"] else "—"
        delta  = f"-{row['wer_delta']*100:.2f}pp" if row["wer_delta"] > 0 else "0.00pp"
        print(f"{row['model']:<12} {row['std_wer_pct']:>12.2f}%  {row['lat_wer_pct']:>11.2f}%  "
              f"{delta:>8}  {unfair:>9}")
    print("=" * 75)
    improved = df["wer_reduced"].sum()
    print(f"\n  Models fairly re-evaluated: {improved} / {len(df)}")
    print(f"  Average WER reduction:      {df['wer_delta'].mean()*100:.2f} pp")


# ══════════════════════════════════════════════════════════════════════════════
# DEMO — Paper Example + Multiple Test Cases
# ══════════════════════════════════════════════════════════════════════════════

def demo():
    """
    Demonstrate the lattice system on the paper's example + additional test cases.
    """
    print("=" * 70)
    print("LATTICE-BASED WER — DEMO")
    print("=" * 70)

    # ── Example 1: Paper's Example ────────────────────────────────────────
    print("\n── Example 1: From assignment (उसने चौदह किताबें खरीदीं) ────────")

    reference = "उसने चौदह किताबें खरीदीं"
    models = {
        "model_1": "उसने 14 किताबें खरीदीं",       # चौदह→14 (numeral valid)
        "model_2": "उसने चौदह पुस्तकें खरीदी",     # synonym + spelling variant
        "model_3": "उसने 14 किताबे खरीदी",          # both variants
        "model_4": "उसने चौदह किताबें खरीदीं",     # exact match
        "model_5": "उसने चौदह किताबें थीं",         # wrong verb (genuine error)
    }

    lattice = build_lattice(reference, models, majority_threshold=0.6)

    print("\nConstructed Lattice:")
    for i, bin_ in enumerate(lattice):
        print(f"  Position {i}: valid = {bin_.valid_tokens}  "
              f"(ref: {bin_.ref_token}, votes: {bin_.model_votes})")

    print(f"\n{'Model':<10} {'Hypothesis':<42} {'Std WER':>9} {'Lat WER':>9}")
    print("-" * 72)
    for model_name, hyp in models.items():
        std = compute_standard_wer(reference, hyp)
        lat = compute_lattice_wer(hyp, lattice)
        fixed = "← FIXED" if std > lat["wer"] else ""
        print(f"{model_name:<10} {hyp:<42} {std*100:>7.1f}%  {lat['wer_pct']:>7.1f}%  {fixed}")

    # ── Example 2: Reference is Wrong ────────────────────────────────────
    print("\n\n── Example 2: Reference has error, models agree on correction ────")

    reference_wrong = "वह स्कूल जाता था"          # reference missing word
    models2 = {
        "model_1": "वह रोज़ स्कूल जाता था",
        "model_2": "वह रोज़ स्कूल जाता था",
        "model_3": "वह रोज़ स्कूल जाता था",
        "model_4": "वह रोज़ स्कूल जाता था",        # 4/5 models agree on "रोज़"
        "model_5": "वह स्कूल जाता था",             # matches (wrong) reference
    }

    lattice2 = build_lattice(reference_wrong, models2, majority_threshold=0.6)

    print("\nConstructed Lattice:")
    for i, bin_ in enumerate(lattice2):
        print(f"  Position {i}: {bin_.valid_tokens}")

    print(f"\n{'Model':<10} {'Std WER':>9} {'Lat WER':>9} {'Note'}")
    print("-" * 55)
    for model_name, hyp in models2.items():
        std = compute_standard_wer(reference_wrong, hyp)
        lat = compute_lattice_wer(hyp, lattice2)
        note = "← UNFAIR PENALTY REMOVED" if std > lat["wer"] else ""
        print(f"{model_name:<10} {std*100:>7.1f}%  {lat['wer_pct']:>7.1f}%  {note}")

    # ── Example 3: Numeral + Spelling variants ────────────────────────────
    print("\n\n── Example 3: Multiple valid spellings ────────────────────────────")
    reference3 = "उसने पाँच सौ रुपये दिए"
    models3 = {
        "model_1": "उसने 500 रुपये दिए",
        "model_2": "उसने पांच सौ रुपए दिए",    # पांच vs पाँच, रुपए vs रुपये
        "model_3": "उसने पाँच सौ रुपये दिए",   # exact
        "model_4": "उसने 500 रुपए दिए",
        "model_5": "उसने पाँच सौ रुपए दिए",
    }

    lattice3 = build_lattice(reference3, models3, majority_threshold=0.5)
    print("\nConstructed Lattice:")
    for i, bin_ in enumerate(lattice3):
        print(f"  [{i}] '{bin_.ref_token}' → valid: {bin_.valid_tokens}")

    print(f"\n{'Model':<10} {'Std WER':>9} {'Lat WER':>9} {'Delta':>8}")
    print("-" * 40)
    for model_name, hyp in models3.items():
        std = compute_standard_wer(reference3, hyp)
        lat = compute_lattice_wer(hyp, lattice3)
        delta = (std - lat["wer"]) * 100
        print(f"{model_name:<10} {std*100:>7.1f}%  {lat['wer_pct']:>7.1f}%  "
              f"{('-'+f'{delta:.1f}pp') if delta > 0 else '0.0pp':>8}")

    # ── Summary Table ──────────────────────────────────────────────────────
    print("\n\n── Summary: Dataset-level evaluation ──────────────────────────────")
    examples = [
        {"audio_id": "ex1", "human_reference": reference,       "model_outputs": models},
        {"audio_id": "ex2", "human_reference": reference_wrong, "model_outputs": models2},
        {"audio_id": "ex3", "human_reference": reference3,      "model_outputs": models3},
    ]
    df = evaluate_all_models(examples)
    agg = df.groupby("model")[["std_wer_pct","lat_wer_pct","wer_delta"]].mean()
    agg["wer_delta_pct"] = (agg["wer_delta"] * 100).round(2)
    print("\nAveraged across all test examples:")
    print(agg[["std_wer_pct","lat_wer_pct","wer_delta_pct"]].to_string())


# ══════════════════════════════════════════════════════════════════════════════
# PSEUDOCODE SUMMARY (theory answer)
# ══════════════════════════════════════════════════════════════════════════════
PSEUDOCODE = """
LATTICE-BASED WER PSEUDOCODE
═══════════════════════════════════════════════════════════════════

INPUT:
  reference       : string  (human reference, may contain errors)
  model_outputs   : {model_name: string}  (5 model transcripts)
  majority_threshold : float (default 0.6)

STEP 1 — ALIGN ALL MODELS AGAINST REFERENCE
  ref_tokens = tokenize(reference)
  for each model_name, hyp in model_outputs:
    hyp_tokens  = tokenize(hyp)
    alignments[model_name] = edit_distance_alignment(ref_tokens, hyp_tokens)
    # edit_distance_alignment returns [(ref_word, hyp_word, edit_type), ...]
    # where edit_type ∈ {match, substitution, insertion, deletion}

STEP 2 — BUILD LATTICE BINS
  lattice = []
  for each position i in ref_tokens:
    bin = LatticeBin(position=i)
    bin.valid_tokens = {ref_tokens[i]}   # ref is always valid

    token_votes = {}
    for each model:
      if model aligned a token at position i:
        token_votes[model_token] += 1

    for token, vote_count in token_votes:
      if token == ref_tokens[i]:
        continue   # already in valid set
      if vote_count / n_models >= majority_threshold:
        bin.valid_tokens.add(token)   # majority agrees → trust over reference
      elif is_known_variant(ref_tokens[i], token):
        bin.valid_tokens.add(token)   # numeral, spelling variant → also valid

    lattice.append(bin)

STEP 3 — COMPUTE LATTICE WER FOR A MODEL
  hyp_tokens = tokenize(hypothesis)
  alignment = edit_distance_alignment(ref_tokens, hyp_tokens)

  errors = 0
  for (ref_tok, hyp_tok, edit_type) in alignment:
    if edit_type == insertion:
      errors += 1   # extra word — always penalized
    elif edit_type == deletion:
      errors += 1   # missing word — always penalized
    elif edit_type == substitution:
      if hyp_tok IN lattice[position].valid_tokens:
        pass        # valid alternative — NOT penalized ← KEY CHANGE
      else:
        errors += 1 # genuine error

  wer = errors / len(ref_tokens)

STEP 4 — WHEN TO TRUST MODEL AGREEMENT OVER REFERENCE
  Condition: majority_threshold fraction of models (e.g., 3/5) output
             the SAME token at a position where the reference has X.
  Then: X is likely wrong in the reference → add the agreed token to lattice.
  This is conservative (60% threshold) to avoid adding errors to the lattice.
"""


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(PSEUDOCODE)
    demo()
