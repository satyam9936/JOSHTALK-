# Josh Talks — AI Researcher Intern (Speech & Audio) — Complete Solutions

## Files
- `q1_whisper_finetune.py`  → Whisper fine-tuning + FLEURS eval + error analysis
- `q2_cleanup_pipeline.py`  → Number normalization + English word detection
- `q3_spelling_checker.py`  → Hindi spelling error classification
- `q4_lattice_wer.py`       → Lattice-based WER evaluation

---

## Setup
```bash
pip install torch torchaudio transformers datasets jiwer evaluate
pip install librosa soundfile accelerate pandas numpy tqdm requests
```
GPU recommended for Q1 (Google Colab T4 is enough).

---

## Q1 — Whisper Fine-tuning
```bash
python q1_whisper_finetune.py --mode preprocess --index_json records.json
python q1_whisper_finetune.py --mode train
python q1_whisper_finetune.py --mode evaluate
python q1_whisper_finetune.py --mode error_analysis
```
**Preprocessing**: resample→16kHz, trim silence, filter 0.5–30s, normalize text
**Training**: 5000 steps, lr=1e-5, fp16, batch=32
**Error Taxonomy**: Matra errors / Code-switching / Numerals / Proper nouns / Phoneme confusion
**Implemented Fix**: Rule-based matra normalizer (हे→है, नही→नहीं, etc.)

---

## Q2 — Cleanup Pipeline
```bash
python q2_cleanup_pipeline.py   # runs demo
```
```python
from q2_cleanup_pipeline import cleanup_pipeline
r = cleanup_pipeline("मुझे पाँच सौ रुपये चाहिए और मेरा interview कल है")
# after_numbers: "मुझे 500 रुपये चाहिए..."
# after_english: "...मेरा [EN]interview[/EN] कल है"
```
**Idiom guard**: दो-चार बातें, एक दिन → NOT converted

---

## Q3 — Spelling Checker
```bash
python q3_spelling_checker.py --word_list words.txt --output results.csv
python q3_spelling_checker.py --mode classify   # demo mode
```
**7-layer pipeline**: loanword list → dictionary → typo patterns → morphology → proper noun heuristic
**Output CSV columns**: word, verdict (correct/incorrect), confidence (high/medium/low), reason

---

## Q4 — Lattice WER
```bash
python q4_lattice_wer.py   # full demo with 3 test cases
```
```python
from q4_lattice_wer import build_lattice, compute_lattice_wer
lattice = build_lattice(reference, model_outputs, majority_threshold=0.6)
result  = compute_lattice_wer(hypothesis, lattice)
```
**Alignment unit**: Word-level (justified over subword/phrase)
**Key idea**: A word is correct if it matches ANY valid token in its lattice bin.
Valid tokens = reference + known variants + majority-model-agreed alternatives.
