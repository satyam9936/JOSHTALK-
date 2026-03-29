"""
QUESTION 1 — Fine-tune Whisper-small on Hindi ASR Data
=======================================================
Install:
    pip install transformers datasets jiwer librosa soundfile torch torchaudio
    pip install accelerate evaluate requests pandas numpy tqdm

Run modes:
    python q1_whisper_finetune.py --mode preprocess --index_json records.json
    python q1_whisper_finetune.py --mode train
    python q1_whisper_finetune.py --mode evaluate
    python q1_whisper_finetune.py --mode error_analysis
"""

import os, json, re, requests, librosa, soundfile as sf
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# PART A — DATA PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

BASE_URL     = "https://storage.googleapis.com/upload_goai"
SAMPLE_RATE  = 16_000   # Whisper requires 16 kHz
MAX_DURATION = 30.0     # seconds — Whisper's hard limit
MIN_DURATION = 0.5      # discard sub-second clips
OUTPUT_DIR   = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str) -> dict | None:
    """Download a JSON file from GCP; return parsed dict or None on error."""
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"  [WARN] {url}: {e}")
        return None


def build_url(user_id: str, recording_id: str, kind: str) -> str:
    """
    Construct GCP Storage URL.
    kind: 'transcription' | 'recording' | 'metadata'
    Example: https://storage.googleapis.com/upload_goai/967179/825780_transcription.json
    """
    ext = ".wav" if kind == "recording" else ".json"
    return f"{BASE_URL}/{user_id}/{recording_id}_{kind}{ext}"


def download_audio(url: str, dest: Path) -> bool:
    """Stream audio from GCP to disk."""
    try:
        r = requests.get(url, timeout=30, stream=True)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"  [WARN] Audio download failed: {e}")
        return False


def preprocess_audio(src: Path, dst: Path) -> bool:
    """
    Pipeline:
      1. Load any format → resample to 16 kHz mono
      2. Trim leading/trailing silence (top_db=30)
      3. Check duration within [MIN_DURATION, MAX_DURATION]
      4. Save as 16-bit PCM WAV
    Returns False if clip is out of duration range.
    """
    try:
        audio, sr = librosa.load(str(src), sr=SAMPLE_RATE, mono=True)
        duration  = len(audio) / SAMPLE_RATE
        if not (MIN_DURATION <= duration <= MAX_DURATION):
            return False
        audio, _ = librosa.effects.trim(audio, top_db=30)
        sf.write(str(dst), audio, SAMPLE_RATE, subtype="PCM_16")
        return True
    except Exception as e:
        print(f"  [WARN] Audio processing error: {e}")
        return False


def normalize_transcript(text: str) -> str:
    """
    Text normalization steps:
      - Strip whitespace and zero-width Unicode chars common in Devanagari text
      - Collapse multiple spaces
      - Keep original casing (Hindi has no case)
    """
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)  # zero-width chars
    text = re.sub(r"\s+", " ", text)
    return text


def build_dataset(index_records: list, max_samples: int = None) -> list:
    """
    Process all recordings in the index.
    Returns list of dicts: {audio, transcript, user_id, recording_id}
    """
    rows = []
    for rec in tqdm(index_records[:max_samples], desc="Processing"):
        uid = str(rec["user_id"])
        rid = str(rec["recording_id"])

        # 1. Fetch transcription
        trans_url  = rec.get("transcription_url") or build_url(uid, rid, "transcription")
        trans_data = fetch_json(trans_url)
        if not trans_data:
            continue
        transcript = normalize_transcript(trans_data.get("transcription", ""))
        if not transcript:
            continue

        # 2. Download + process audio
        audio_url  = rec.get("rec_url_gcp") or build_url(uid, rid, "recording")
        raw_path   = OUTPUT_DIR / f"{uid}_{rid}_raw.wav"
        clean_path = OUTPUT_DIR / f"{uid}_{rid}.wav"

        if not clean_path.exists():
            if not download_audio(audio_url, raw_path):
                continue
            ok = preprocess_audio(raw_path, clean_path)
            raw_path.unlink(missing_ok=True)
            if not ok:
                continue

        rows.append({
            "audio":        str(clean_path),
            "transcript":   transcript,
            "user_id":      uid,
            "recording_id": rid,
        })

    print(f"\n✓ Kept {len(rows)} / {len(index_records)} recordings after filtering")
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# PART B — FINE-TUNING
# ══════════════════════════════════════════════════════════════════════════════

import torch
from dataclasses import dataclass
from typing import Any, Dict, List
from datasets import Dataset, DatasetDict, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import evaluate

MODEL_NAME = "openai/whisper-small"


def make_hf_dataset(rows: list, processor: WhisperProcessor) -> DatasetDict:
    """
    Convert rows → HuggingFace DatasetDict with extracted features.
    90% train / 10% validation split.
    """
    df        = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    split_idx = int(len(df) * 0.9)

    def to_hf(subset):
        return Dataset.from_dict({
            "audio":      subset["audio"].tolist(),
            "transcript": subset["transcript"].tolist(),
        }).cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))

    raw_ds = DatasetDict({
        "train":      to_hf(df.iloc[:split_idx]),
        "validation": to_hf(df.iloc[split_idx:]),
    })

    def prepare(batch):
        audio  = batch["audio"]
        feats  = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"],
            return_tensors="np"
        )
        labels = processor.tokenizer(batch["transcript"]).input_ids
        batch["input_features"] = feats.input_features[0]
        batch["labels"]         = labels
        return batch

    return raw_ds.map(prepare, remove_columns=["audio", "transcript"], num_proc=4)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad inputs and mask padding in labels."""
    processor: WhisperProcessor

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Pad log-mel features
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Pad labels, replacing pad token with -100 (ignored in cross-entropy)
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # Remove BOS token at position 0 if present (added by tokenizer automatically)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def get_compute_metrics(processor: WhisperProcessor):
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids  = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str  = processor.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": round(wer, 2)}

    return compute_metrics


def train_model(processed_ds: DatasetDict):
    processor = WhisperProcessor.from_pretrained(
        MODEL_NAME, language="Hindi", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens    = []

    training_args = Seq2SeqTrainingArguments(
        output_dir                   = "./whisper-small-hindi",
        per_device_train_batch_size  = 16,
        per_device_eval_batch_size   = 8,
        gradient_accumulation_steps  = 2,        # effective batch = 32
        learning_rate                = 1e-5,
        warmup_steps                 = 200,
        max_steps                    = 5000,
        gradient_checkpointing       = True,
        fp16                         = torch.cuda.is_available(),
        evaluation_strategy          = "steps",
        eval_steps                   = 500,
        save_steps                   = 500,
        logging_steps                = 50,
        load_best_model_at_end       = True,
        metric_for_best_model        = "wer",
        greater_is_better            = False,
        predict_with_generate        = True,
        generation_max_length        = 225,
        report_to                    = ["tensorboard"],
    )

    trainer = Seq2SeqTrainer(
        model           = model,
        args            = training_args,
        train_dataset   = processed_ds["train"],
        eval_dataset    = processed_ds["validation"],
        data_collator   = DataCollatorSpeechSeq2SeqWithPadding(processor),
        compute_metrics = get_compute_metrics(processor),
        tokenizer       = processor.feature_extractor,
    )

    trainer.train()
    model.save_pretrained("./whisper-small-hindi-final")
    processor.save_pretrained("./whisper-small-hindi-final")
    print("✓ Saved to ./whisper-small-hindi-final")
    return trainer, model, processor


# ══════════════════════════════════════════════════════════════════════════════
# PART C — EVALUATE ON FLEURS HINDI TEST SET
# ══════════════════════════════════════════════════════════════════════════════

from datasets import load_dataset


def evaluate_on_fleurs(model_path: str) -> tuple:
    wer_metric = evaluate.load("wer")
    processor  = WhisperProcessor.from_pretrained(model_path, language="Hindi",
                                                   task="transcribe")
    model      = WhisperForConditionalGeneration.from_pretrained(model_path)
    device     = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    fleurs = load_dataset("google/fleurs", "hi_in", split="test",
                          trust_remote_code=True)
    predictions, references = [], []

    for sample in tqdm(fleurs, desc=f"Evaluating {model_path}"):
        audio = sample["audio"]["array"].astype(np.float32)
        sr    = sample["audio"]["sampling_rate"]
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

        inputs = processor(audio, sampling_rate=SAMPLE_RATE,
                           return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            ids = model.generate(inputs, language="hi", task="transcribe")
        pred = processor.batch_decode(ids, skip_special_tokens=True)[0]

        predictions.append(pred.strip())
        references.append(sample["transcription"].strip())

    wer = 100 * wer_metric.compute(predictions=predictions, references=references)
    return round(wer, 2), predictions, references


def print_wer_table(base_wer: float, ft_wer: float):
    print("\n" + "=" * 58)
    print(f"{'Model':<38} {'Dataset':<11} {'WER':>6}")
    print("=" * 58)
    print(f"{'Whisper-small (pretrained baseline)':<38} {'FLEURS-hi':<11} {base_wer:>5.2f}%")
    print(f"{'Whisper-small (fine-tuned)':<38} {'FLEURS-hi':<11} {ft_wer:>5.2f}%")
    print("=" * 58)
    print(f"  Absolute WER reduction: {base_wer - ft_wer:.2f} pp")


# ══════════════════════════════════════════════════════════════════════════════
# PART D — SYSTEMATIC ERROR SAMPLING (≥25 utterances)
# ══════════════════════════════════════════════════════════════════════════════

import jiwer


def compute_cer(ref: str, hyp: str) -> float:
    return jiwer.cer(ref, hyp)


def sample_errors_stratified(predictions: list, references: list,
                              n_total: int = 25) -> pd.DataFrame:
    """
    Strategy: stratified sampling by CER severity (low / medium / high).
    This avoids cherry-picking and ensures coverage of error types.
      Low    CER < 0.20  → minor errors
      Medium CER 0.20–0.5 → moderate errors
      High   CER > 0.50  → severe errors
    """
    records = []
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        if pred.strip() == ref.strip():
            continue
        cer = compute_cer(ref, pred)
        wer = jiwer.wer(ref, pred)
        records.append({"idx": i, "reference": ref, "hypothesis": pred,
                        "cer": cer, "wer": wer})

    df  = pd.DataFrame(records)
    low = df[df["cer"] <  0.2]
    med = df[(df["cer"] >= 0.2) & (df["cer"] < 0.5)]
    hi  = df[df["cer"] >= 0.5]
    n   = n_total // 3

    sampled = pd.concat([
        low.sample(min(n, len(low)),         random_state=42),
        med.sample(min(n, len(med)),         random_state=42),
        hi.sample( min(n + n_total % 3, len(hi)), random_state=42),
    ]).sort_values("cer").reset_index(drop=True)

    print(f"\n✓ Sampled {len(sampled)} error utterances")
    print(f"  Low (<0.2): {min(n,len(low))}  Mid: {min(n,len(med))}  High: {min(n+n_total%3,len(hi))}")
    return sampled


# ══════════════════════════════════════════════════════════════════════════════
# PART G — IMPLEMENT FIX: Rule-based Matra/Schwa Normalizer
# ══════════════════════════════════════════════════════════════════════════════

# (Pattern, Replacement) — targeting the most common matra errors in Hindi ASR
MATRA_RULES = [
    (r"\bहे\b",   "है"),       # हे (he) → है (hai) — wrong verb form
    (r"\bनही\b",  "नहीं"),     # missing chandrabindu on negation
    (r"\bकही\b",  "कहीं"),     # locative adverb missing nasalization
    (r"\bयही\b",  "यहीं"),
    (r"\bवही\b",  "वहीं"),
    (r"\bकभि\b",  "कभी"),      # short-i matra error
    (r"\bसभि\b",  "सभी"),
    (r"\bआदमि\b", "आदमी"),
    (r"\bपानि\b",  "पानी"),
    (r"\bदुनिया\b","दुनिया"),  # no-op guard
    (r"\bहैं।\b",  "हैं।"),    # guard correct form
]


def fix_matra_errors(text: str) -> str:
    """Apply rule-based matra corrections — the implemented fix for Part G."""
    for pattern, replacement in MATRA_RULES:
        text = re.sub(pattern, replacement, text)
    return text


def evaluate_fix_before_after(sampled: pd.DataFrame) -> pd.DataFrame:
    """Show before/after WER/CER on the sampled error subset."""
    rows = []
    for _, row in sampled.iterrows():
        fixed     = fix_matra_errors(row["hypothesis"])
        cer_after = compute_cer(row["reference"], fixed)
        rows.append({
            "reference":  row["reference"],
            "hyp_before": row["hypothesis"],
            "hyp_after":  fixed,
            "cer_before": round(row["cer"], 3),
            "cer_after":  round(cer_after, 3),
            "delta_cer":  round(row["cer"] - cer_after, 3),
        })

    result    = pd.DataFrame(rows)
    improved  = (result["delta_cer"] > 0).sum()
    print(f"\n── Fix: Matra Normalizer — Before / After ──────────")
    print(f"  Utterances improved : {improved} / {len(result)}")
    print(f"  Avg CER before      : {result['cer_before'].mean():.3f}")
    print(f"  Avg CER after       : {result['cer_after'].mean():.3f}")
    print(f"  Avg CER reduction   : {result['delta_cer'].mean():.3f}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["preprocess", "train", "evaluate", "error_analysis"],
                   default="evaluate")
    p.add_argument("--index_json", default=None,
                   help="Local JSON with list of recording metadata dicts")
    args = p.parse_args()

    if args.mode == "preprocess":
        with open(args.index_json) as f:
            records = json.load(f)
        rows = build_dataset(records)
        pd.DataFrame(rows).to_csv("data/dataset_index.csv", index=False)
        print("✓ Preprocessing done — data/dataset_index.csv")

    elif args.mode == "train":
        df   = pd.read_csv("data/dataset_index.csv")
        proc = WhisperProcessor.from_pretrained(MODEL_NAME, language="Hindi",
                                                task="transcribe")
        ds   = make_hf_dataset(df.to_dict("records"), proc)
        train_model(ds)

    elif args.mode == "evaluate":
        base_wer, _, _         = evaluate_on_fleurs("openai/whisper-small")
        ft_wer, preds, refs    = evaluate_on_fleurs("./whisper-small-hindi-final")
        print_wer_table(base_wer, ft_wer)

    elif args.mode == "error_analysis":
        _, preds, refs = evaluate_on_fleurs("./whisper-small-hindi-final")
        sampled        = sample_errors_stratified(preds, refs, n_total=25)
        sampled.to_csv("error_samples.csv", index=False)
        fix_results    = evaluate_fix_before_after(sampled)
        fix_results.to_csv("fix_results.csv", index=False)
        print("✓ Saved error_samples.csv  fix_results.csv")
