import re
import os
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm
from transformers import pipeline


INPUT_FILE = "hospital_reviews_clean.csv"
OUTPUT_FILE = "final_hospital_analysis.csv"
ARABIC_MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
ENGLISH_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MAX_LENGTH = 512


# Regex patterns used during Arabic text preprocessing.
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
TASHKEEL_PATTERN = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
ARABIC_LETTER_PATTERN = re.compile(r"[\u0600-\u06FF]")
ENGLISH_LETTER_PATTERN = re.compile(r"[A-Za-z]")
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)

# Keep Arabic letters and numbers plus ASCII letters/digits and spaces.
SPECIAL_CHARS_PATTERN = re.compile(r"[^\u0621-\u063A\u0641-\u064Aa-zA-Z0-9\s]")


def detect_language(text: str) -> str:
    if pd.isna(text):
        return "arabic"

    text = str(text)
    has_arabic = bool(ARABIC_LETTER_PATTERN.search(text))
    has_english = bool(ENGLISH_LETTER_PATTERN.search(text))

    if has_arabic:
        return "arabic"
    if has_english:
        return "english"
    return "arabic"


def preprocess_arabic(text: str) -> str:
    if pd.isna(text):
        return ""

    text = str(text)

    # Remove HTML tags and URLs.
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)

    # Remove Arabic diacritics.
    text = TASHKEEL_PATTERN.sub("", text)

    # Normalize common Arabic variants.
    text = re.sub(r"[إأآ]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)

    # Remove emojis, punctuation, and special characters.
    text = EMOJI_PATTERN.sub(" ", text)
    text = SPECIAL_CHARS_PATTERN.sub(" ", text)

    # Collapse repeated whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_english(text: str) -> str:
    if pd.isna(text):
        return ""

    text = str(text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = EMOJI_PATTERN.sub(" ", text)
    text = SPECIAL_CHARS_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_text(text: str, language: str) -> str:
    if language == "english":
        return preprocess_english(text)
    return preprocess_arabic(text)


def resolve_text_column(df: pd.DataFrame) -> str:
    expected_names = ["text", "review", "reviews", "comment", "content"]

    for name in expected_names:
        if name in df.columns:
            return name

    object_columns = df.select_dtypes(include=["object"]).columns.tolist()
    if not object_columns:
        raise ValueError("No text-like column found in the dataset.")

    return object_columns[0]


def map_label_to_arabic(label: str) -> str:
    label_upper = label.upper()

    # Handle common Hugging Face label formats directly.
    if label_upper == "LABEL_0":
        return "سلبي"
    if label_upper == "LABEL_1":
        return "إيجابي"
    if label_upper == "LABEL_2":
        return "محايد"

    if "POS" in label_upper or "POSITIVE" in label_upper:
        return "إيجابي"
    if "NEG" in label_upper or "NEGATIVE" in label_upper:
        return "سلبي"
    if "NEU" in label_upper or "NEUTRAL" in label_upper:
        return "محايد"

    # Fallback for unknown labels.
    return "محايد"


def predict_sentiment_with_progress(sentiment_classifier, texts, batch_size: int = 32):
    raw_labels = []
    scores = []

    for start_idx in tqdm(range(0, len(texts), batch_size), desc="Running sentiment inference"):
        batch = texts[start_idx : start_idx + batch_size]
        predictions = sentiment_classifier(batch, truncation=True, max_length=MAX_LENGTH)

        for pred in predictions:
            raw_labels.append(str(pred.get("label", "")))
            scores.append(float(pred.get("score", 0.0)))

    return raw_labels, scores


def load_sentiment_pipeline(model_name: str, model_purpose: str):
    token = os.getenv("HF_TOKEN")
    try:
        classifier = pipeline(
            task="sentiment-analysis",
            model=model_name,
            tokenizer=model_name,
            token=token,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the {model_purpose} sentiment model '{model_name}'. "
            "If access is restricted, authenticate with 'hf auth login' or set HF_TOKEN."
        ) from exc

    return classifier


def normalize_raw_label(raw_label: str, sentiment_classifier) -> str:
    label = str(raw_label)
    id2label = getattr(getattr(sentiment_classifier, "model", None), "config", None)
    id2label = getattr(id2label, "id2label", {}) if id2label is not None else {}

    # If output is LABEL_n and model provides id2label mapping, convert to semantic label.
    match = re.fullmatch(r"LABEL_(\d+)", label.upper())
    if match:
        idx = int(match.group(1))
        mapped = id2label.get(idx)
        if mapped:
            return str(mapped)

    return label


def predict_by_language(df: pd.DataFrame) -> tuple[list[str], list[float], list[str]]:
    arabic_classifier = load_sentiment_pipeline(ARABIC_MODEL_NAME, "Arabic")
    english_classifier = load_sentiment_pipeline(ENGLISH_MODEL_NAME, "English")

    sentiment_labels = [""] * len(df)
    sentiment_scores = [0.0] * len(df)

    language_groups = {
        "arabic": ([idx for idx, lang in enumerate(df["detected_language"].tolist()) if lang == "arabic"], arabic_classifier),
        "english": ([idx for idx, lang in enumerate(df["detected_language"].tolist()) if lang == "english"], english_classifier),
    }

    for row_positions, classifier in language_groups.values():
        if not row_positions:
            continue

        texts = df.iloc[row_positions]["cleaned_text"].fillna("").astype(str).tolist()
        raw_labels, scores = predict_sentiment_with_progress(
            sentiment_classifier=classifier,
            texts=texts,
            batch_size=32,
        )

        normalized_labels = [
            map_label_to_arabic(normalize_raw_label(label, classifier)) for label in raw_labels
        ]

        for row_position, label, score in zip(row_positions, normalized_labels, scores):
            sentiment_labels[row_position] = label
            sentiment_scores[row_position] = score

    return sentiment_labels, sentiment_scores, [ARABIC_MODEL_NAME, ENGLISH_MODEL_NAME]


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / INPUT_FILE
    output_path = project_dir / OUTPUT_FILE

    df = pd.read_csv(input_path)

    text_column = resolve_text_column(df)
    tqdm.pandas(desc="Preprocessing reviews")
    df["detected_language"] = df[text_column].apply(detect_language)
    df["cleaned_text"] = df.apply(
        lambda row: preprocess_text(row[text_column], row["detected_language"]),
        axis=1,
    )

    sentiment_labels, sentiment_scores, selected_models = predict_by_language(df)

    df["sentiment_label"] = sentiment_labels
    df["sentiment_score"] = sentiment_scores

    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Input file: {input_path}")
    print(f"Detected text column: {text_column}")
    print(f"Arabic model used: {selected_models[0]}")
    print(f"English model used: {selected_models[1]}")
    print(f"Saved output file: {output_path}")


if __name__ == "__main__":
    main()
