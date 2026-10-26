"""
Preprocess the TED Talks metadata and transcript CSV files.

Expected input files:
    data/ted_main.csv
    data/transcripts.csv

Run from this project directory:
    python preprocess.py

Output:
    data/processed/processed_ted_talks.csv

Note:
This script prepares data for a content-based recommender. Check the
dataset license and obtain any permissions required before using TED
content in machine-learning workflows.
"""

from pathlib import Path
import ast
import re
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TALKS_FILE = DATA_DIR / "ted_main.csv"
TRANSCRIPTS_FILE = DATA_DIR / "transcripts.csv"
OUTPUT_FILE = OUTPUT_DIR / "processed_ted_talks.csv"


def normalize_url(value):
    """Normalize URL formatting for joining; retain path identity."""
    if pd.isna(value):
        return ""
    value = str(value).strip()
    if not value or value.lower() in {"nan", "none"}:
        return ""
    value = value.split("#", 1)[0].split("?", 1)[0].rstrip("/")
    return value.lower()


def clean_text(value):
    """Basic text normalization; keep words and punctuation for readability."""
    if pd.isna(value):
        return ""
    text = str(value).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()


def tags_to_text(value):
    """Convert list-like tags such as \"['AI', 'science']\" to readable text."""
    if pd.isna(value):
        return ""
    raw = str(value).strip()
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, (list, tuple, set)):
            return " ".join(str(tag) for tag in parsed)
    except (ValueError, SyntaxError):
        pass
    return raw


def main():
    if not TALKS_FILE.exists() or not TRANSCRIPTS_FILE.exists():
        raise FileNotFoundError(
            "Required CSV files not found. Expected data/ted_main.csv "
            "and data/transcripts.csv."
        )

    talks = pd.read_csv(TALKS_FILE)
    transcripts = pd.read_csv(TRANSCRIPTS_FILE)

    required_talks = {"name", "description", "tags", "url"}
    required_transcripts = {"transcript", "url"}

    missing_talks = required_talks - set(talks.columns)
    missing_transcripts = required_transcripts - set(transcripts.columns)
    if missing_talks:
        raise ValueError(f"ted_main.csv missing columns: {sorted(missing_talks)}")
    if missing_transcripts:
        raise ValueError(
            f"transcripts.csv missing columns: {sorted(missing_transcripts)}"
        )

    # Ensure consistent text types.
    for col in ("name", "description", "tags"):
        talks[col] = talks[col].fillna("").astype(str)
    transcripts["transcript"] = transcripts["transcript"].fillna("").astype(str)

    talks["url_key"] = talks["url"].map(normalize_url)
    transcripts["url_key"] = transcripts["url"].map(normalize_url)
    talks = talks[talks["url_key"] != ""].copy()
    transcripts = transcripts[transcripts["url_key"] != ""].copy()

    # Report duplicate transcript URLs before selecting a row.
    duplicate_transcript_rows = int(
        transcripts.duplicated(subset="url_key", keep=False).sum()
    )
    # Prefer the non-empty transcript when duplicate URLs exist.
    transcripts["transcript_length"] = transcripts["transcript"].str.len()
    transcripts = (
        transcripts.sort_values("transcript_length", ascending=False)
        .drop_duplicates(subset="url_key", keep="first")
        .drop(columns="transcript_length")
    )

    df = talks.merge(
        transcripts[["url_key", "transcript"]],
        on="url_key",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    matched_rows = int((df["_merge"] == "both").sum())
    unmatched_rows = int((df["_merge"] == "left_only").sum())
    df = df.drop(columns="_merge")

    df["transcript"] = df["transcript"].fillna("")
    duplicate_talk_rows = int(df.duplicated(subset="url_key", keep="first").sum())
    df = df.drop_duplicates(subset="url_key", keep="first").copy()

    for col in ("name", "description", "transcript"):
        df[col] = df[col].map(clean_text)

    df["tags_text"] = df["tags"].map(tags_to_text).map(clean_text)

    # Give titles, descriptions, and tags useful representation without
    # making long transcripts dominate the text field.
    df["combined_features"] = (
        df["name"] + " " + df["description"] + " " +
        df["tags_text"] + " " + df["transcript"]
    ).str.replace(r"\\s+", " ", regex=True).str.strip()

    df = df[df["combined_features"].str.len() > 0].copy()
    df.to_csv(OUTPUT_FILE, index=False)

    print("\\nPreprocessing completed.")
    print(f"Input talks rows:                 {len(talks):,}")
    print(f"Unique transcript URLs used:      {len(transcripts):,}")
    print(f"Transcript rows matched:          {matched_rows:,}")
    print(f"Talk rows without transcript:     {unmatched_rows:,}")
    print(f"Duplicate transcript rows seen:   {duplicate_transcript_rows:,}")
    print(f"Duplicate talk rows removed:      {duplicate_talk_rows:,}")
    print(f"Final processed rows:             {len(df):,}")
    print(f"Empty transcript rows:            {(df['transcript'].str.strip() == '').sum():,}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
