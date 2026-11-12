"""Exploratory data analysis for the TED Talks dataset.

Run from the project root after preprocessing:
    python eda/eda.py
Outputs are saved under eda/plots/ and reports/.
"""
from pathlib import Path
import ast
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "eda" / "plots"
REPORTS_DIR = ROOT / "reports"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TALKS_FILE = DATA_DIR / "ted_main.csv"
TRANSCRIPTS_FILE = DATA_DIR / "transcripts.csv"
PROCESSED_FILE = DATA_DIR / "processed" / "processed_ted_talks.csv"


def parse_tags(value):
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, (list, tuple, set)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (ValueError, SyntaxError):
        pass
    return [x.strip() for x in str(value).split(",") if x.strip()]


def main():
    if not TALKS_FILE.exists() or not TRANSCRIPTS_FILE.exists():
        raise FileNotFoundError("Expected data/ted_main.csv and data/transcripts.csv")
    talks = pd.read_csv(TALKS_FILE)
    transcripts = pd.read_csv(TRANSCRIPTS_FILE)
    processed = pd.read_csv(PROCESSED_FILE) if PROCESSED_FILE.exists() else None

    # Data quality summary of raw source tables.
    quality = {
        "ted_main_rows": int(len(talks)),
        "ted_main_columns": int(len(talks.columns)),
        "ted_main_exact_duplicate_rows": int(talks.duplicated().sum()),
        "transcripts_rows": int(len(transcripts)),
        "transcripts_columns": int(len(transcripts.columns)),
        "transcripts_exact_duplicate_rows": int(transcripts.duplicated().sum()),
        "processed_dataset_available": bool(processed is not None),
    }
    if processed is not None:
        quality["processed_rows"] = int(len(processed))
        quality["processed_columns"] = int(len(processed.columns))
        quality["processed_exact_duplicate_rows"] = int(processed.duplicated().sum())
        for col in ["name", "speaker_occupation", "description", "tags", "transcript", "combined_features"]:
            if col in processed.columns:
                quality[f"processed_missing_or_empty_{col}"] = int(
                    processed[col].fillna("").astype(str).str.strip().eq("").sum()
                )

    missing = pd.DataFrame({
        "column": talks.columns,
        "missing_count": [int(talks[c].isna().sum()) for c in talks.columns],
        "missing_percent": [round(float(talks[c].isna().mean() * 100), 2) for c in talks.columns],
    }).sort_values("missing_count", ascending=False)
    missing.to_csv(REPORTS_DIR / "missing_values_ted_main.csv", index=False)

    if "duration" in talks.columns:
        durations = pd.to_numeric(talks["duration"], errors="coerce").dropna()
        # TED metadata duration is in seconds; convert for readability.
        duration_minutes = durations / 60
        if not duration_minutes.empty:
            plt.figure(figsize=(9, 5))
            plt.hist(duration_minutes, bins=30, edgecolor="black")
            plt.xlabel("Talk duration (minutes)")
            plt.ylabel("Number of talks")
            plt.title("Distribution of TED Talk Durations")
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / "talk_length_distribution.png", dpi=160)
            plt.close()
            quality["duration_minutes_mean"] = round(float(duration_minutes.mean()), 2)
            quality["duration_minutes_median"] = round(float(duration_minutes.median()), 2)
            quality["duration_minutes_min"] = round(float(duration_minutes.min()), 2)
            quality["duration_minutes_max"] = round(float(duration_minutes.max()), 2)

    if "tags" in talks.columns:
        from collections import Counter
        counts = Counter(tag.lower() for value in talks["tags"].dropna() for tag in parse_tags(value))
        top_tags = counts.most_common(20)
        pd.DataFrame(top_tags, columns=["tag", "talk_count"]).to_csv(REPORTS_DIR / "top_tags.csv", index=False)
        if top_tags:
            labels, values = zip(*top_tags)
            plt.figure(figsize=(10, 7))
            plt.barh(list(labels)[::-1], list(values)[::-1])
            plt.xlabel("Number of talks containing tag")
            plt.ylabel("Tag")
            plt.title("Top 20 TED Talk Tags")
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / "tag_frequency.png", dpi=160)
            plt.close()

    with open(REPORTS_DIR / "data_quality_summary.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2, ensure_ascii=False)

    # Human-readable summary for quick review.
    lines = ["# TED Talks EDA and Data Quality Summary", "", "## Dataset sizes", f"- ted_main.csv: {len(talks):,} rows × {len(talks.columns):,} columns", f"- transcripts.csv: {len(transcripts):,} rows × {len(transcripts.columns):,} columns"]
    if processed is not None:
        lines.append(f"- processed_ted_talks.csv: {len(processed):,} rows × {len(processed.columns):,} columns")
    lines += ["", "## Quality checks", f"- Exact duplicate rows in ted_main.csv: {talks.duplicated().sum():,}", f"- Exact duplicate rows in transcripts.csv: {transcripts.duplicated().sum():,}", "- Per-column missing values: see `missing_values_ted_main.csv`.", "- Top tags: see `top_tags.csv`.", "", "## Visualizations", "- `eda/plots/talk_length_distribution.png` — duration distribution when duration is available.", "- `eda/plots/tag_frequency.png` — top 20 tags.", "", "## Interpretation notes", "- TED metadata duration is treated as seconds and displayed in minutes.", "- Missing transcript records are not silently invented; unmatched records are retained with empty transcript text by the preprocessing pipeline.", "- Review missing values and empty text fields before model training."]
    (REPORTS_DIR / "EDA_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("EDA completed.")
    print(f"Summary: {REPORTS_DIR / 'EDA_SUMMARY.md'}")
    print(f"Plots: {PLOTS_DIR}")

if __name__ == "__main__":
    main()
