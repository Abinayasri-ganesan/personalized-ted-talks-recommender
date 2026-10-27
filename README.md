# TED Talks Recommendation — Milestone 1: Data Collection, EDA & Preprocessing

This package implements the first milestone for **Personalized TED Talks Recommendation System Using Machine Learning**. It contains source TED Talks metadata and transcript data, a preprocessing pipeline, exploratory data analysis (EDA), generated plots, and data-quality reports.

## Contents
- `data/ted_main.csv` — TED Talk metadata.
- `data/transcripts.csv` — transcript text and associated URLs.
- `preprocess.py` — validates input columns, normalizes URLs, joins transcripts to metadata, cleans text, handles duplicate URLs, and saves the processed dataset.
- `eda/eda.py` — generates data-quality summaries, talk-duration and tag-frequency plots, and reports.
- `requirements.txt` — Python dependencies.
- `data/processed/processed_ted_talks.csv` — generated cleaned dataset (created by running preprocessing).
- `eda/plots/` and `reports/` — generated EDA visualizations and reports.

## Requirements
Python 3.10 or newer is recommended.

## Run the project
From this directory:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Run preprocessing first:

```bash
python preprocess.py
```

Then run EDA:

```bash
python eda/eda.py
```

## Expected outputs
- `data/processed/processed_ted_talks.csv`
- `reports/data_quality_summary.json`
- `reports/EDA_SUMMARY.md`
- `reports/missing_values_ted_main.csv`
- `reports/top_tags.csv`
- `eda/plots/talk_length_distribution.png`
- `eda/plots/tag_frequency.png`

The preprocessing pipeline prints input row counts, matched and unmatched transcript counts, duplicate URL counts, and final processed row counts. The EDA summary includes dataset sizes and key quality checks.

## Notes and limitations
- This is Milestone 1 only; it does not implement feature vectorization or a recommendation engine.
- Transcript matching is performed using normalized URLs. Some talks may have no matching transcript; these are retained with empty transcript text and are reported.
- The EDA charts are descriptive, not evidence of recommendation quality.
- Before using or redistributing TED transcripts, check the dataset source, license, and TED's current terms and usage policy.

