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
- Milestone 2 scripts implement TF-IDF feature vectorization and a content-based recommendation engine.

- Transcript matching is performed using normalized URLs. Some talks may have no matching transcript; these are retained with empty transcript text and are reported.
- The EDA charts are descriptive, not evidence of recommendation quality.
- Before using or redistributing TED transcripts, check the dataset source, license, and TED's current terms and usage policy.

## Milestone 2 handoff
The processed dataset is saved to `data/processed/processed_ted_talks.csv`. The `combined_features` column combines cleaned title, description, tags, and transcript text and can be used as an input to a text vectorizer. The output also preserves original metadata columns for display and filtering.


## Milestone 2: Modules 3 and 4

Run after the existing preprocessing output is available:

```bash
python module3_features.py
python module4_recommender.py
```

See `reports/MILESTONE_2_METHODS.md` for feature settings, evaluation approach, outputs, and limitations. Model artifacts are written to `models/`. The supplied TED dataset has no real user-item interaction history, so the collaborative filtering workflow uses clearly labelled synthetic demonstration events to prove the pipeline runs; real events are recorded separately by the Streamlit app.


## Milestone 2 additions: Modules 3 and 4

### Feature engineering
Run `python module3_features.py` to save TF-IDF vectorizers, sparse transcript/tag matrices, a sparse content similarity matrix, and top weighted terms.

### Recommendation engine
Run `python module4_recommender.py` for the content-based model and held-out metadata-proxy evaluation. Run `python module4_collaborative.py` to build a sparse user-item matrix and item-item collaborative similarity model.

### Real-time user feedback demo
Install dependencies with `pip install -r requirements.txt`, then run `streamlit run app.py`. Enter a user ID, choose a talk and an event (view/like/save/dislike), and save it. Events are appended to `data/interactions/user_interactions.csv`; use the same user ID to build a history over time.

**Data honesty:** `data/interactions/demo_interactions.csv` contains synthetic bootstrap events so collaborative filtering can be demonstrated immediately. They are not real user data and are excluded from the app's personalized live-user recommendation history. The app records real events only when a user submits them. Do not report synthetic-event performance as genuine user evaluation.


### Module 3 interpretability outputs
Running `python module3_features.py` also creates `reports/top_tfidf_terms.png` (top terms by mean TF-IDF weight) and `reports/content_similarity_sample.png` (a visualization of a small sample of the sparse cosine-similarity matrix). These are descriptive visualizations, not causal feature importance.
