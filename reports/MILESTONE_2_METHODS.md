# Milestone 2 — Modules 3 and 4

## Module 3: Feature Engineering and Vectorization
- Main text combines cleaned title/name, description, tags, and transcript from `data/processed/processed_ted_talks.csv`.
- TF-IDF uses lowercase text, English stop-word removal, unigrams and bigrams (`ngram_range=(1, 2)`), `min_df=2`, `max_features=10000`, sublinear term frequency, L2 normalization, and float32 values.
- A separate TF-IDF representation is created for tags (up to 3,000 features).
- Cosine similarities and feature matrices are saved as compressed SciPy sparse `.npz` files to avoid storing a dense 2,550 × 2,550 matrix.
- `reports/top_tfidf_terms.csv` and `reports/top_tfidf_terms.png` list/plot terms with highest mean TF-IDF weight. `reports/content_similarity_sample.png` visualizes the first 30 talks of the sparse cosine-similarity matrix. These are descriptive interpretability aids, not causal feature importance.

## Module 4: Recommendation Engine
- Implements content-based recommendations using cosine similarity between TF-IDF vectors.
- Uses a reproducible 80/20 train/test split (`random_state=42`) for an offline proxy evaluation.
- Where possible, `related_talks` titles are matched to talks in the training set as proxy relevance labels. Precision@10, Recall@10, and NDCG@10 are reported in `module4_offline_evaluation.json`. These values must be interpreted cautiously: related-talk metadata is not actual user preference or interaction history.
- After evaluation, a final vectorizer and feature matrix are fitted on the full catalog for deployment/reuse.
- Use `recommend_talks("exact talk name", top_n=10)` from `module4_recommender.py` to obtain similar talks.

## Collaborative filtering limitation
The supplied Milestone 1 files do not contain a user ID, talk ID interaction log, user ratings, or watch history. The `ratings` field is talk-level metadata, not user–item feedback. To demonstrate the full pipeline, `module4_collaborative.py` uses explicitly labelled synthetic bootstrap interactions from `data/interactions/demo_interactions.csv`; these are not real users and must not be described as real-user validation. The Streamlit app writes submitted interactions separately to `data/interactions/user_interactions.csv`. As users submit actual events, the model can be retrained using those events.

## Run order
From this folder, install `requirements.txt`, then run:

```bash
python module3_features.py
python module4_recommender.py
```

Generated model files are placed under `models/`; reports are placed under `reports/`. The existing Milestone 1 scripts, data, reports, and plots are retained.


## Collaborative filtering and real-time interactions

A sparse implicit-feedback user-item matrix is constructed from event weights (view=1, like=3, save=2.5, dislike=-2). An item-item cosine-similarity model is saved for reuse. The included `demo_interactions.csv` is synthetic bootstrap data, explicitly labelled as such; the separate `user_interactions.csv` is initially empty and is populated by the Streamlit app with timestamped live events. Personalized live recommendations use the selected user's real interaction history and fall back to content-based recommendations when that history is not yet sufficient. Do not conflate simulated bootstrap data with actual user behavior.
