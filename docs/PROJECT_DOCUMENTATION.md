# TED Talks Recommendation System — Project Documentation (Modules 1–7)

> Complete the bracketed items with the actual outputs from your project. Do not invent evaluation values, deployment URLs, or screenshots.

## 1. Project overview
**Objective:** build a TED Talks recommendation system that helps users discover talks using content similarity, tags, and interaction-based personalization.

**Milestone 4 scope:** deploy the existing recommendation models through an interactive Streamlit application (Module 6) and consolidate technical documentation, visual evidence, and presentation material (Module 7).

## 2. Dataset and preprocessing (Modules 1–2)
Document:
- Source and license/usage terms of the TED Talks metadata and transcript data.
- Original row/column counts and any duplicate or missing-value handling.
- Text normalization, missing-value treatment, tag parsing, and feature preparation.
- Final processed dataset path: `data/processed/processed_ted_talks.csv` (verify in the local project).
- Any exclusions and known dataset limitations.

## 3. Exploratory data analysis (Module 2)
Insert the actual plots produced by your project and explain:
- Talk publication/year distribution.
- Views, ratings, duration, or other available numeric distributions.
- Most frequent speakers and tags.
- Missing values and data-quality findings.

Suggested evidence: `reports/` plots and summary tables. Add figure captions, dataset size, and interpretation.

## 4. Feature Engineering and Vectorization (Module 3)
The recorded Milestone 3 configuration includes:
- 2,550 talk documents.
- Talk TF-IDF matrix: 2,550 × 10,000, with 1,157,687 non-zero values.
- Talk TF-IDF settings: `max_features=10000`, `ngram_range=(1,2)`, `min_df=2`, English stop words, `sublinear_tf=True`, L2 normalization, float32.
- Tag TF-IDF vocabulary limit: 3,000 features.
- Content similarity matrix: 2,550 × 2,550 sparse matrix (recorded non-zero count: 6,485,018).
- Saved artifacts include `talk_tfidf_matrix.npz`, `content_similarity_matrix.npz`, `tags_tfidf_matrix.npz`, and their corresponding vectorizers.

Explain why TF-IDF and cosine similarity were selected, how the talk text was assembled, and how the system handles already-seen or invalid titles. Verify the final artifact names against the actual `models/` directory.

## 5. Develop Recommendation Engine  Content-based recommendation  Collaborative filtering and hybrid recommendation (Module 4)
 
Recorded implementation summary:
- Implicit-feedback user-item matrix: 80 users × 2,550 talks.
- 998 aggregated interaction pairs/events were recorded in the project review.
- Event weights: view = 1.0, like = 3.0, save = 2.5; dislike is treated as negative feedback by the recommender logic.
- Item-item cosine similarity is used for collaborative recommendations.
- The demo interaction data is synthetic bootstrap data, not evidence of real user behaviour.

Describe the interaction schema, aggregation, item-item similarity, score combination (if hybrid is enabled), filtering of disliked/previously engaged talks, and cold-start fallback. Include exact implementation details from the code.

## 6. Evaluation (Module 5)
Insert actual metric outputs from the generated evaluation report. Discuss:
- Precision@10
- Recall@10
- NDCG@10
- MAP@10
- Content-only vs collaborative vs hybrid comparison

For each metric, state the evaluation protocol, train/test split or holdout method, relevant-item definition, and limitations. Clearly state that synthetic interactions were used if that remains the evaluation basis. Do not present synthetic-demo metrics as real-world user validation.

## 7. Deployment application (Module 6)
The Streamlit app provides three entry paths:
1. A known/liked TED Talk title for content-based recommendations.
2. Selected or custom tags for tag-based recommendations.
3. A user ID for collaborative recommendations.

Results are designed to display title, speaker, tags, description, link, and available recommendation score. The app reuses the saved model artifacts and Module 4 Python APIs rather than retraining models at launch.

Document:
- Local installation and run instructions from `DEPLOYMENT_GUIDE.md`.
- Python and package versions.
- Screenshots of the home page and each recommendation mode.
- Hosting platform, deployed URL, and deployment date if applicable.
- Accessibility, responsive layout, and error-handling observations.

## 8. Design decisions
- Reuse precomputed sparse matrices and vectorizers to avoid expensive retraining at app startup.
- Separate recommendation modes so users can choose a familiar talk, interests, or an existing user profile.
- Use a configurable top-N control.
- Provide a short explanation for each recommendation path.
- Keep synthetic demo interactions clearly labelled.
- Keep the original Milestone 3 artifacts unchanged.

## 9. Limitations and future work
Discuss dataset age/coverage, cold-start users, popularity bias, sparse interaction history, synthetic interaction data, tag quality, model latency, and evaluation generalizability. Potential future work: collect consented real feedback, conduct online/user studies, add hybrid ranking calibration, and monitor recommendation quality.

## 10. Reproducibility checklist
- [ ] Dataset source and version documented.
- [ ] Preprocessing steps and row counts documented.
- [ ] Model configuration and artifact paths listed.
- [ ] Evaluation protocol and actual metric values included.
- [ ] Synthetic interaction data clearly identified.
- [ ] Streamlit app tested in a clean virtual environment.
- [ ] Screenshots captured from the running app.
- [ ] Deployment URL and environment recorded, if hosted.
- [ ] Presentation figures match the report.
- [ ] No secrets or private data committed.
Collaborative Score: 0.9487

About this project

This application demonstrates content-based filtering, tag-based TF-IDF similarity and collaborative filtering.

It uses trained models and interaction data from Milestone 3.

