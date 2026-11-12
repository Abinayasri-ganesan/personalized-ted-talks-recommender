# TED Talks Recommendation — Milestone 3: Module 5 — Model Evaluation 

This package implements Module 5 for the **Personalized TED Talks Recommendation System Using Machine Learning**. It evaluates and compares the content-based, collaborative filtering, and hybrid recommendation models developed in the previous milestone. It includes recommendation performance metrics, model comparison reports, evaluation visualizations, and a summary of the experimental results.

## Contents

- `module5_evaluation.py` — evaluates recommendation models using held-out user interactions.
- `module5_evaluation_backup.py` — backup copy of the evaluation script.
- `data/interactions/demo_interactions.csv` — synthetic demonstration user interaction data.
- `data/interactions/user_interactions.csv` — file for recording real user interactions.
- `models/` — saved recommendation models and supporting artifacts.
- `reports/module5_model_comparison.csv` — comparison of recommendation model performance.
- `reports/module5_model_comparison.json` — evaluation results in JSON format.
- `reports/module5_per_user_metrics.csv` — per-user evaluation metrics.
- `reports/MILESTONE_3_EVALUATION_REPORT.md` — detailed evaluation report.
- `reports/module5_precision_at_10.png` — Precision@10 comparison plot.
- `reports/module5_recall_at_10.png` — Recall@10 comparison plot.
- `reports/module5_ndcg_at_10.png` — NDCG@10 comparison plot.
- `reports/module5_map_at_10.png` — MAP@10 comparison plot.
- `reports/module5_all_metrics.png` — combined model performance visualization.

## Requirements

Python 3.10 or newer is recommended.

Required Python libraries include Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, and Joblib.

## Run the project

From the project directory:

Create a virtual environment if one does not already exist:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the evaluation script:

```bash
python module5_evaluation.py
```

## Evaluation methodology

The evaluation uses a per-user positive-interaction holdout approach.

- Random seed: 42.
- Evaluation cutoff: Top 10 recommendations.
- Positive interactions: Views, likes, and saves.
- Negative interactions: Dislikes.
- Previously interacted talks and disliked talks are excluded from recommendations.
- User interaction history is divided into training and testing data.
- Three recommendation approaches are evaluated using the same evaluation framework.

## Recommendation models evaluated

### 1. Content-based filtering

Uses TED Talk content features to recommend talks related to a user's positive interaction history.

### 2. Collaborative filtering

Uses user-item interaction patterns and item-item similarity to recommend talks based on interaction behavior.

### 3. Hybrid recommendation

Combines content-based and collaborative recommendation scores using a 50:50 weighting.

## Evaluation metrics

- **Precision@10:** Measures the proportion of recommended talks that are relevant.
- **Recall@10:** Measures the proportion of relevant talks successfully recommended.
- **NDCG@10:** Measures recommendation relevance while considering ranking positions.
- **MAP@10:** Measures average precision across users at the top 10 recommendation positions.

## Expected outputs

- `reports/module5_model_comparison.csv`
- `reports/module5_model_comparison.json`
- `reports/module5_per_user_metrics.csv`
- `reports/MILESTONE_3_EVALUATION_REPORT.md`
- `reports/module5_precision_at_10.png`
- `reports/module5_recall_at_10.png`
- `reports/module5_ndcg_at_10.png`
- `reports/module5_map_at_10.png`
- `reports/module5_all_metrics.png`

## Experimental results

The final evaluation using 80 synthetic demonstration users produced the following results:

| Metric | Content-based | Collaborative | Hybrid |
|---|---:|---:|---:|
| Precision@10 | 0.0000 | 0.0038 | 0.0038 |
| Recall@10 | 0.0000 | 0.0125 | 0.0125 |
| NDCG@10 | 0.0000 | 0.0101 | 0.0136 |
| MAP@10 | 0.0000 | 0.0056 | 0.0089 |

The Hybrid model achieved the best average performance across the four evaluation metrics.

## Notes and limitations

- The evaluation currently uses synthetic demonstration interactions from 80 users.
- The dataset contains 998 synthetic interaction events.
- Real user interaction data is currently unavailable.
- Synthetic demonstration results should not be presented as genuine real-user recommendation performance.
- The content-based model produced zero scores under the current interaction holdout evaluation.
- Collaborative and hybrid models produced low recommendation scores, indicating that recommendation quality requires further improvement.
- Results depend on the available user interactions, training data, and evaluation methodology.

## Milestone 3 handoff

Module 5 completes the model evaluation and comparison stage of the Personalized TED Talks Recommendation System.

It evaluates three recommendation approaches using Precision@10, Recall@10, NDCG@10, and MAP@10.

The evaluation reports and visualizations provide a basis for comparing model performance and selecting the hybrid recommendation approach for further application integration.

The evaluation also documents the limitations of synthetic interaction data and identifies the need for genuine user feedback to validate recommendation quality.

## Module 5: Evaluation

### Performance evaluation

The evaluation script measures recommendation performance using held-out positive user interactions.

### Model comparison

Content-based, collaborative, and hybrid recommendation approaches are compared using four ranking metrics.

### Visualization and reporting

The generated CSV, JSON, Markdown, and PNG files summarize the evaluation results and make model performance easier to interpret.

These outputs complete Module 5 and provide the evaluation foundation for the next stage of the TED Talks Recommendation System.
