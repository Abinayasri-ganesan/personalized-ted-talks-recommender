
# Milestone 3 â€” Module 5 Evaluation Report

## Summary

- Models evaluated: Content-based, Collaborative, and Hybrid.
- Top-N cutoff: 10.
- Random seed: 42.
- Users evaluated: 80.
- Highest average metric model: **Hybrid (50/50)**.

This is a descriptive evaluation using the available interaction
records. It is not proof of real-user validation.

## Model Comparison

```text
         model  precision_at_10  recall_at_10  ndcg_at_10  map_at_10  evaluated_users
 Content-based           0.0000        0.0000      0.0000     0.0000               80
 Collaborative           0.0038        0.0125      0.0101     0.0056               80
Hybrid (50/50)           0.0038        0.0125      0.0136     0.0089               80
```

## Evaluation Method

Positive interactions are deduplicated per user and talk.

User interactions are divided into training and test sets.
Users with at least three positive talks use an 80/20 split.
Users with two positive talks use a 1/1 split.
Users with only one positive talk cannot be evaluated because
they have no training history.

The content-based model creates a user profile by averaging
the TF-IDF vectors of training-positive talks.

The collaborative model uses item-item cosine similarity
computed from training interactions only.

The hybrid model combines normalized content and collaborative
scores with equal weights (50% each).

Known training-positive and negative interactions are excluded
from recommendation candidates.

## Evaluation Metrics

- Precision@10: Relevant recommendations in the top 10 divided by 10.
- Recall@10: Relevant recommendations in the top 10 divided by all held-out relevant talks.
- NDCG@10: Rank-discounted relevance normalized by ideal ranking.
- MAP@10: Average precision at relevant ranks, normalized by the smaller of the relevant count and 10.

## Model Interpretation

Content-based filtering uses talk text and features. It is interpretable
and can support recommendations when collaborative history is limited.

Collaborative filtering learns patterns from user interactions.
Its performance depends on sufficient interaction data.

Hybrid filtering combines both approaches. It can balance content
similarity and user interaction patterns, but depends on the quality
of both signals.

## Model Selection

The model with the highest unweighted average across the four
reported metrics in this run is **Hybrid (50/50)**.

The four metrics should be reviewed together rather than selecting
a model using only one metric.

This selection is provisional because the available demo interactions
are synthetic.

## Data Limitations

Synthetic demo interactions are not actual user preferences.

If real application interactions are available, they are recorded
separately as live_app events.

The project must not describe synthetic demo results as
real-user validation.

TED editorial related-talk metadata is not user feedback and
is not used as ground truth in this evaluation.

## Generated Outputs

- module5_model_comparison.csv
- module5_per_user_metrics.csv
- module5_evaluation_report.json
- module5_precision_at_10.png
- module5_recall_at_10.png
- module5_ndcg_at_10.png
- module5_map_at_10.png
- module5_all_metrics_comparison.png
