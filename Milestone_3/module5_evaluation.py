"""Milestone 3 offline evaluation. Uses per-user holdout on positive synthetic demo events.
Run after Module 3/4 artifacts exist: python module5_evaluation.py
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data/interactions/demo_interactions.csv"
REAL = ROOT / "data/interactions/user_interactions.csv"

CAT = ROOT / "models/recommendation_catalog.csv"
MATRIX = ROOT / "models/content_recommender_matrix.npz"

REPORT = ROOT / "reports"
REPORT.mkdir(parents=True, exist_ok=True)

K = 10
SEED = 42


def dcg(relevance):
    relevance = np.asarray(relevance, dtype=float)
    discounts = np.log2(np.arange(2, len(relevance) + 2))
    return float(np.sum(relevance / discounts))


def metrics(recommended, relevant, k=K):
    recommended = list(recommended[:k])
    relevant = set(relevant)

    flags = np.array(
        [1 if item in relevant else 0 for item in recommended],
        dtype=float
    )

    precision = float(flags.sum() / k)

    recall = (
        float(flags.sum() / len(relevant))
        if relevant else 0.0
    )

    dcg_value = dcg(flags)
    ideal = dcg(np.ones(min(len(relevant), k)))
    ndcg = dcg_value / ideal if ideal else 0.0

    hits = 0
    average_precision = 0.0

    for rank, flag in enumerate(flags, start=1):
        if flag:
            hits += 1
            average_precision += hits / rank

    map_score = (
        average_precision / min(len(relevant), k)
        if relevant else 0.0
    )

    return precision, recall, ndcg, map_score


def load_interactions():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Demo interaction file not found: {DATA}"
        )

    events = pd.read_csv(DATA).fillna("")

    required_columns = [
        "user_id",
        "talk_id",
        "event_weight"
    ]

    for column in required_columns:
        if column not in events.columns:
            raise ValueError(
                f"Missing required column in interactions: {column}"
            )

    if "source" not in events.columns:
        events["source"] = "synthetic_demo"

    if REAL.exists() and REAL.stat().st_size > 20:
        real = pd.read_csv(REAL).fillna("")

        if not real.empty:
            for column in required_columns:
                if column not in real.columns:
                    raise ValueError(
                        f"Missing column in real interactions: {column}"
                    )

            real["source"] = "live_app"

            events = pd.concat(
                [events, real],
                ignore_index=True
            )

    events["user_id"] = events["user_id"].astype(str).str.strip()

    events["talk_id"] = pd.to_numeric(
        events["talk_id"],
        errors="coerce"
    )

    events["event_weight"] = pd.to_numeric(
        events["event_weight"],
        errors="coerce"
    )

    events = events.dropna(
        subset=["user_id", "talk_id", "event_weight"]
    )

    events = events[
        (events["user_id"] != "") &
        (events["talk_id"] >= 0)
    ].copy()

    return events


def scale_candidate_scores(scores, seen):
    scores = np.asarray(scores, dtype=float)

    candidate_mask = np.ones(
        len(scores),
        dtype=bool
    )

    if seen:
        candidate_mask[list(seen)] = False

    scaled = np.zeros_like(scores)
    candidate_scores = scores[candidate_mask]

    if len(candidate_scores) == 0:
        return scaled

    low = np.min(candidate_scores)
    high = np.max(candidate_scores)

    if high > low:
        scaled[candidate_mask] = (
            candidate_scores - low
        ) / (high - low)

    return scaled


def main():
    print("\nStarting Module 5 evaluation...\n")

    required_files = [DATA, CAT, MATRIX]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file missing: {file_path}\n"
                "Please run the earlier modules first."
            )

    catalog = pd.read_csv(CAT).fillna("").reset_index(drop=True)

    if catalog.empty:
        raise ValueError("Recommendation catalog is empty.")

    content = load_npz(MATRIX).tocsr()

    if content.shape[0] != len(catalog):
        raise ValueError(
            "Content matrix and recommendation catalog size mismatch. "
            f"Matrix rows: {content.shape[0]}, "
            f"Catalog rows: {len(catalog)}"
        )

    events = load_interactions()

    events = events[
        events["talk_id"] < len(catalog)
    ].copy()

    events["talk_id"] = events["talk_id"].astype(int)

    if events.empty:
        raise ValueError("No valid interaction records were found.")

    positives = events[
        events["event_weight"] > 0
    ].drop_duplicates(
        ["user_id", "talk_id"]
    )

    if positives.empty:
        raise ValueError(
            "No positive interactions available for evaluation."
        )

    train_parts = []
    test_by_user = {}

    for user, group in positives.groupby("user_id"):
        ids = group["talk_id"].to_numpy()

        if len(ids) >= 3:
            test_size = max(
                1,
                int(round(0.20 * len(ids)))
            )

            test_size = min(
                test_size,
                len(ids) - 1
            )

            train_ids, test_ids = train_test_split(
                ids,
                test_size=test_size,
                random_state=SEED
            )

        elif len(ids) == 2:
            train_ids = ids[:-1]
            test_ids = ids[-1:]

        else:
            train_ids = []
            test_ids = ids

        train_parts.extend(
            (str(user), int(item))
            for item in train_ids
        )

        test_by_user[str(user)] = set(
            map(int, test_ids)
        )

    if not train_parts:
        raise ValueError(
            "No training interactions available. "
            "More positive user interactions are required."
        )

    users = sorted(test_by_user.keys())

    user_index = {
        user: index
        for index, user in enumerate(users)
    }

    ui = csr_matrix(
        (
            np.ones(
                len(train_parts),
                dtype=np.float32
            ),
            (
                [
                    user_index[user]
                    for user, item in train_parts
                ],
                [
                    item
                    for user, item in train_parts
                ]
            )
        ),
        shape=(len(users), len(catalog))
    )

    item_sim = cosine_similarity(
        ui.T,
        dense_output=False
    ).tocsr()

    content_scores = []
    collab_scores = []
    hybrid_scores = []

    per_user_rows = []

    for user in users:
        train_items = np.array(
            [
                item
                for current_user, item in train_parts
                if current_user == user
            ],
            dtype=int
        )

        relevant = test_by_user[user]

        if len(train_items) == 0 or len(relevant) == 0:
            continue

        profile = np.asarray(
            content[train_items].mean(axis=0)
        ).ravel()

        cs = np.asarray(
            content @ profile
        ).ravel()

        cf = (
            ui[user_index[user]] @ item_sim
        ).toarray().ravel()

        seen = set(train_items.tolist())

        negative_items = events.loc[
            (
                events["user_id"] == user
            ) &
            (
                events["event_weight"] <= 0
            ),
            "talk_id"
        ].astype(int).tolist()

        seen.update(negative_items)

        content_normalized = scale_candidate_scores(
            cs,
            seen
        )

        collab_normalized = scale_candidate_scores(
            cf,
            seen
        )

        hybrid_normalized = (
            0.5 * content_normalized +
            0.5 * collab_normalized
        )

        model_scores = [
            (
                "Content-based",
                content_normalized,
                content_scores
            ),
            (
                "Collaborative",
                collab_normalized,
                collab_scores
            ),
            (
                "Hybrid (50/50)",
                hybrid_normalized,
                hybrid_scores
            )
        ]

        for model_name, scores, result_list in model_scores:
            order = np.argsort(-scores, kind='stable')

            order = [
                int(item)
                for item in order
                if item not in seen
            ][:K]

            values = metrics(order, relevant)
            result_list.append(values)

            per_user_rows.append({
                "user_id": user,
                "model": model_name,
                "precision_at_10": values[0],
                "recall_at_10": values[1],
                "ndcg_at_10": values[2],
                "map_at_10": values[3],
                "test_relevant_count": len(relevant)
            })

    names = [
        "Content-based",
        "Collaborative",
        "Hybrid (50/50)"
    ]

    metric_names = [
        "precision_at_10",
        "recall_at_10",
        "ndcg_at_10",
        "map_at_10"
    ]

    score_lists = [
        content_scores,
        collab_scores,
        hybrid_scores
    ]

    rows = []

    for name, values in zip(names, score_lists):
        if values:
            means = np.mean(
                np.asarray(values),
                axis=0
            )

            rows.append({
                "model": name,
                **dict(zip(metric_names, means)),
                "evaluated_users": len(values)
            })

    results = pd.DataFrame(rows)

    if results.empty:
        raise ValueError(
            "No users could be evaluated. "
            "Check that users have both training and test interactions."
        )

    results.to_csv(
        REPORT / "module5_model_comparison.csv",
        index=False
    )

    pd.DataFrame(per_user_rows).to_csv(
        REPORT / "module5_per_user_metrics.csv",
        index=False
    )

    best = (
        results.set_index("model")[metric_names]
        .mean(axis=1)
        .idxmax()
    )

    evaluated_users = int(
        results["evaluated_users"].max()
    )

    info = {
        "module": "5 Evaluation Metrics",

        "split": (
            "Per-user positive interaction holdout. "
            "80/20 split for users with at least 3 positive talks; "
            "two-interaction users use a 1/1 split; "
            "single-interaction users are not evaluated."
        ),

        "k": K,

        "users_evaluated": evaluated_users,

        "events_source": sorted(
            events["source"].astype(str).unique().tolist()
        ),

        "synthetic_demo_events_used": int(
            (events["source"] == "synthetic_demo").sum()
        ),

        "real_events_used": int(
            (events["source"] == "live_app").sum()
        ),

        "warning": (
            "Synthetic demo interactions are not real-user validation. "
            "These metrics demonstrate the evaluation pipeline. "
            "Real-user validation requires actual user interaction data."
        ),

        "metrics_definition": {
            "Precision@10": (
                "Relevant recommendations in top 10 divided by 10."
            ),
            "Recall@10": (
                "Relevant recommendations in top 10 divided by "
                "all held-out relevant talks."
            ),
            "NDCG@10": (
                "Rank-discounted relevance divided by ideal "
                "rank-discounted relevance."
            ),
            "MAP@10": (
                "Average precision at relevant ranks, normalized "
                "by min(relevant count, 10)."
            )
        },

        "highest_average_metric_model": best,

        "model_selection_note": (
            "Review all four metrics and interpretability. "
            "Do not claim real-user personalization validation "
            "from synthetic interactions."
        )
    }

    (REPORT / "module5_evaluation_report.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8"
    )

    for metric in metric_names:
        fig, ax = plt.subplots(figsize=(8, 4.8))

        ax.bar(
            results["model"],
            results[metric]
        )

        ax.set_title(
            metric.replace("_", " ").upper() +
            " comparison"
        )

        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=15)

        fig.tight_layout()

        fig.savefig(
            REPORT / f"module5_{metric}.png",
            dpi=160
        )

        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(results))
    width = 0.19

    for j, metric in enumerate(metric_names):
        label = (
            metric.replace("_at_10", "@10")
            .replace("_", " ")
            .upper()
        )

        ax.bar(
            x + (j - 1.5) * width,
            results[metric],
            width,
            label=label
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        results["model"],
        rotation=15
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")

    ax.set_title(
        "Milestone 3: Recommendation Model Comparison"
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        REPORT / "module5_all_metrics_comparison.png",
        dpi=160
    )

    plt.close(fig)

    table = results.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}"
    )

    report = f"""
# Milestone 3 â€” Module 5 Evaluation Report

## Summary

- Models evaluated: Content-based, Collaborative, and Hybrid.
- Top-N cutoff: {K}.
- Random seed: {SEED}.
- Users evaluated: {evaluated_users}.
- Highest average metric model: **{best}**.

This is a descriptive evaluation using the available interaction
records. It is not proof of real-user validation.

## Model Comparison

```text
{table}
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
reported metrics in this run is **{best}**.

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
"""

    (REPORT / "MILESTONE_3_EVALUATION_REPORT.md").write_text(
        report,
        encoding="utf-8"
    )

    print("\nEvaluation completed successfully!")

    print("\nModel comparison:")
    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nBest average metric model:", best)
    print("\nUsers evaluated:", evaluated_users)

    print("\nReports and charts saved in:")
    print(REPORT)

    print(
        "\nImportant: Synthetic demo data is not "
        "real-user validation."
    )


if __name__ == "__main__":
    main()

