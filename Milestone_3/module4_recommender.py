"""Module 4: content-based recommendation engine and offline proxy evaluation.
Run: python module4_recommender.py
"""

"""Module 4: Optimized content-based recommendation engine."""

from pathlib import Path
import ast
import json
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from scipy.sparse import save_npz
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed/processed_ted_talks.csv"
OUT = ROOT / "models"
REPORTS = ROOT / "reports"

OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

MAX_FEATURES = 5000
K = 10


def norm_title(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def related_titles(value):
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, list):
            return {
                norm_title(item.get("title", ""))
                for item in parsed
                if isinstance(item, dict) and item.get("title")
            }
    except (ValueError, SyntaxError, TypeError):
        pass
    return set()


def dcg(relevances):
    return sum(
        rel / np.log2(i + 2)
        for i, rel in enumerate(relevances)
    )


def make_vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=MAX_FEATURES,
        ngram_range=(1, 1),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float64
    )


def main():

    if not DATA.exists():
        raise FileNotFoundError(
            f"Missing {DATA}. Run preprocess.py first."
        )

    print("Loading TED Talks dataset...")

    df = pd.read_csv(DATA).fillna("").reset_index(drop=True)

    if len(df) < 5:
        raise ValueError("At least five talks are required.")

    features = df["combined_features"].astype(str)

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.2,
        random_state=42
    )

    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    print("Generating evaluation TF-IDF matrix...")

    eval_vectorizer = make_vectorizer()

    train_matrix = eval_vectorizer.fit_transform(
        train["combined_features"].astype(str)
    )

    test_matrix = eval_vectorizer.transform(
        test["combined_features"].astype(str)
    )

    print("Calculating content similarities...")

    with threadpool_limits(limits=2):
        sims = (test_matrix @ train_matrix.T).tocsr()

    train_titles = [
        norm_title(x) for x in train["name"].astype(str)
    ]

    title_to_indices = {}

    for i, row in train.iterrows():
        for col in ("name", "title"):
            title = norm_title(row.get(col, ""))

            if title:
                title_to_indices.setdefault(
                    title, set()
                ).add(i)

    p_vals = []
    r_vals = []
    ndcg_vals = []
    evaluated = 0

    print("Evaluating recommendations...")

    for row_i, (_, talk) in enumerate(test.iterrows()):

        relevant_titles = related_titles(
            talk.get("related_talks", "")
        )

        relevant = set()

        for title in relevant_titles:
            relevant.update(
                title_to_indices.get(title, set())
            )

        if not relevant:
            continue

        row_scores = sims.getrow(row_i).toarray().ravel()

        order = np.argsort(-row_scores)

        order = [
            int(i)
            for i in order
            if train_titles[int(i)] != norm_title(
                talk.get("name", "")
            )
        ][:K]

        rel = [
            1 if i in relevant else 0
            for i in order
        ]

        hits = sum(rel)

        p_vals.append(hits / K)
        r_vals.append(hits / len(relevant))

        ideal = sorted(rel, reverse=True)

        ndcg_vals.append(
            dcg(rel) / dcg(ideal)
            if dcg(ideal) else 0.0
        )

        evaluated += 1

    metrics = {
        "evaluation": "20% held-out talks; related_talks metadata proxy",
        "random_state": 42,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "k": K,
        "test_talks_with_matching_related_talks": evaluated,
        "precision_at_10": float(np.mean(p_vals)) if p_vals else None,
        "recall_at_10": float(np.mean(r_vals)) if r_vals else None,
        "ndcg_at_10": float(np.mean(ndcg_vals)) if ndcg_vals else None,
        "limitations": (
            "related_talks is editorial metadata, not real user feedback."
        )
    }

    pd.DataFrame({
        "row_index": train_idx,
        "split": "train"
    }).to_csv(
        REPORTS / "train_test_split.csv",
        index=False
    )

    pd.DataFrame({
        "row_index": test_idx,
        "split": "test"
    }).to_csv(
        REPORTS / "test_indices.csv",
        index=False
    )

    (
        REPORTS / "module4_offline_evaluation.json"
    ).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print("Generating final recommendation matrix...")

    final_vectorizer = make_vectorizer()

    full_matrix = final_vectorizer.fit_transform(features)

    joblib.dump(
        final_vectorizer,
        OUT / "content_recommender_vectorizer.joblib",
        compress=3
    )

    save_npz(
        OUT / "content_recommender_matrix.npz",
        full_matrix.tocsr(),
        compressed=True
    )

    metadata = df[
        [
            c for c in [
                "name", "title", "main_speaker",
                "speaker_occupation", "tags_text",
                "description", "url", "views", "duration"
            ]
            if c in df.columns
        ]
    ].copy()

    metadata.to_csv(
        OUT / "recommendation_catalog.csv",
        index=False
    )

    joblib.dump(
        {
            "model_type": "TF-IDF content-based recommender",
            "top_n_default": 10,
            "vectorizer_file": "content_recommender_vectorizer.joblib",
            "matrix_file": "content_recommender_matrix.npz",
            "catalog_file": "recommendation_catalog.csv",
            "similarity": "cosine similarity",
            "training_rows": int(len(df)),
            "user_item_matrix": (
                "user_item_interaction_matrix.npz "
                "(built by module4_collaborative.py)"
            ),
            "collaborative_filtering_status": (
                "Separate implicit-feedback model"
            )
        },
        OUT / "recommendation_model_info.joblib",
        compress=3
    )

    print("\nModule 4 completed successfully!")
    print(f"Training rows: {len(train):,}")
    print(f"Testing rows: {len(test):,}")
    print(f"Evaluated talks: {evaluated:,}")
    print(
        "Offline proxy metrics:",
        json.dumps(metrics, indent=2)
    )
    print(f"Saved artifacts to: {OUT}")


def recommend_talks(talk_title, top_n=10):

    catalog = pd.read_csv(
        OUT / "recommendation_catalog.csv"
    ).fillna("")

    vectorizer = joblib.load(
        OUT / "content_recommender_vectorizer.joblib"
    )

    from scipy.sparse import load_npz

    matrix = load_npz(
        OUT / "content_recommender_matrix.npz"
    )

    names = catalog["name"].astype(str)

    matches = np.flatnonzero(
        names.str.casefold().to_numpy()
        == str(talk_title).casefold()
    )

    if len(matches) == 0:
        raise ValueError(
            f"Talk title not found: {talk_title}"
        )

    idx = int(matches[0])

    scores = cosine_similarity(
        matrix[idx], matrix, dense_output=True
    ).ravel()

    scores[idx] = -1

    top = np.argsort(-scores)[:max(1, int(top_n))]

    result = catalog.iloc[top].copy()

    result.insert(
        0, "similarity_score", scores[top]
    )

    return result.reset_index(drop=True)


if __name__ == "__main__":
    main()
