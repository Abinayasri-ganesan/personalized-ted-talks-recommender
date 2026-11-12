"""Module 3: TF-IDF feature engineering for TED Talks.
Run: python module3_features.py
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import save_npz
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed/processed_ted_talks.csv"
OUT = ROOT / "models"
REPORTS = ROOT / "reports"

OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def main():

    if not DATA.exists():
        raise FileNotFoundError(
            f"Missing {DATA}. Run preprocess.py first."
        )

    df = pd.read_csv(DATA).fillna("")

    if "combined_features" not in df:
        raise ValueError(
            "processed dataset must contain combined_features"
        )

    texts = df["combined_features"].astype(str)

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )

    matrix = vectorizer.fit_transform(texts)

    # Sparse cosine similarity
    similarity = cosine_similarity(
        matrix, dense_output=False
    ).tocsr()

    # Save vectorizer and matrices
    joblib.dump(
        vectorizer,
        OUT / "tfidf_vectorizer.joblib",
        compress=3
    )

    save_npz(
        OUT / "talk_tfidf_matrix.npz",
        matrix,
        compressed=True
    )

    save_npz(
        OUT / "content_similarity_matrix.npz",
        similarity,
        compressed=True
    )

    # Save talk metadata
    metadata_cols = [
        c for c in [
            "name", "title", "main_speaker",
            "speaker_occupation", "tags_text",
            "description", "url", "views", "duration"
        ] if c in df
    ]

    df[metadata_cols].to_csv(
        OUT / "talk_metadata.csv",
        index=False
    )

    # Separate tags vectorization
    tags = (
        df["tags_text"].astype(str)
        if "tags_text" in df
        else pd.Series([""] * len(df))
    )

    tag_vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=3000,
        ngram_range=(1, 2),
        min_df=1,
        dtype=np.float32
    )

    tag_matrix = tag_vectorizer.fit_transform(tags)

    joblib.dump(
        tag_vectorizer,
        OUT / "tags_tfidf_vectorizer.joblib",
        compress=3
    )

    save_npz(
        OUT / "tags_tfidf_matrix.npz",
        tag_matrix,
        compressed=True
    )

    # Identify top TF-IDF terms
    terms = vectorizer.get_feature_names_out()

    mean_weights = np.asarray(
        matrix.mean(axis=0)
    ).ravel()

    top = sorted(
        zip(terms, mean_weights),
        key=lambda x: x[1],
        reverse=True
    )[:30]

    top_df = pd.DataFrame(
        top,
        columns=["term", "mean_tfidf_weight"]
    )

    top_df.to_csv(
        REPORTS / "top_tfidf_terms.csv",
        index=False
    )

    # Top 20 TF-IDF terms visualization
    plot_df = top_df.head(20).sort_values(
        "mean_tfidf_weight"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_df["term"],
        plot_df["mean_tfidf_weight"]
    )

    plt.xlabel("Mean TF-IDF weight")
    plt.ylabel("Term / n-gram")
    plt.title("Top 20 Terms by Mean TF-IDF Weight")

    plt.tight_layout()

    plt.savefig(
        REPORTS / "top_tfidf_terms.png",
        dpi=160
    )

    plt.close()

    # Content similarity visualization
    sample_n = min(30, similarity.shape[0])

    sample_similarity = similarity[
        :sample_n, :sample_n
    ].toarray()

    plt.figure(figsize=(8, 7))

    plt.imshow(
        sample_similarity,
        aspect="auto",
        interpolation="nearest"
    )

    plt.colorbar(label="Cosine similarity")
    plt.xlabel("Talk index (sample)")
    plt.ylabel("Talk index (sample)")

    plt.title(
        f"Content Similarity Matrix (first {sample_n} talks)"
    )

    plt.tight_layout()

    plt.savefig(
        REPORTS / "content_similarity_sample.png",
        dpi=160
    )

    plt.close()

    # Module 3 summary
    summary = {
        "module": "3 - Feature Engineering and Vectorization",

        "documents": int(matrix.shape[0]),

        "text_features": int(matrix.shape[1]),

        "nonzero_tfidf_values": int(matrix.nnz),

        "similarity_shape": list(similarity.shape),

        "similarity_storage": "SciPy sparse CSR (.npz)",

        "interpretability_outputs": [
            "reports/top_tfidf_terms.csv",
            "reports/top_tfidf_terms.png",
            "reports/content_similarity_sample.png"
        ],

        "tfidf_parameters": {
            "max_features": 10000,
            "ngram_range": [1, 2],
            "min_df": 2,
            "stop_words": "english",
            "sublinear_tf": True,
            "norm": "l2",
            "dtype": "float32"
        },

        "tags_vectorizer": {
            "max_features": 3000,
            "ngram_range": [1, 2],
            "min_df": 1
        },

        "collaborative_filtering":
            "No real user-item history in source dataset; "
            "separate Module 4 script demonstrates the workflow "
            "with clearly labelled synthetic events."
    }

    (
        REPORTS / "module3_feature_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    # Final output
    print("Module 3 completed")

    print(
        f"Talks: {matrix.shape[0]:,}; "
        f"TF-IDF features: {matrix.shape[1]:,}; "
        f"nonzero values: {matrix.nnz:,}"
    )

    print(f"Saved models and sparse matrices to: {OUT}")


if __name__ == "__main__":
    main()
