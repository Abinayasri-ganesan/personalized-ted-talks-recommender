"""Collaborative filtering from implicit interactions.
Run: python module4_collaborative.py
Synthetic demo interactions are used only to make the example runnable; real app events are logged separately.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, save_npz
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent

CAT = ROOT / "models/recommendation_catalog.csv"

DEMO = ROOT / "data/interactions/demo_interactions.csv"

REAL = ROOT / "data/interactions/user_interactions.csv"

OUT = ROOT / "models"

REPORTS = ROOT / "reports"

OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


EVENT_WEIGHTS = {
    "view": 1.0,
    "like": 3.0,
    "save": 2.5,
    "dislike": -2.0
}


def load_events(include_demo=True):

    frames = []

    paths = ([DEMO] if include_demo else []) + [REAL]

    for path in paths:

        if path.exists():

            d = pd.read_csv(path)

            if not d.empty:
                frames.append(d)

    if not frames:

        return pd.DataFrame(
            columns=[
                "user_id",
                "talk_id",
                "event_type",
                "event_weight",
                "source"
            ]
        )

    d = pd.concat(
        frames,
        ignore_index=True
    ).fillna('')

    # Ensure consistent user ID datatype
    if "user_id" not in d.columns:
        raise ValueError("Interaction data must contain user_id.")

    d["user_id"] = d["user_id"].astype(str)

    # Convert talk IDs and event weights
    d["talk_id"] = pd.to_numeric(
        d["talk_id"],
        errors="coerce"
    )

    d["event_weight"] = pd.to_numeric(
        d["event_weight"],
        errors="coerce"
    )

    # Remove invalid records
    d = d.dropna(
        subset=["talk_id", "event_weight"]
    )

    d = d[
        (d["user_id"].str.strip() != "") &
        (d["user_id"].str.lower() != "nan")
    ]

    d["talk_id"] = d["talk_id"].astype(int)

    return d


def train(include_demo=True):

    if not CAT.exists():
        raise FileNotFoundError(
            f"Missing recommendation catalog: {CAT}. "
            "Run recommender.py first."
        )

    catalog = pd.read_csv(CAT).fillna('')

    if catalog.empty:
        raise ValueError("Recommendation catalog is empty.")

    events = load_events(include_demo)

    if events.empty:
        raise ValueError(
            "No interaction events found. "
            "Add app events or restore demo_interactions.csv."
        )

    # Keep only valid talk IDs
    events = events[
        (events.talk_id >= 0) &
        (events.talk_id < len(catalog))
    ].copy()

    if events.empty:
        raise ValueError(
            "No valid interaction records found."
        )

    # Aggregate repeated events by user and talk
    agg = events.groupby(
        ["user_id", "talk_id"],
        as_index=False
    )["event_weight"].sum()

    # Create user indexing
    users = sorted(
        events["user_id"].unique()
    )

    user_idx = {
        user: i
        for i, user in enumerate(users)
    }

    # Create sparse user-item matrix
    rr = agg["user_id"].map(
        user_idx
    ).to_numpy()

    cc = agg["talk_id"].to_numpy()

    vv = agg["event_weight"].to_numpy(
        dtype=np.float32
    )

    ui = csr_matrix(
        (vv, (rr, cc)),
        shape=(len(users), len(catalog)),
        dtype=np.float32
    )

    item_user = ui.T.tocsr()

    # Calculate sparse item-item cosine similarity
    sim = cosine_similarity(
        item_user.astype(np.float64),
        dense_output=False
    ).tocsr()

    # Save matrices
    save_npz(
        OUT / "user_item_interaction_matrix.npz",
        ui,
        compressed=True
    )

    save_npz(
        OUT / "collaborative_item_similarity.npz",
        sim,
        compressed=True
    )

    # Save user index
    pd.DataFrame({
        "user_index": range(len(users)),
        "user_id": users
    }).to_csv(
        OUT / "user_index.csv",
        index=False
    )

    # Generate summary
    summary = {

        "model": "Implicit-feedback item-item collaborative filtering",

        "users": len(users),

        "talks": len(catalog),

        "aggregated_user_talk_pairs": int(ui.nnz),

        "raw_events": int(len(events)),

        "synthetic_demo_events": int(
            (events["source"] == "synthetic_demo").sum()
        ) if "source" in events.columns else 0,

        "real_user_events": int(
            (events["source"] == "live_app").sum()
        ) if "source" in events.columns else 0,

        "matrix_shape": list(ui.shape),

        "matrix_format": "SciPy CSR sparse matrix (.npz)",

        "event_weights": EVENT_WEIGHTS,

        "demo_data_included": include_demo,

        "important_note": (
            "Synthetic demo interactions are not real-user validation. "
            "Real application events are stored separately and included "
            "when available."
        )
    }

    (
        REPORTS / "collaborative_filtering_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nCollaborative filtering training completed!")

    print(
        json.dumps(summary, indent=2)
    )

    return ui, sim, users, catalog


def recommend_for_user(
    user_id,
    top_n=10,
    include_demo=True
):

    """
    Recommend TED Talks using item-item collaborative filtering.

    Falls back to an empty DataFrame when the user
    has no interaction history.
    """

    catalog = pd.read_csv(CAT).fillna('')

    events = load_events(include_demo)

    events = events[
        (events.talk_id >= 0) &
        (events.talk_id < len(catalog))
    ]

    user_id = str(user_id)

    # Check whether the user has interaction history
    if (
        events.empty or
        user_id not in set(events.user_id)
    ):

        print(
            f"No interaction history found for user {user_id}."
        )

        return pd.DataFrame()

    # Train using the selected data source
    ui, sim, users, catalog = train(
        include_demo=include_demo
    )

    user_i = users.index(user_id)

    profile = ui.getrow(user_i)

    # Calculate recommendation scores
    scores = profile @ sim

    scores = np.asarray(
        scores.toarray()
    ).ravel()

    # Exclude already interacted talks
    seen = set(
        events.loc[
            events.user_id == user_id,
            "talk_id"
        ].astype(int).tolist()
    )

    if seen:
        scores[list(seen)] = -np.inf

    if not np.isfinite(scores).any():

        return pd.DataFrame()

    # Select top recommendations
    top_n = max(1, int(top_n))

    ids = np.argsort(-scores)[:top_n]

    ids = [
        i for i in ids
        if np.isfinite(scores[i])
    ]

    result = catalog.iloc[ids].copy()

    result.insert(
        0,
        "collaborative_score",
        scores[ids]
    )

    return result.reset_index(drop=True)


if __name__ == "__main__":

    train(include_demo=True)
