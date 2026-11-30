"""Run from ted_talks_recommender_package: python smoke_check_milestone4.py"""
from pathlib import Path
root = Path(__file__).resolve().parent
checks = [
    root / "app.py",
    root / "module4_recommender.py",
    root / "module4_collaborative.py",
    root / "models" / "recommendation_catalog.csv",
    root / "models" / "tags_tfidf_matrix.npz",
    root / "models" / "tags_tfidf_vectorizer.joblib",
]
for path in checks:
    print(("OK   " if path.exists() else "MISS ") + str(path.relative_to(root)))
