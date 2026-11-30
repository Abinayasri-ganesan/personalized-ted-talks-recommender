# Module 6 — Deployment Guide

## 1. Prerequisites
- Python 3.10 or newer (use the same Python environment that successfully runs the Milestone 3 project).
- The completed Milestone 3 package, including `models/`, `data/`, `module4_recommender.py`, and `module4_collaborative.py`.
- Internet access only for installing packages and, if chosen, hosting the app.

## 2. Expected project layout

```text
ted_talks_recommender_package/
├── app.py
├── module4_recommender.py
├── module4_collaborative.py
├── data/
│   ├── processed/
│   │   └── processed_ted_talks.csv
│   └── interactions/
│       ├── demo_interactions.csv
│       └── user_interactions.csv
├── models/
│   ├── recommendation_catalog.csv
│   ├── tags_tfidf_matrix.npz
│   ├── tags_tfidf_vectorizer.joblib
│   ├── content_recommender_matrix.npz
│   ├── content_recommender_vectorizer.joblib
│   ├── user_item_interaction_matrix.npz
│   └── collaborative_item_similarity.npz
├── docs/
└── presentation/
```

Some projects may contain additional model files. Do not delete or rename existing artifacts to match this example; update the paths in `app.py` if your actual names differ.

## 3. Install and run locally (Windows PowerShell)

Open PowerShell in the `ted_talks_recommender_package` directory:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-milestone4.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, run this once in the current terminal:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
Then activate the environment again.

Streamlit normally opens `http://localhost:8501`. If the browser does not open automatically, paste that address into your browser.

## 4. App workflows
1. **Similar to a TED Talk:** choose a previously liked/familiar talk; Module 4's content recommender returns similar talks.
2. **Based on tags:** select tags or type comma-separated interests; the saved tag TF-IDF vectorizer and matrix rank catalog talks.
3. **Personalized user profile:** enter a user ID supported by the collaborative model; Module 4 returns recommendations and filters previously engaged items according to its implementation.

The number of results can be selected in the sidebar. Each result shows title, speaker, tags, description, link when present, and a score when returned by the model.

## 5. Troubleshooting
- **`ModuleNotFoundError: streamlit`:** activate the intended environment and install the requirements file.
- **`No module named module4_recommender`:** run Streamlit from the package directory containing `module4_recommender.py`.
- **Missing model/catalog:** check the `models/` and `data/processed/` folders and update the candidate paths in `app.py`.
- **No recommendations for tags:** use tags that exist in the saved tag vocabulary and confirm that the matrix row order matches the recommendation catalog.
- **Wrong Python interpreter:** in VS Code choose `Python: Select Interpreter` and select `.venv`.
- **Port already in use:** run `python -m streamlit run app.py --server.port 8502`.

## 6. Capture required screenshots
After running the app, capture:
- Home page and sidebar
- Similar-talk recommendations
- Tag-based recommendations
- Personalized user recommendations (label demo data accurately)
- Any error-free app/about panel

Save PNG files in `docs/screenshots/`. Do not claim screenshots are included until you capture them from your running app; this ZIP includes a checklist, not fabricated screenshots.

## 7. Deploy to Streamlit Community Cloud (optional)
1. Push the complete project to a Git repository that you are permitted to make accessible to the hosting service.
2. Ensure the repository contains the app, required Python modules, data files, and model artifacts (or a secure, documented artifact-download step).
3. In Streamlit Community Cloud, create an app from the repository, select the correct branch, set the main file path to `ted_talks_recommender_package/app.py` (or `app.py` if the package folder is the repository root).
4. Add dependencies from `requirements-milestone4.txt` to the deployment requirements file expected by the host. If deploying from the package root, rename/copy it to `requirements.txt`.
5. Deploy and test all three workflows. Never commit secrets or private user interaction data.
6. Record the deployed URL, deployment date, Python version, and any environment variables in your final report.

## 8. Deployment evidence
Record:
- Python and Streamlit versions
- Installation and run commands
- Host/platform and deployment URL (if hosted)
- Screenshots listed above
- Any limitations, including synthetic demo interaction data
