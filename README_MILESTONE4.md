# Milestone 4 — Modules 6 and 7

This is an **add-on package** for the existing `ted_talks_recommender_package` from Milestone 3. It is designed to be copied into that existing package so the trained models, data, and Module 4 recommender code remain in place.

## Included
- `app.py` — Streamlit application (Module 6)
- `requirements-milestone4.txt` — additional/runtime dependencies
- `docs/DEPLOYMENT_GUIDE.md` — local and hosted deployment instructions
- `docs/PROJECT_DOCUMENTATION.md` — consolidated documentation template for Modules 1–7
- `docs/PRESENTATION_OUTLINE.md` — slide-by-slide presentation content
- `docs/screenshots/README.md` — required screenshot capture checklist
- `presentation/Milestone4_Project_Presentation.pptx` — editable presentation starter

## Install into your existing project
1. Extract this ZIP.
2. Copy the contents of `ted_talks_recommender_package` into your existing folder with the same name. Allow `app.py`, `docs`, `presentation`, and `.streamlit` to be added. Do not overwrite your existing Module 3/4 Python files or model artifacts.
3. Open a terminal in the existing `ted_talks_recommender_package` folder.
4. Install dependencies: `python -m pip install -r requirements-milestone4.txt`
5. Start the app: `python -m streamlit run app.py`

The app expects the existing Module 4 APIs:
- `module4_recommender.recommend_talks(talk_title, top_n=10)`
- `module4_collaborative.recommend_for_user(user_id, top_n=10, include_demo=True)`

It also uses `models/tags_tfidf_matrix.npz`, `models/tags_tfidf_vectorizer.joblib`, and `models/recommendation_catalog.csv` for tag-driven recommendations. If your Milestone 3 filenames differ, adjust the paths at the top of `app.py`.

**Important:** the app is an integration layer, not a replacement for your Milestone 3 model files. The collaborative demo interactions described in the project are synthetic; clearly label them in your report and presentation.
