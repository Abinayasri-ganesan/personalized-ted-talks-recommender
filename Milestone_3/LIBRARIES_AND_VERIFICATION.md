# Libraries and verification — Milestone 2

## Python libraries
Install the dependencies from the project root with:

```bash
python -m pip install -r requirements.txt
```

The requirements file includes: pandas, numpy, scikit-learn, matplotlib, scipy, joblib, threadpoolctl, and streamlit. These are installed by pip; the ZIP intentionally contains source code and requirements rather than a copy of every third-party library.

## Run order

```bash
python preprocess.py
python eda/eda.py
python module3_features.py
python module4_recommender.py
python module4_collaborative.py
streamlit run app.py
```

Preprocessing and EDA are included for reproducibility. The processed dataset and EDA outputs are also included in the archive.

## What was checked when packaging
- ZIP archive integrity.
- Python syntax compilation for preprocess.py, module3_features.py, module4_recommender.py, module4_collaborative.py, and app.py.
- Module 3 execution on the included processed dataset (2,550 talks; 10,000 TF-IDF features).
- Module 4 content recommender execution and held-out proxy evaluation (80/20 split, random_state 42).
- Module 4 collaborative workflow execution (80 synthetic demo users; 2,550 talks; 998 aggregated user-talk pairs).

Streamlit was not installed in the packaging environment, so the app's syntax was checked but a live browser session was not run here. Install requirements and run `streamlit run app.py` on your computer before submission.

## Important data limitation
The included collaborative demo interactions are synthetic and only demonstrate the workflow. They are not genuine user feedback. The app stores actual user-submitted events in `data/interactions/user_interactions.csv`. Report the evaluation results as metadata-proxy/demo results, not real-user validation.
