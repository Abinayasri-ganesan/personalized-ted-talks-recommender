# TED Talks Recommendation — Dataset + Preprocessing

## Included
- `data/ted_main.csv` — TED Talk metadata
- `data/transcripts.csv` — transcript text and URLs
- `preprocess.py` — validates, joins, cleans, and saves the processed dataset
- `requirements.txt` — Python dependencies

## Setup
Use Python 3.10+.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages and run preprocessing:

```bash
pip install -r requirements.txt
python preprocess.py
```

The processed file will be written to:
`data/processed/processed_ted_talks.csv`

## Important
This is the preprocessing stage only; it does not train a recommender yet.
Before using TED transcripts in an ML workflow, check the dataset's terms and
TED's current usage policy and obtain any separate permission required.
