# TED Talks Recommendation — Dataset + Preprocessing

## Included

* `data/ted\_main.csv` — TED Talk metadata
* `data/transcripts.csv` — transcript text and URLs
* `preprocess.py` — validates, joins, cleans, and saves the processed dataset
* `requirements.txt` — Python dependencies

## Setup

Use Python 3.10+.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\\Scripts\\activate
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
`data/processed/processed\_ted\_talks.csv`

## Important

This is the preprocessing stage only; it does not train a recommender yet.
Before using TED transcripts in an ML workflow, check the dataset's terms and
TED's current usage policy and obtain any separate permission required.

TED Talks Recommender System

1. Project Overview

The TED Talks Recommender System is a Python-based project designed to work with TED Talks data and support the development of a personalized talk recommendation system.

The project includes data preprocessing scripts and TED Talks datasets that can be used to prepare the data for recommendation tasks.

2. Objectives
* Explore and process TED Talks dataset information.
* Prepare talk data for recommendation.
* Develop a system to help users discover relevant TED Talks.
* Build a foundation for personalized recommendations based on user interests.
3. Project Structure

personalized-ted-talks-recommender/
│
├── data/
│   ├── ted\_main.csv
│   ├── transcripts.csv
│   └── processed/
│
├── preprocess.py
├── recommend.py
├── requirements.txt
└── README.md

4. Technologies Used
* Python
* Pandas and other Python libraries listed in "requirements.txt"
* CSV datasets
* Git and GitHub for version control
5. Dataset Description
* ted\_main.csv: Contains TED Talks metadata.
* transcripts.csv: Contains transcript data associated with TED Talks.
* processed/: Intended to store processed data generated during preprocessing.
6. Installation

Clone the repository:

git clone https://github.com/springboardmentor620-ai/personalized-ted-talks-recommender.git

Navigate to the project directory:

cd personalized-ted-talks-recommender

Install the required Python packages:

pip install -r requirements.txt

7. Running the Project

Run the preprocessing script:

python preprocess.py

This script is intended to prepare the dataset for further analysis and recommendation tasks.

The recommendation functionality can be implemented and run through "recommend.py" once its recommendation logic is completed.

8. Future Enhancements
* Implement personalized recommendation algorithms.
* Improve recommendations using talk topics and transcript content.
* Evaluate recommendation relevance.
* Develop a user-friendly interface.
9. Author

Abinayasri

GitHub: "@abinayasri-ganesan" (https://github.com/abinayasri-ganesan)

10. License

Refer to the repository's "LICENSE" file for licensing information.

