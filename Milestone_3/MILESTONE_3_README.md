# Milestone 3 — Week 5–6: Module 5 Evaluation Metrics

This package continues the TED Talks recommendation project from Milestone 2 and adds Module 5.

## Run
1. Extract this ZIP.
2. Open terminal in `ted_talks_recommender_package`.
3. Install dependencies: `python -m pip install -r requirements.txt`
4. Run evaluation: `python module5_evaluation.py`
5. Review outputs under `reports/`.

## Module 5 deliverables
- Precision@10, Recall@10, NDCG@10, MAP@10
- Content-based vs collaborative vs 50/50 hybrid comparison table
- Per-user metrics CSV and JSON report
- Individual metric plots and combined comparison plot
- Trade-off analysis and provisional model-selection rationale

## Important data honesty note
The included `demo_interactions.csv` contains synthetic bootstrap events. Metrics based on it demonstrate the evaluation workflow and must not be presented as real-user validation. The evaluator will also include live events in `user_interactions.csv` when present and will report sources/counts. Collect real events and rerun for stronger validation.

## Included prior milestones
Milestone 1 and Milestone 2 files remain included. This ZIP adds Module 5 code and reports; it does not claim to complete Milestone 4 deployment or presentation.
