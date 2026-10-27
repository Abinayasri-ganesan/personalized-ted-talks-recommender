# TED Talks EDA and Data Quality Summary

## Dataset sizes
- ted_main.csv: 2,550 rows × 17 columns
- transcripts.csv: 2,467 rows × 2 columns
- processed_ted_talks.csv: 2,550 rows × 21 columns

## Quality checks
- Exact duplicate rows in ted_main.csv: 0
- Exact duplicate rows in transcripts.csv: 3
- Per-column missing values: see `missing_values_ted_main.csv`.
- Top tags: see `top_tags.csv`.

## Visualizations
- `eda/plots/talk_length_distribution.png` — duration distribution when duration is available.
- `eda/plots/tag_frequency.png` — top 20 tags.

## Interpretation notes
- TED metadata duration is treated as seconds and displayed in minutes.
- Missing transcript records are not silently invented; unmatched records are retained with empty transcript text by the preprocessing pipeline.
- Review missing values and empty text fields before model training.
