# User interaction data

- `demo_interactions.csv` contains **synthetic demonstration events**, not real user behavior. It makes the collaborative-filtering workflow reproducible before users interact with the app.
- `user_interactions.csv` is the live event log. The Streamlit app appends real sessions here when a user submits a view/like/save/dislike event.
- Each row uses the catalog row index as `talk_id`; this is an internal ID stable for the included catalog, not a TED website ID.
- Event weights: view=1, like=3, save=2.5, dislike=-2. These are configurable implicit-feedback weights, not explicit star ratings.
- For honest evaluation, report results on real interactions separately once enough real events have accumulated; demo events must not be described as real user data.
