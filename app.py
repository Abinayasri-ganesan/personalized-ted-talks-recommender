"""
Milestone 4 — Module 6: Streamlit deployment interface.
Place this file in ted_talks_recommender_package/ and run:
    streamlit run app.py
"""
import hashlib
import hmac
import secrets
import sqlite3
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


APP_DIR = Path(__file__).resolve().parent

PROJECT_CANDIDATES = [
    APP_DIR,
    Path.home() / "OneDrive" / "Desktop" / "Microsoft Copilot Chat Files" / "ted_talks_milestone_3_completed" / "ted_talks_recommender_package",
    Path.home() / "OneDrive" / "Microsoft Copilot Chat Files" / "ted_talks_milestone_3_completed" / "ted_talks_recommender_package",
]

PROJECT_ROOT = next(
    (
        path for path in PROJECT_CANDIDATES
        if (path / "models" / "recommendation_catalog.csv").exists()
    ),
    APP_DIR
)

MODELS_DIR = PROJECT_ROOT / "models"
CATALOG_PATH = MODELS_DIR / "recommendation_catalog.csv"
TAGS_MATRIX_PATH = MODELS_DIR / "tags_tfidf_matrix.npz"
TAGS_VECTORIZER_PATH = MODELS_DIR / "tags_tfidf_vectorizer.joblib"
DATABASE_PATH = APP_DIR / "ted_talks_users.db"

DEMO_USER_ID = "ted_user"
DEMO_PASSWORD = "Ted@123"

sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="TED Talks | Discover Ideas",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)


def apply_theme(theme="Light"):
    if theme == "Dark":
        page = "#101827"
        panel = "#1B293B"
        soft = "#243449"
        text = "#F1F5F9"
        muted = "#A8B5C7"
        border = "#334155"
        heading = "#DCE8CF"
        input_bg = "#243449"
        hero_text = "#FFFFFF"
    else:
        page = "#f5f4ec"
        panel = "#fffef9"
        soft = "#e9ecdf"
        text = "#30392b"
        muted = "#737b68"
        border = "#dce1d1"
        heading = "#35452b"
        input_bg = "#fffef9"
        hero_text = "#FFFFFF"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

        #MainMenu {{
            visibility: hidden !important;
        }}

        [data-testid="stAppDeployButton"] {{
            display: none !important;
        }}

        :root {{
            --page: {page};
            --panel: {panel};
            --panel-soft: {soft};
            --olive: #596b3f;
            --olive-dark: #35452b;
            --sage: #a7b48b;
            --gold: #b99b59;
            --text: {text};
            --muted: {muted};
            --border: {border};
        }}

        html, body, [class*="css"] {{
            font-family: 'DM Sans', sans-serif;
        }}

        .stApp {{
            background: {page} !important;
            color: {text} !important;
        }}

        [data-testid="stHeader"] {{
            background: {page} !important;
        }}

        [data-testid="stSidebar"] {{
            background: {soft} !important;
            border-right: 1px solid {border};
        }}

        [data-testid="stSidebar"] * {{
            color: {text} !important;
        }}

        h1, h2, h3 {{
            font-family: 'Manrope', sans-serif;
            color: {heading} !important;
            letter-spacing: -.025em;
        }}

        p, label, li {{
            color: {text};
        }}

        .hero {{
            padding: 2.3rem 2.4rem;
            border: 1px solid #78865c;
            border-radius: 24px;
            background: linear-gradient(115deg, #35472d 0%, #596b3f 55%, #78865c 100%);
            box-shadow: 0 16px 38px rgba(54, 69, 43, .13);
            margin-bottom: 1.6rem;
        }}

        .hero-kicker {{
            color: #e5d6a9;
            text-transform: uppercase;
            letter-spacing: .17em;
            font-size: .76rem;
            font-weight: 700;
            margin-bottom: .65rem;
        }}

        .hero h1 {{
            color: {hero_text} !important;
            font-size: clamp(2rem, 4vw, 3rem);
            line-height: 1.12;
            margin: 0;
        }}

        .hero p {{
            color: #edf0e3 !important;
            font-size: 1.04rem;
            margin: .85rem 0 0;
        }}

        .auth-panel {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 22px;
            padding: 1.5rem;
            box-shadow: 0 16px 40px rgba(53, 69, 43, .09);
        }}

        .muted {{
            color: {muted} !important;
        }}

        [data-testid="stForm"] {{
            background: {panel} !important;
            border: 1px solid {border} !important;
            border-radius: 16px;
            padding: 1.25rem;
        }}

        .stButton > button,
        .stFormSubmitButton > button {{
            background: linear-gradient(100deg, #596b3f, #78865c);
            color: #ffffff !important;
            border: 1px solid #596b3f;
            border-radius: 11px;
            min-height: 2.7rem;
            font-weight: 700;
            transition: .2s ease;
        }}

        .stButton > button:hover,
        .stFormSubmitButton > button:hover {{
            background: #35472d;
            color: #ffffff !important;
            border-color: #35472d;
            box-shadow: 0 7px 20px rgba(53, 71, 45, .17);
        }}

        .stTextInput input,
        .stTextArea textarea {{
            background: {input_bg} !important;
            color: {text} !important;
            border-radius: 10px;
            border: 1px solid {border} !important;
        }}

        [data-baseweb="select"] > div {{
            background: {input_bg} !important;
            border-color: {border} !important;
            border-radius: 10px;
            color: {text} !important;
        }}

        [data-testid="stMetric"] {{
            background: {panel} !important;
            border: 1px solid {border};
            border-radius: 15px;
            padding: 1rem;
        }}

        [data-testid="stExpander"] {{
            background: {panel} !important;
            border: 1px solid {border};
            border-radius: 13px;
        }}

        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {panel} !important;
            border-color: {border};
            border-radius: 16px;
        }}

        [data-testid="stTabs"] button {{
            color: {text} !important;
            font-weight: 600;
        }}

        [data-testid="stRadio"] label {{
            color: {text} !important;
        }}

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {{
            color: {text};
        }}

        [data-testid="stCaptionContainer"] p {{
            color: {muted} !important;
        }}

        a {{
            color: #9aaf75 !important;
            font-weight: 600;
        }}

        hr {{
            border-color: {border};
        }}

        @media (max-width: 700px) {{
            .hero {{
                padding: 1.4rem;
                border-radius: 17px;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


def database_connection():
    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY COLLATE NOCASE,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    connection.commit()
    return connection


def hash_password(password, salt):
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310000
    )
    return derived.hex()


def create_user(full_name, username, password):
    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)
    connection = database_connection()

    try:
        connection.execute(
            """
            INSERT INTO users
            (username, full_name, password_hash, salt)
            VALUES (?, ?, ?, ?)
            """,
            (username.strip(), full_name.strip(), password_hash, salt)
        )

        connection.commit()
        return True, "Your account has been created. Please sign in."

    except sqlite3.IntegrityError:
        return False, "That user ID is already registered. Please choose another."

    finally:
        connection.close()


def authenticate_user(username, password):
    if (
        username.strip().casefold() == DEMO_USER_ID.casefold()
        and hmac.compare_digest(password, DEMO_PASSWORD)
    ):
        return {
            "username": DEMO_USER_ID,
            "full_name": "Demo User"
        }

    connection = database_connection()

    try:
        row = connection.execute(
            """
            SELECT username, full_name, password_hash, salt
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username.strip(),)
        ).fetchone()

    finally:
        connection.close()

    if not row:
        return None

    candidate_hash = hash_password(password, row[3])

    if hmac.compare_digest(candidate_hash, row[2]):
        return {
            "username": row[0],
            "full_name": row[1]
        }

    return None


@st.cache_data
def load_catalog():
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(
            f"Recommendation catalog was not found: {CATALOG_PATH}"
        )

    catalog = pd.read_csv(CATALOG_PATH)

    required_columns = [
        "name", "title", "main_speaker",
        "tags_text", "description", "url"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in catalog.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Catalog is missing columns: {', '.join(missing_columns)}"
        )

    return catalog


@st.cache_resource
def load_tag_model():
    if not TAGS_MATRIX_PATH.exists():
        raise FileNotFoundError(
            f"Tag matrix was not found: {TAGS_MATRIX_PATH}"
        )

    if not TAGS_VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tag vectorizer was not found: {TAGS_VECTORIZER_PATH}"
        )

    matrix = load_npz(TAGS_MATRIX_PATH)
    vectorizer = joblib.load(TAGS_VECTORIZER_PATH)
    catalog = load_catalog()

    if matrix.shape[0] != len(catalog):
        raise ValueError(
            "Tag matrix and catalog row counts do not match."
        )

    return matrix, vectorizer


def recommend_by_tags(tag_query, top_n=10):
    catalog = load_catalog()
    tag_matrix, vectorizer = load_tag_model()

    query_vector = vectorizer.transform([tag_query])

    if query_vector.nnz == 0:
        return pd.DataFrame()

    similarities = cosine_similarity(
        query_vector,
        tag_matrix
    ).ravel()

    top_indices = similarities.argsort()[::-1]

    top_indices = [
        index for index in top_indices
        if similarities[index] > 0
    ][:top_n]

    results = catalog.iloc[top_indices].copy()
    results["recommendation_score"] = similarities[top_indices]

    return results


def show_recommendations(results, selected_talk=None):
    if results is None:
        st.warning("No recommendations were returned.")
        return

    if not isinstance(results, pd.DataFrame):
        results = pd.DataFrame(results)

    if results.empty:
        st.warning("No matching recommendations were found.")
        return

    if selected_talk is not None and "name" in results.columns:
        results = results[
            results["name"].astype(str) != str(selected_talk)
        ]

    if results.empty:
        st.warning("No recommendations remain. Try another selection.")
        return

    st.caption(f"{len(results)} recommendation(s) found")

    for _, talk in results.iterrows():
        title = talk.get("title", "TED Talk")
        speaker = talk.get("main_speaker", "Unknown speaker")
        tags = talk.get("tags_text", "")
        description = talk.get("description", "")
        url = talk.get("url", "")
        thumbnail = talk.get("thumbnail_url", "")
        score = talk.get(
            "recommendation_score",
            talk.get("score", None)
        )

        with st.container(border=True):
            left, right = st.columns([1, 2.7], gap="large")

            with left:
                if (
                    isinstance(thumbnail, str)
                    and thumbnail.startswith(("http://", "https://"))
                ):
                    st.image(thumbnail, use_container_width=True)
                else:
                    st.markdown("### 🎤")

            with right:
                st.markdown(f"### {title}")
                st.write(f"**Speaker:** {speaker}")

                if pd.notna(tags) and str(tags).strip():
                    st.write(f"**Topics:** {tags}")

                if pd.notna(description) and str(description).strip():
                    st.write(str(description))

                if score is not None and pd.notna(score):
                    try:
                        st.caption(
                            f"Recommendation score: {float(score):.4f}"
                        )
                    except (ValueError, TypeError):
                        pass

                if (
                    isinstance(url, str)
                    and url.startswith(("http://", "https://"))
                ):
                    st.markdown(f"[▶ Watch this TED Talk]({url})")


def login_page():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Ideas worth discovering</div>
            <h1>TED Talks Recommendation System</h1>
            <p>Discover talks that match your interests, explore new topics, and find your next idea worth spreading.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 1.15, 1])

    with center:
        st.markdown(
            '<div class="auth-panel">',
            unsafe_allow_html=True
        )

        st.markdown("## Welcome back")

        st.markdown(
            '<div class="muted">Sign in to continue exploring TED Talks.</div>',
            unsafe_allow_html=True
        )

        login_tab, signup_tab = st.tabs(
            ["Sign in", "Create account"]
        )

        with login_tab:
            with st.form("login_form"):
                username = st.text_input(
                    "User ID",
                    placeholder="Enter your user ID"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                submitted = st.form_submit_button(
                    "Sign in",
                    use_container_width=True
                )

            if submitted:
                if not username.strip() or not password:
                    st.warning("Enter both your user ID and password.")

                else:
                    user = authenticate_user(username, password)

                    if user:
                        st.session_state["authenticated"] = True
                        st.session_state["user_id"] = user["username"]
                        st.session_state["full_name"] = user["full_name"]
                        st.session_state["theme_selector"] = "Light"
                        st.rerun()

                    else:
                        st.error("The user ID or password is incorrect.")

        with signup_tab:
            with st.form("signup_form", clear_on_submit=True):
                full_name = st.text_input(
                    "Full name",
                    placeholder="Enter your name"
                )

                new_username = st.text_input(
                    "Choose a user ID",
                    placeholder="At least 3 characters"
                )

                new_password = st.text_input(
                    "Create password",
                    type="password",
                    placeholder="At least 8 characters"
                )

                confirm_password = st.text_input(
                    "Confirm password",
                    type="password"
                )

                signup_submitted = st.form_submit_button(
                    "Create account",
                    use_container_width=True
                )

            if signup_submitted:
                clean_name = full_name.strip()
                clean_username = new_username.strip()

                if not clean_name or not clean_username or not new_password or not confirm_password:
                    st.warning("Complete all fields to create your account.")

                elif len(clean_username) < 3:
                    st.warning("Your user ID must contain at least 3 characters.")

                elif clean_username.casefold() == DEMO_USER_ID.casefold():
                    st.warning("That user ID is reserved. Please choose another.")

                elif len(new_password) < 8:
                    st.warning("Your password must contain at least 8 characters.")

                elif new_password != confirm_password:
                    st.error("The passwords do not match.")

                else:
                    created, message = create_user(
                        clean_name,
                        clean_username,
                        new_password
                    )

                    if created:
                        st.success(message)
                    else:
                        st.error(message)

        st.markdown("</div>", unsafe_allow_html=True)

        st.divider()

        st.caption(
            f"Demo access — User ID: {DEMO_USER_ID} | Password: {DEMO_PASSWORD}"
        )


def screen_recording_controls():
    recording_html = r"""
    <div style="font-family:Arial,sans-serif;width:100%;">
      <button id="start-recording" style="width:100%;padding:10px 8px;border:0;border-radius:9px;background:#596b3f;color:white;font-weight:700;cursor:pointer;">
        ● Record Screen
      </button>

      <button id="stop-recording" disabled style="width:100%;margin-top:8px;padding:10px 8px;border:0;border-radius:9px;background:#8b5148;color:white;font-weight:700;cursor:pointer;opacity:.5;">
        ■ Stop Recording
      </button>

      <a id="download-recording" style="display:none;box-sizing:border-box;width:100%;margin-top:8px;padding:10px 8px;border-radius:9px;background:#78865c;color:white;text-align:center;text-decoration:none;font-weight:700;" download="screen-recording.webm">
        ↓ Download Recording
      </a>

      <div id="recording-status" style="font-size:12px;margin-top:8px;line-height:1.4;color:inherit;">
        Select Record Screen to choose a screen, window, or browser tab.
      </div>
    </div>

    <script>
    (() => {
      const startButton = document.getElementById('start-recording');
      const stopButton = document.getElementById('stop-recording');
      const downloadLink = document.getElementById('download-recording');
      const status = document.getElementById('recording-status');

      let stream = null;
      let recorder = null;
      let chunks = [];
      let recordingUrl = null;

      startButton.addEventListener('click', async () => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
          status.textContent = 'Screen recording is not supported by this browser. Try Chrome or Edge on localhost or HTTPS.';
          return;
        }

        try {
          if (recordingUrl) {
            URL.revokeObjectURL(recordingUrl);
            recordingUrl = null;
          }

          downloadLink.style.display = 'none';
          chunks = [];

          stream = await navigator.mediaDevices.getDisplayMedia({
            video: true,
            audio: true
          });

          const options = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
            ? {mimeType: 'video/webm;codecs=vp9'}
            : {mimeType: 'video/webm'};

          recorder = new MediaRecorder(stream, options);

          recorder.ondataavailable = event => {
            if (event.data && event.data.size > 0) {
              chunks.push(event.data);
            }
          };

          recorder.onstop = () => {
            const blob = new Blob(chunks, {type: 'video/webm'});
            recordingUrl = URL.createObjectURL(blob);

            downloadLink.href = recordingUrl;
            downloadLink.style.display = 'block';

            status.textContent = 'Recording stopped. Select Download Recording to save your video.';

            if (stream) {
              stream.getTracks().forEach(track => track.stop());
            }

            stream = null;
            startButton.disabled = false;
            startButton.style.opacity = '1';
            stopButton.disabled = true;
            stopButton.style.opacity = '.5';
          };

          stream.getVideoTracks()[0].addEventListener('ended', () => {
            if (recorder && recorder.state !== 'inactive') {
              recorder.stop();
            }
          });

          recorder.start(1000);

          startButton.disabled = true;
          startButton.style.opacity = '.5';
          stopButton.disabled = false;
          stopButton.style.opacity = '1';

          status.textContent = 'Recording in progress. Use Stop Recording when finished.';

        } catch (error) {
          status.textContent = error.name === 'NotAllowedError'
            ? 'Screen sharing was cancelled or permission was denied.'
            : 'Could not start recording: ' + error.message;
        }
      });

      stopButton.addEventListener('click', () => {
        if (recorder && recorder.state !== 'inactive') {
          recorder.stop();
        }
      });
    })();
    </script>
    """

    components.html(
        recording_html,
        height=190,
        scrolling=False
    )


def dashboard():
    try:
        catalog = load_catalog()

    except Exception as error:
        st.error(f"Unable to load the TED Talks catalog: {error}")
        st.stop()

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Personalized discovery</div>
            <h1>Find your next TED Talk</h1>
            <p>Explore ideas through content similarity, topic matching, and user interaction patterns.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.sidebar:
        st.markdown("## 🎤 TED Talks")

        st.caption(
            f"Signed in as {st.session_state.get('full_name', st.session_state.get('user_id', 'User'))}"
        )

        st.divider()

        st.markdown("### Screen recording")
        screen_recording_controls()

        st.divider()

        st.markdown("### Appearance")

        if "theme_selector" not in st.session_state:
            st.session_state["theme_selector"] = "Light"

        selected_theme = st.selectbox(
            "Choose your preferred theme",
            ["Light", "Dark"],
            key="theme_selector"
        )

        st.divider()

        top_n = st.slider(
            "Number of recommendations",
            min_value=3,
            max_value=20,
            value=10
        )

        st.divider()

        st.metric(
            "Talks in catalog",
            f"{len(catalog):,}"
        )

        st.divider()

        if st.button("Sign out", use_container_width=True):
            for key in [
                "authenticated",
                "user_id",
                "full_name",
                "theme_selector"
            ]:
                st.session_state.pop(key, None)

            st.rerun()

    apply_theme(selected_theme)

    st.markdown("### Choose how you want to discover talks")

    method = st.radio(
        "Recommendation method",
        [
            "Similar to a TED Talk",
            "Based on tags",
            "Personalized user profile"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

    if method == "Similar to a TED Talk":
        st.markdown("#### Content-based recommendations")

        st.write(
            "Choose a TED Talk and discover other talks with similar content."
        )

        talk_titles = catalog["name"].dropna().astype(str).tolist()

        selected_talk = st.selectbox(
            "Select a TED Talk",
            talk_titles
        )

        if st.button("Find similar talks", type="primary"):
            try:
                from module4_recommender import recommend_talks

                with st.spinner("Finding talks with similar content..."):
                    results = recommend_talks(
                        selected_talk,
                        top_n=top_n
                    )

                st.markdown("### Recommended TED Talks")

                show_recommendations(
                    results,
                    selected_talk=selected_talk
                )

            except Exception as error:
                st.error(
                    f"Content-based recommendation failed: {error}"
                )

    elif method == "Based on tags":
        st.markdown("#### Topic-based recommendations")

        st.write(
            "Enter one or more subjects, themes, or keywords."
        )

        tag_query = st.text_input(
            "Topics or tags",
            placeholder="Example: Artificial Intelligence, Education, Technology"
        )

        if st.button("Find talks by topic", type="primary"):
            if not tag_query.strip():
                st.warning("Enter at least one topic or keyword.")

            else:
                try:
                    with st.spinner(
                        "Matching your topics with TED Talks..."
                    ):
                        results = recommend_by_tags(
                            tag_query,
                            top_n
                        )

                    st.markdown("### Recommended TED Talks")
                    show_recommendations(results)

                except Exception as error:
                    st.error(
                        f"Tag-based recommendation failed: {error}"
                    )

    elif method == "Personalized user profile":
        st.markdown("#### Personalized recommendations")

        st.write(
            "Enter a profile ID that exists in the interaction dataset."
        )

        profile_id = st.text_input(
            "Recommendation profile ID",
            value="demo_user_001"
        )

        if st.button(
            "Generate personalized talks",
            type="primary"
        ):
            if not profile_id.strip():
                st.warning("Enter a profile ID.")

            else:
                try:
                    from module4_collaborative import recommend_for_user

                    with st.spinner(
                        "Building recommendations from profile interactions..."
                    ):
                        results = recommend_for_user(
                            profile_id.strip(),
                            top_n=top_n,
                            include_demo=True
                        )

                    st.markdown("### Personalized TED Talks")
                    show_recommendations(results)

                except Exception as error:
                    st.error(
                        f"Personalized recommendation failed: {error}"
                    )

    with st.expander("About this recommendation system"):
        st.markdown(
            """
            **Content-based filtering** compares the textual features of TED Talks to identify similar talks.

            **Tag-based recommendations** transform topic keywords into TF-IDF vectors and compare them with the saved tag feature matrix using cosine similarity.

            **Collaborative filtering** uses user interaction patterns such as views, likes, saves, and dislikes.

            **Dataset:** 2,550 TED Talks.

            **Evaluation note:** The collaborative demonstration profiles use synthetic interaction data. They are useful for demonstrating the workflow but do not represent real-user validation.
            """
        )

    with st.expander("Application and model checks"):
        st.write(f"Project model directory: `{MODELS_DIR}`")
        st.write(f"Catalog records loaded: {len(catalog):,}")

        if TAGS_MATRIX_PATH.exists() and TAGS_VECTORIZER_PATH.exists():
            st.success("Tag matrix and vectorizer files are present.")
        else:
            st.warning("One or more tag model files are missing.")

    st.divider()

    st.caption(
        "Personalized TED Talks Recommendation System | Machine Learning Project"
    )


def main():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if "user_id" not in st.session_state:
        st.session_state["user_id"] = ""

    if "full_name" not in st.session_state:
        st.session_state["full_name"] = ""

    if st.session_state["authenticated"]:
        dashboard()
    else:
        apply_theme("Light")
        login_page()


if __name__ == "__main__":
    main()

