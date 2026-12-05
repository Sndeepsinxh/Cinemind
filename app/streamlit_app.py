"""
CineMind frontend - streamlit_app.py
------------------------------------
Talks to the FastAPI backend (Step 8) exclusively through api_client.py -
no direct DB or ML imports here, so the frontend can run on a different
machine than the backend.

Run from the project root (with the backend already running separately):
    streamlit run app/streamlit_app.py
"""

import html
import sys
from pathlib import Path
from urllib.parse import quote_plus

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_client as api

st.set_page_config(page_title="CineMind", page_icon="🎬", layout="wide")


# ---------------------------------------------------------------------------
# Theme: dark cinematic (black/grey/white, muted gold used sparingly for
# ratings and primary actions only - kept deliberately restrained rather
# than a loud red accent).
# ---------------------------------------------------------------------------
def inject_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg: #0b0b0c;
            --text: #ffffff;
            --muted: #b3b3b8;
            --line: rgba(255,255,255,0.28);
            --glass: rgba(255,255,255,0.06);
            --star: #f5c518;
        }

        /* ---- page: near-black with a warm brown glow, like a cinema lobby ---- */
        html, body, .stApp {
            background:
                radial-gradient(ellipse 70% 55% at 88% 42%, rgba(96,60,32,0.50) 0%, rgba(11,11,12,0) 65%),
                radial-gradient(ellipse 60% 40% at 5% 95%, rgba(60,40,28,0.28) 0%, rgba(11,11,12,0) 70%),
                #0b0b0c !important;
            background-attachment: fixed !important;
        }
        .stApp, .stApp p, .stApp label, .stApp li, .stApp button, .stApp input, .stApp textarea {
            color: var(--text); font-family: 'Inter', sans-serif !important;
        }
        [data-testid="stSidebar"], [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"], [data-testid="stToolbar"],
        [data-testid="stDecoration"] { display: none !important; }
        header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; }
        .block-container { max-width: 1400px !important; padding: 1.4rem 2.2rem 4rem 2.2rem !important; }

        /* ---- headings ---- */
        .stApp h1, .stApp h2, .stApp h3,
        [data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3 {
            font-family: 'Inter', sans-serif !important; font-weight: 800 !important;
            letter-spacing: -0.02em !important; color: var(--text) !important;
        }
        [data-testid="stMarkdownContainer"] h2 { font-size: 1.7rem !important; padding: 0 !important; margin: 0 !important; }

        /* ---- buttons: secondary = outlined pill, primary = solid white pill ---- */
        .stApp button[data-testid^="stBaseButton-secondary"], .stApp .stButton > button {
            background: transparent !important; color: #fff !important;
            border: 1px solid var(--line) !important; border-radius: 999px !important;
            padding: 0.45rem 1.25rem !important; font-weight: 500 !important;
            transition: background 0.15s ease, transform 0.15s ease;
        }
        .stApp button[data-testid^="stBaseButton-secondary"]:hover, .stApp .stButton > button:hover {
            background: rgba(255,255,255,0.14) !important; border-color: #fff !important; color: #fff !important;
        }
        .stApp button[data-testid^="stBaseButton-primary"], .stApp .stButton > button[kind="primary"],
        .stApp a[data-testid^="stBaseLinkButton-primary"] {
            background: #fff !important; color: #0b0b0c !important; border: none !important;
            border-radius: 999px !important; font-weight: 700 !important; padding: 0.55rem 1.5rem !important;
        }
        .stApp button[data-testid^="stBaseButton-primary"] p, .stApp .stButton > button[kind="primary"] p,
        .stApp a[data-testid^="stBaseLinkButton-primary"] p { color: #0b0b0c !important; font-weight: 700 !important; }
        .stApp button[data-testid^="stBaseButton-primary"]:hover,
        .stApp a[data-testid^="stBaseLinkButton-primary"]:hover { background: #e4e4e4 !important; transform: translateY(-1px); }

        .stApp button p, .stApp a p { white-space: nowrap !important; overflow: visible !important; text-overflow: clip !important; }

        /* ---- top bar ---- */
        .logo { font-weight: 800; font-size: 1.55rem; letter-spacing: 0.32em; color: #fff; }
        .st-key-navlinks button[data-testid^="stBaseButton"] {
            border: none !important; background: transparent !important; color: var(--muted) !important;
            font-weight: 600 !important; font-size: 1.02rem !important; padding: 0.3rem 0.1rem !important;
            border-radius: 0 !important;
        }
        .st-key-navlinks button[data-testid^="stBaseButton"] p { color: inherit !important; font-weight: 600 !important; }
        .st-key-navlinks button[data-testid^="stBaseButton-primary"] {
            color: #fff !important; border-bottom: 2px solid #fff !important;
        }
        .st-key-navlinks button:hover { color: #fff !important; background: transparent !important; transform: none !important; }
        .st-key-nav_search div[data-baseweb="input"], .st-key-nav_search div[data-baseweb="base-input"] {
            border-radius: 999px !important; background: rgba(255,255,255,0.04) !important;
            border: 1px solid var(--line) !important;
        }
        .st-key-nav_search input { padding-left: 1.1rem !important; background: transparent !important; }
        .hello { color: var(--muted); font-size: 0.9rem; text-align: right; }
        [data-testid="stPopover"] > div > button, [data-testid="stPopoverButton"] {
            background: transparent !important; border: 1px solid var(--line) !important; border-radius: 999px !important;
            color: #fff !important; font-weight: 600 !important; padding: 0.45rem 1.1rem !important;
        }
        [data-testid="stPopover"] > div > button:hover, [data-testid="stPopoverButton"]:hover { background: rgba(255,255,255,0.14) !important; border-color: #fff !important; }

        /* ---- hero ---- */
        .st-key-hero {
            position: relative; overflow: hidden; border-radius: 28px; min-height: 440px;
            padding: 2.8rem 3rem; border: 1px solid rgba(255,255,255,0.08); background: #111; justify-content: center;
        }
        .st-key-hero::before {
            content: ""; position: absolute; inset: 0; z-index: 0;
            background: var(--hero-img) center / cover; filter: blur(24px) brightness(0.55); transform: scale(1.2);
        }
        .st-key-hero::after {
            content: ""; position: absolute; inset: 0; z-index: 1;
            background:
                linear-gradient(90deg, #0b0b0c 0%, rgba(11,11,12,0.9) 42%, rgba(11,11,12,0) 80%),
                var(--hero-img) right center / auto 100% no-repeat;
        }
        .st-key-hero > div { position: relative; z-index: 2; max-width: 62%; }
        .st-key-hero button[data-testid="stBaseButton-secondary"] {
            background: rgba(150,150,155,0.45) !important; border: none !important; font-weight: 700 !important;
        }
        .hero-kicker { letter-spacing: 0.3em; font-size: 0.8rem; font-weight: 700; color: #fff; }
        .hero-title { font-weight: 800; font-size: 3.6rem; line-height: 1.05; letter-spacing: -0.03em; margin: 0.5rem 0; }
        .hero-meta { color: var(--muted); font-size: 1.05rem; margin-bottom: 0.9rem; }
        .hero-meta .star { color: var(--star); }
        .hero-desc { font-size: 1.08rem; line-height: 1.55; max-width: 560px; margin-bottom: 1.2rem; }

        /* ---- popular now (right column) ---- */
        .pop-title { font-weight: 700; font-size: 1.05rem; line-height: 1.3; }
        .pop-meta { color: var(--muted); font-size: 0.9rem; margin: 4px 0 6px 0; }
        .pop-meta .star { color: var(--star); }
        [data-testid="stImage"] img { border-radius: 12px; }
        .row-label { font-weight: 700; font-size: 1.05rem; }
        .row-hint { color: var(--muted); font-size: 0.98rem; }

        /* ---- movie card (poster; details appear on hover for rows) ---- */
        .movie-card {
            position: relative; border-radius: 14px; overflow: hidden; aspect-ratio: 2/3; margin-bottom: 8px;
            border: 1px solid rgba(255,255,255,0.08); transition: transform 0.18s ease, border-color 0.18s ease;
            background: #19191c;
        }
        .movie-card:hover { transform: translateY(-5px); border-color: rgba(255,255,255,0.55); }
        .movie-card img { width: 100%; height: 100%; object-fit: cover; display: block; position: absolute; inset: 0; }
        .movie-card .poster-placeholder {
            width: 100%; height: 100%; display: flex; align-items: center; justify-content: center;
            text-align: center; padding: 8px; color: var(--muted); font-size: 0.85em;
        }
        .movie-card .overlay {
            position: absolute; left: 0; right: 0; bottom: 0; padding: 40px 12px 12px 12px;
            background: linear-gradient(to top, rgba(0,0,0,0.96) 18%, rgba(0,0,0,0.55) 62%, rgba(0,0,0,0) 100%);
        }
        .movie-card.hv .overlay { display: none; }
        .movie-card .card-title { color: #fff; font-weight: 700; font-size: 0.92em; line-height: 1.25; }
        .movie-card .card-meta { color: #d0d0d0; font-size: 0.72em; margin-top: 3px; }
        .movie-card .card-rating { color: var(--star); font-weight: 700; font-size: 0.85em; margin-top: 5px; }
        .movie-card .card-sentiment { color: #d0d0d0; font-size: 0.72em; margin-top: 2px; }

        /* ---- inputs, tabs, expanders, forms ---- */
        .stTextInput input, .stTextArea textarea, .stNumberInput input,
        .stSelectbox div[data-baseweb="select"] > div {
            background-color: var(--glass) !important; color: #fff !important;
            border-color: rgba(255,255,255,0.18) !important; border-radius: 12px !important;
        }
        button[data-baseweb="tab"] { color: var(--muted) !important; }
        button[data-baseweb="tab"][aria-selected="true"] { color: #fff !important; }
        div[data-baseweb="tab-highlight"] { background-color: #fff !important; }
        [data-testid="stExpander"], [data-testid="stForm"] {
            background-color: var(--glass) !important; border: 1px solid rgba(255,255,255,0.12) !important;
            border-radius: 16px !important;
        }
        [data-testid="stExpander"] summary { color: #fff !important; }
        [data-testid="stChatMessage"] { background: var(--glass) !important; border-radius: 16px !important; }

        .cap-title { font-weight: 700; font-size: 1.05rem; line-height: 1.3; margin-top: 2px; }
        .cap-meta { color: var(--muted); font-size: 0.92rem; margin: 2px 0 6px 0; }
        .cap-meta .star { color: var(--star); }

        /* ---- hover pop-up card (details without leaving the page) ---- */
        .mc-wrap { position: relative; }
        .mc-pop {
            display: none; position: absolute; top: -34px; left: 50%; transform: translateX(-50%); width: 340px;
            z-index: 60; background: #181818; border-radius: 16px; overflow: hidden;
            box-shadow: 0 24px 70px rgba(0,0,0,0.8); border: 1px solid rgba(255,255,255,0.12);
        }
        .mc-wrap:hover .mc-pop { display: block; }
        .mc-pop.pop-left { left: 0; transform: none; }
        .mc-pop.pop-right { left: auto; right: 0; transform: none; }
        .mc-pop img { width: 100%; height: 190px; object-fit: cover; object-position: center 22%; display: block; }
        .mc-pop .pop-body { padding: 14px 16px 16px 16px; }
        .mc-pop .pt { font-weight: 800; font-size: 1.15rem; margin-bottom: 4px; }
        .mc-pop .pm { color: #46d369; font-size: 0.88rem; font-weight: 600; margin-bottom: 8px; }
        .mc-pop .po { color: #e6e6e6; font-size: 0.92rem; line-height: 1.45; margin-bottom: 8px; }
        .mc-pop .pk { color: var(--muted); font-size: 0.85rem; line-height: 1.4; }
        .mc-pop .pk b { color: #fff; }

        /* ---- Ask CineMind card ---- */
        .st-key-askcard {
            background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(120,70,40,0.14));
            border: 1px solid rgba(255,255,255,0.10); border-radius: 26px; padding: 1.8rem 2rem 1.6rem 2rem;
        }
        .ask-title { font-weight: 800; font-size: 1.5rem; margin-bottom: 0.9rem; }
        .ask-hint { color: var(--muted); font-size: 0.98rem; margin: 0.4rem 0 0.9rem 0.2rem; }
        .st-key-askcard .stTextInput div[data-baseweb="input"], .st-key-askcard .stTextInput div[data-baseweb="base-input"] {
            border-radius: 999px !important; background: rgba(0,0,0,0.35) !important; border: 1px solid rgba(255,255,255,0.35) !important;
        }
        .st-key-askcard .stTextInput input { padding: 0.95rem 1.4rem !important; font-size: 1.05rem !important; background: transparent !important; border: none !important; }
        .site-footer { color: var(--muted); font-size: 0.92rem; line-height: 1.6; margin-top: 3rem; max-width: 1100px; }

        /* ---- login screen: modal card over a dimmed, blurred poster wall ---- */
        .auth-bg {
            position: fixed; inset: 0; z-index: 0; display: grid; grid-template-columns: repeat(7, 1fr);
            gap: 16px; padding: 150px 90px; filter: blur(5px) brightness(0.32); pointer-events: none; overflow: hidden;
        }
        .auth-bg img { width: 100%; aspect-ratio: 2/3; object-fit: cover; border-radius: 14px; }
        .auth-logo { text-align: center; font-weight: 800; font-size: 1.5rem; letter-spacing: 0.32em; padding: 0.6rem 0 1.4rem 0; position: relative; z-index: 5; }
        .st-key-authcard {
            position: relative; z-index: 5; background: #1a1a1a; border: 1px solid rgba(255,255,255,0.08);
            border-radius: 20px; padding: 2rem 2rem 1.4rem 2rem; box-shadow: 0 30px 80px rgba(0,0,0,0.65);
        }
        .auth-title { font-weight: 800; font-size: 1.9rem; letter-spacing: -0.02em; }
        .auth-sub { color: var(--muted); font-size: 1.02rem; line-height: 1.5; margin: 0.4rem 0 1rem 0; }
        .auth-fine { color: var(--muted); font-size: 0.82rem; line-height: 1.5; margin-top: 0.8rem; }
        .st-key-authtoggle button[data-testid^="stBaseButton"] {
            border-radius: 10px !important; border: none !important; padding: 0.7rem 1rem !important;
            background: #2b2b2d !important; color: #fff !important; font-weight: 700 !important;
        }
        .st-key-authtoggle button[data-testid^="stBaseButton-primary"] { background: #fff !important; }
        .st-key-authtoggle button[data-testid^="stBaseButton-primary"] p { color: #0b0b0c !important; }
        .st-key-authcard [data-testid="stForm"] { background: transparent !important; border: none !important; padding: 0 !important; }
        .st-key-authcard .stTextInput input { background: #0e0e0f !important; border: 1px solid #3a3a3d !important; border-radius: 10px !important; }
        .st-key-authcard [data-testid="stFormSubmitButton"] button {
            background: #e50914 !important; border: none !important; border-radius: 10px !important;
            padding: 0.85rem 1rem !important; color: #fff !important;
        }
        .st-key-authcard [data-testid="stFormSubmitButton"] button p { color: #fff !important; font-weight: 700 !important; }
        .st-key-authcard [data-testid="stFormSubmitButton"] button:hover { background: #f6121d !important; }
        .st-key-guestbtn button { border: none !important; background: transparent !important; text-decoration: underline; padding: 0 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_state():
    defaults = {
        "token": None, "user": None, "selected_movie_id": None,
        "chat_session_id": None, "chat_history": [],
        "ask_results": None, "ask_error": None, "ask_label": "", "guest": False, "auth_mode": "login", "page": "Home", "home_genre": None, "home_taste": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def is_logged_in():
    return st.session_state.token is not None


def logout():
    st.session_state.token = None
    st.session_state.user = None
    st.session_state.guest = False


# ---------------------------------------------------------------------------
# Full-page auth gate - shown instead of the app until the person logs in
# ---------------------------------------------------------------------------
def _set_auth_mode(mode):
    st.session_state.auth_mode = mode


def _continue_as_guest():
    st.session_state.guest = True


def _finish_login(token):
    st.session_state.token = token
    st.session_state.user = api.me(token)
    st.session_state.guest = False


def render_auth_gate():
    # Dimmed, blurred poster wall behind the card (public endpoint, so it works signed-out).
    try:
        wall = api.list_movies(min_votes=1500, sort_by="rating", page_size=14)
        imgs = "".join(f'<img src="{m["poster_url"]}" />' for m in wall if m.get("poster_url"))
    except Exception:
        imgs = ""
    if imgs:
        st.markdown(f'<div class="auth-bg">{imgs}</div>', unsafe_allow_html=True)

    st.markdown('<div class="auth-logo">CINEMIND</div>', unsafe_allow_html=True)
    mode = st.session_state.auth_mode

    _, center, _ = st.columns([1, 1.15, 1])
    with center:
        with st.container(key="authcard"):
            st.markdown(
                '<div class="auth-title">Welcome to CineMind</div>'
                '<div class="auth-sub">Log in to save your watch list and ratings, and get picks built around your taste.</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="authtoggle"):
                t1, t2 = st.columns(2)
                t1.button("Log in", key="mode_login", type="primary" if mode == "login" else "secondary",
                          on_click=_set_auth_mode, args=("login",), use_container_width=True)
                t2.button("Create account", key="mode_register", type="primary" if mode == "register" else "secondary",
                          on_click=_set_auth_mode, args=("register",), use_container_width=True)

            if mode == "login":
                with st.form("login_form"):
                    email = st.text_input("Email", key="login_email")
                    password = st.text_input("Password", type="password", key="login_password")
                    st.write("")
                    if st.form_submit_button("Log in", use_container_width=True):
                        try:
                            _finish_login(api.login(email, password))
                            st.rerun()
                        except api.APIError as e:
                            st.error(str(e))
            else:
                with st.form("register_form"):
                    name = st.text_input("Name", key="reg_name")
                    email = st.text_input("Email", key="reg_email")
                    password = st.text_input("Password", type="password", key="reg_password",
                                             help="Minimum 6 characters")
                    st.write("")
                    if st.form_submit_button("Create account", use_container_width=True):
                        try:
                            api.register(name, email, password)
                            _finish_login(api.login(email, password))   # sign in straight away
                            st.rerun()
                        except api.APIError as e:
                            st.error(str(e))

            with st.container(key="guestbtn"):
                st.button("Continue as guest", key="guest_btn", on_click=_continue_as_guest)
            st.markdown(
                '<div class="auth-fine">We store your name, email, a hashed password and your lists. '
                'We cannot see or recover your password. Guests can browse and chat, but ratings and '
                'My List need an account.</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Top navigation bar (replaces the sidebar)
# ---------------------------------------------------------------------------
NAV_PAGES = ["Home", "Discover", "AI Picks", "My List"]


def _nav_to(page):
    st.session_state.page = page
    st.session_state.selected_movie_id = None


def _open_movie(movie_id):
    st.session_state.selected_movie_id = movie_id


def _on_nav_search():
    query = st.session_state.get("nav_search", "").strip()
    if query:
        st.session_state["disc_search"] = query
        _nav_to("Discover")


def render_nav():
    with st.container(key="topbar"):
        c_logo, c_nav, c_search, c_user = st.columns([1.5, 4.2, 2.6, 2.0], vertical_alignment="center")
        with c_logo:
            st.markdown('<div class="logo">CINEMIND</div>', unsafe_allow_html=True)
        with c_nav:
            with st.container(key="navlinks"):
                cols = st.columns(len(NAV_PAGES))
                for col, page in zip(cols, NAV_PAGES):
                    active = st.session_state.page == page
                    col.button(page, key=f"nav_{page}", type="primary" if active else "secondary",
                               on_click=_nav_to, args=(page,), use_container_width=True)
        with c_search:
            st.text_input("Search", placeholder="Search movies", key="nav_search",
                          label_visibility="collapsed", on_change=_on_nav_search)
        with c_user:
            user = st.session_state.user
            if user:
                with st.popover(f"👤 {user['name']}", use_container_width=True):
                    st.caption(user.get("email", ""))
                    st.button("Log out", key="logout_btn", on_click=logout, use_container_width=True)
            else:
                st.button("Log in", key="logout_btn", on_click=logout, use_container_width=True)


# ---------------------------------------------------------------------------
# Shared: a row of movie cards
# ---------------------------------------------------------------------------
def movie_popup_html(movie, side=""):
    """Hover pop-up shown over a poster: art, meta, overview, director, cast."""
    bits = [str(movie.get("release_year") or "")]
    if movie.get("rating") is not None:
        bits.append(f"★ {movie['rating']:.1f}")
    if movie.get("genre"):
        bits.append(str(movie["genre"]).replace(", ", " / "))
    if movie.get("runtime"):
        bits.append(f"{int(movie['runtime'])} min")
    meta = html.escape(" · ".join(b for b in bits if b))
    ov = movie.get("overview") or ""
    overview = html.escape(ov[:170] + ("…" if len(ov) > 170 else ""))
    extra = ""
    if movie.get("director"):
        extra += f'<div class="pk"><b>Director</b> {html.escape(str(movie["director"]))}</div>'
    if movie.get("cast"):
        cast = ", ".join(str(movie["cast"]).split(", ")[:3])
        extra += f'<div class="pk"><b>Cast</b> {html.escape(cast)}</div>'
    img = f'<img src="{movie["poster_url"]}" />' if movie.get("poster_url") else ""
    return (f'<div class="mc-pop {side}">{img}<div class="pop-body">'
            f'<div class="pt">{html.escape(str(movie["title"]))}</div><div class="pm">{meta}</div>'
            f'<div class="po">{overview}</div>{extra}</div></div>')


def movie_card_html(movie, hover=False, popup=None):
    title = html.escape(str(movie["title"]))
    poster_url = movie.get("poster_url")
    if poster_url:
        poster_html = f'<img src="{poster_url}" />'
    else:
        # No poster (no TMDB_API_KEY, or TMDB has none) - keep every card the same size.
        poster_html = f'<div class="poster-placeholder">🎬<br>{title}</div>'

    rating = movie.get("rating")
    rating_html = f"⭐ {rating:.1f}" if rating is not None else "⭐ —"

    sentiment = movie.get("avg_sentiment")
    sentiment_html = ""
    if sentiment is not None:
        if sentiment > 0.2:
            sentiment_html = '<div class="card-sentiment">🙂 Positive reviews</div>'
        elif sentiment < -0.2:
            sentiment_html = '<div class="card-sentiment">🙁 Mixed reviews</div>'

    # Single flat string: indented multi-line HTML breaks Streamlit's markdown.
    card = (
        f'<div class="movie-card{" hv" if hover else ""}">' + poster_html + '<div class="overlay">'
        + f'<div class="card-title">{title} ({movie.get("release_year", "—")})</div>'
        + f'<div class="card-meta">{html.escape(str(movie.get("genre", "")))}</div>'
        + f'<div class="card-rating">{rating_html}</div>' + sentiment_html + '</div></div>'
    )
    if popup is None:
        return card
    return '<div class="mc-wrap">' + card + movie_popup_html(movie, popup) + '</div>'


def render_movie_grid(movies, columns=5, show_explanation=False):
    if not movies:
        st.info("No movies to show.")
        return

    cols = st.columns(columns)
    for i, movie in enumerate(movies):
        with cols[i % columns]:
            st.markdown(movie_card_html(movie), unsafe_allow_html=True)

            if show_explanation and movie.get("explanation"):
                with st.expander("Why this movie?"):
                    st.write(movie["explanation"])

            if st.button("View details", key=f"view_{movie['movie_id']}_{i}", use_container_width=True):
                st.session_state.selected_movie_id = movie["movie_id"]
                st.rerun()


def render_poster_row(movies, prefix, size, explain=False):
    """A row of clean posters with title / rating / year underneath and a Details button each."""
    cols = st.columns(size)
    for i, (col, movie) in enumerate(zip(cols, movies)):
        with col:
            side = "pop-left" if i == 0 else ("pop-right" if i == size - 1 else "")
            st.markdown(movie_card_html(movie, hover=True, popup=side), unsafe_allow_html=True)
            r = movie.get("rating")
            star = f'<span class="star">★</span> {r:.1f} ' if r is not None else ""
            st.markdown(
                f'<div class="cap-title">{html.escape(str(movie["title"]))}</div>'
                f'<div class="cap-meta">{star}{movie.get("release_year", "")}</div>',
                unsafe_allow_html=True,
            )
            if explain and movie.get("explanation"):
                with st.expander("Why this movie?"):
                    st.write(movie["explanation"])
            st.button("Details", key=f"{prefix}_{movie['movie_id']}_{i}", on_click=_open_movie,
                      args=(movie["movie_id"],), use_container_width=True)


def render_poster_rows(movies, prefix, size=5, explain=False):
    for k in range(0, len(movies), size):
        render_poster_row(movies[k:k + size], f"{prefix}{k}", size, explain)
        st.write("")


# ---------------------------------------------------------------------------
# Page: movie detail (rate, review, similar movies)
# ---------------------------------------------------------------------------
def render_movie_detail(movie_id):
    st.button("← Back", key="detail_back", on_click=_open_movie, args=(None,))

    try:
        movie = api.get_movie(movie_id)
    except api.APIError as e:
        st.error(str(e))
        return

    title = html.escape(str(movie["title"]))
    year = movie.get("release_year", "")
    rating = movie.get("rating")
    rating_txt = f'<span class="star">★</span> {rating:.1f}' if rating is not None else ""
    genres = html.escape(str(movie.get("genre", "")).replace(", ", " · "))
    runtime = f' &nbsp;·&nbsp; {int(movie["runtime"])} min' if movie.get("runtime") else ""
    director = html.escape(str(movie.get("director") or "—"))
    overview = html.escape(movie.get("overview") or "No overview available.")
    trailer = "https://www.youtube.com/results?search_query=" + quote_plus(f"{movie['title']} {year} trailer")

    st.markdown(f"<style>.st-key-hero {{ --hero-img: url('{movie.get('poster_url') or ''}'); }}</style>",
                unsafe_allow_html=True)
    with st.container(key="hero"):
        st.markdown(
            f'<div class="hero-title">{title}</div>'
            f'<div class="hero-meta">{year} &nbsp;{rating_txt}&nbsp; {genres}{runtime}</div>'
            f'<div class="hero-desc">{overview}</div>'
            f'<div class="hero-meta">Directed by <b style="color:#fff">{director}</b></div>',
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([1.5, 1.2, 3])
        b1.link_button("▶ Watch trailer", trailer, type="primary")
        if is_logged_in():
            b2.button("+ My List", key=f"detail_list_{movie_id}", on_click=_add_to_list, args=(movie_id,))

    if movie.get("community_rating") is not None:
        st.caption(f"CineMind users: ★ {movie['community_rating']:.1f} / 5 "
                   f"({movie['community_rating_count']} rating(s))")

    st.divider()

    if is_logged_in():
        st.subheader("Rate this movie")
        value = st.slider("Your rating", 0.5, 5.0, 3.0, 0.5, key=f"rate_slider_{movie_id}")
        if st.button("Submit rating", key=f"rate_btn_{movie_id}"):
            try:
                api.rate_movie(st.session_state.token, movie_id, value)
                st.success("Rating saved!")
            except api.APIError as e:
                st.error(str(e))

        st.subheader("Write a review")
        review_text = st.text_area("Your review", key=f"review_text_{movie_id}")
        if st.button("Submit review", key=f"review_btn_{movie_id}") and review_text.strip():
            try:
                result = api.add_review(st.session_state.token, movie_id, review_text)
                st.success(f"Review submitted — detected sentiment: **{result['sentiment']}**")
            except api.APIError as e:
                st.error(str(e))
    else:
        st.info("Log in (top right) to rate, review, or add this movie to your list.")

    st.divider()
    st.subheader("Reviews")
    try:
        reviews = api.get_reviews(movie_id)
    except api.APIError as e:
        reviews = []
        st.error(str(e))
    if not reviews:
        st.caption("No reviews yet — be the first!")
    else:
        icon = {"positive": "🙂", "neutral": "😐", "negative": "🙁"}
        for r in reviews:
            st.write(f"{icon.get(r['sentiment'], '')} {r['review_text']}")

    st.divider()
    st.subheader("Similar movies")
    try:
        similar = api.similar_movies(movie_id, n=5)
        render_movie_grid(similar, columns=5)
    except api.APIError as e:
        st.error(str(e))


# ---------------------------------------------------------------------------
# Page: Home (featured hero, popular now, genre pills, taste profiles, poster row)
# ---------------------------------------------------------------------------
GENRES = [("All", None), ("Action", "Action"), ("Comedy", "Comedy"), ("Drama", "Drama"),
          ("Sci-Fi", "Science Fiction"), ("Fantasy", "Fantasy"), ("Horror", "Horror"), ("Romance", "Romance")]

# Seed titles so a brand-new user (no ratings yet) still gets a personalised row.
TASTE_PROFILES = {
    "Sci-fi fan": ["Interstellar", "Inception", "The Matrix"],
    "Romance fan": ["Titanic", "The Notebook", "Pretty Woman"],
    "Family night": ["Toy Story", "Finding Nemo", "Shrek"],
    "Thriller fan": ["The Dark Knight", "Gone Girl", "Shutter Island"],
}
ROW_SIZE = 7


def _set_genre(genre):
    st.session_state.home_genre = genre
    st.session_state.home_taste = None


def _set_taste(name):
    st.session_state.home_taste = name


def _shift_row(key, delta):
    st.session_state[key] = max(0, st.session_state.get(key, 0) + delta)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_movies(genre, page_size):
    """Home rows re-render on every click; cache the list calls for 5 minutes."""
    return api.list_movies(genre=genre, min_votes=1500, sort_by="rating", page_size=page_size)


ROW_GENRES = [("Action movies", "Action"), ("Comedy movies", "Comedy"), ("Drama movies", "Drama"),
              ("Sci-Fi movies", "Science Fiction"), ("Romance movies", "Romance"), ("Horror movies", "Horror")]


def render_movie_row(title, movies, key):
    """A titled, pageable row of posters with ‹ › arrows (hover for details)."""
    if not movies:
        return
    page_key = f"rowpage_{key}"
    last_page = (len(movies) - 1) // ROW_SIZE
    page = min(st.session_state.get(page_key, 0), last_page)
    st.session_state[page_key] = page
    h1, h2, h3 = st.columns([10, 0.6, 0.6], vertical_alignment="center")
    h1.markdown(f"## {title}")
    h2.button("‹", key=f"prev_{key}", on_click=_shift_row, args=(page_key, -1), disabled=page == 0)
    h3.button("›", key=f"next_{key}", on_click=_shift_row, args=(page_key, 1), disabled=page >= last_page)
    render_poster_row(movies[page * ROW_SIZE:(page + 1) * ROW_SIZE], f"row_{key}", ROW_SIZE)
    st.write("")


def _add_to_list(movie_id):
    if not is_logged_in():
        st.toast("Log in to use My List")
        return
    try:
        api.add_to_watchlist(st.session_state.token, movie_id)
        st.toast("Added to your list")
    except api.APIError as e:
        st.toast(str(e))


def render_home():
    genre = st.session_state.home_genre
    try:
        movies = _cached_movies(genre, 28)
    except api.APIError as e:
        st.error(str(e))
        return
    if not movies:
        st.info("No movies found for this genre.")
        movies = []

    if movies:
        feat = next((m for m in movies if m.get("poster_url")), movies[0])
        popular = [m for m in movies if m["movie_id"] != feat["movie_id"]][:3]
        year = feat.get("release_year", "")
        title = html.escape(str(feat["title"]))
        overview = html.escape((feat.get("overview") or "")[:230])
        genres = html.escape(str(feat.get("genre", "")).replace(", ", " · "))
        rating = feat.get("rating")
        rating_txt = f'<span class="star">★</span> {rating:.1f}' if rating is not None else ""
        hero_img = feat.get("poster_url") or ""
        trailer = "https://www.youtube.com/results?search_query=" + quote_plus(f"{feat['title']} {year} trailer")

        st.markdown(f"<style>.st-key-hero {{ --hero-img: url('{hero_img}'); }}</style>", unsafe_allow_html=True)

        left, right = st.columns([3.1, 1], gap="large")
        with left:
            with st.container(key="hero"):
                st.markdown(
                    '<div class="hero-kicker">FEATURED</div>'
                    f'<div class="hero-title">{title}</div>'
                    f'<div class="hero-meta">{year} &nbsp;{rating_txt}&nbsp; {genres}</div>'
                    f'<div class="hero-desc">{overview}</div>',
                    unsafe_allow_html=True,
                )
                b1, b2, b3, _ = st.columns([1.3, 1.9, 1.5, 0.6])
                b1.button("More info", key="hero_more", type="primary", on_click=_open_movie,
                          args=(feat["movie_id"],))
                b2.link_button("▶ Watch trailer", trailer, type="primary")
                b3.button("+ My List", key="hero_list", on_click=_add_to_list, args=(feat["movie_id"],))
        with right:
            st.markdown("## Popular Now")
            st.write("")
            for m in popular:
                c_img, c_txt = st.columns([1, 1.5], vertical_alignment="center")
                with c_img:
                    if m.get("poster_url"):
                        st.image(m["poster_url"])
                with c_txt:
                    r = m.get("rating")
                    st.markdown(
                        f'<div class="pop-title">{html.escape(str(m["title"]))}</div>'
                        f'<div class="pop-meta"><span class="star">★</span> {r:.1f} · {m.get("release_year", "")}</div>'
                        if r is not None else f'<div class="pop-title">{html.escape(str(m["title"]))}</div>',
                        unsafe_allow_html=True,
                    )
                    st.button("Details", key=f"pop_{m['movie_id']}", on_click=_open_movie, args=(m["movie_id"],))

    st.write("")
    # --- genre pills ---
    cols = st.columns([1.6] + [1.1] * len(GENRES) + [1.2], vertical_alignment="center")
    cols[0].markdown('<span class="row-label">Find by genre</span>', unsafe_allow_html=True)
    for col, (label, value) in zip(cols[1:], GENRES):
        col.button(label, key=f"genre_{label}", type="primary" if genre == value else "secondary",
                   on_click=_set_genre, args=(value,))

    # --- taste profiles ---
    cols = st.columns([2.2] + [1] * len(TASTE_PROFILES) + [2.2], vertical_alignment="center")
    cols[0].markdown('<span class="row-hint">New here? Try a taste profile:</span>', unsafe_allow_html=True)
    for col, name in zip(cols[1:], TASTE_PROFILES):
        col.button(name, key=f"taste_{name}", type="primary" if st.session_state.home_taste == name else "secondary",
                   on_click=_set_taste, args=(name,))

    taste = st.session_state.home_taste
    if taste:
        st.write("")
        h1, h2 = st.columns([8, 1], vertical_alignment="center")
        h1.markdown(f"## Picked for a {taste.lower()}")
        h2.button("✕ Clear", key="taste_clear", on_click=_set_taste, args=(None,))
        try:
            picks = api.recommend(token=st.session_state.token, liked_titles=TASTE_PROFILES[taste],
                                  n=ROW_SIZE, use_history=False)
            render_poster_row(picks, "taste", ROW_SIZE)
        except api.APIError as e:
            st.error(str(e))

    # --- poster rows: one genre when a pill is chosen, otherwise Top rated + a row per genre ---
    st.write("")
    if genre is not None:
        label = next((l for l, v in GENRES if v == genre), genre)
        render_movie_row(f"Top {label} movies", movies, f"g_{label}")
    else:
        render_movie_row("Top rated", movies, "top")
        for title, g in ROW_GENRES:
            try:
                render_movie_row(title, _cached_movies(g, 14), f"g_{g}")
            except api.APIError as e:
                st.error(str(e))


# ---------------------------------------------------------------------------
# Page: AI Picks - "Ask CineMind" (natural-language search + moods)
# ---------------------------------------------------------------------------
MOOD_CHIPS = {
    "Feel good": "happy",
    "Thrilling": "suspenseful",
    "Romantic": "romantic",
    "Mind bending": "thought-provoking",
    "Scary": "a scary, terrifying horror movie that is frightening",
}


def _run_ask(label=None, mood=None):
    """Runs inside a widget callback: stores results in session_state so they survive reruns."""
    st.session_state.ask_error = None
    if mood is not None:
        st.session_state["ask_text"] = label
        kwargs = {"mood": mood}
    else:
        text = st.session_state.get("ask_text", "").strip()
        if not text:
            st.session_state.ask_results = None
            st.session_state.ask_error = "Type what you feel like watching, or pick a mood below."
            return
        label, kwargs = text, {"query": text}
    try:
        st.session_state.ask_results = api.recommend(token=st.session_state.token, n=15, **kwargs)
        st.session_state.ask_label = label
    except api.APIError as e:
        st.session_state.ask_results = None
        st.session_state.ask_error = str(e)


def render_ai_picks():
    with st.container(key="askcard"):
        st.markdown('<div class="ask-title">✨ Ask CineMind</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([6, 1], vertical_alignment="center")
        c1.text_input("Ask CineMind", key="ask_text", label_visibility="collapsed",
                      placeholder="e.g. Something like Interstellar, but darker and more action-packed",
                      on_change=_run_ask)
        c2.button("Find movies", key="ask_go", type="primary", on_click=_run_ask)
        st.markdown('<div class="ask-hint">Describe a mood, genre, movie, actor, or anything you feel like watching.</div>',
                    unsafe_allow_html=True)
        chip_cols = st.columns(len(MOOD_CHIPS) + 2)
        for col, (label, mood) in zip(chip_cols, MOOD_CHIPS.items()):
            col.button(label, key=f"chip_{label}", on_click=_run_ask, kwargs={"label": label, "mood": mood})

    if st.session_state.ask_error:
        st.warning(st.session_state.ask_error)

    results = st.session_state.ask_results
    if results:
        st.write("")
        st.markdown(f"## Picks for “{html.escape(st.session_state.ask_label or '')}”")
        st.write("")
        render_poster_rows(results, "ask", size=5, explain=True)
    elif results is not None:
        st.info("No matches found. Try describing it differently.")

    st.write("")
    with st.expander("Personalised for you — based on your ratings and watchlist"):
        render_recommendations()


# ---------------------------------------------------------------------------
# Page: Discover (browse / filter the catalog)
# ---------------------------------------------------------------------------
def render_discover():
    st.header("Discover movies")

    with st.expander("Filters", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        search = c1.text_input("Search title", key="disc_search")
        genre = c2.text_input("Genre (e.g. Action)")
        year_min = c3.number_input("From year", min_value=1900, max_value=2100, value=1900, step=1)
        year_max = c4.number_input("To year", min_value=1900, max_value=2100, value=2100, step=1)
        min_rating = st.slider("Minimum TMDB rating", 0.0, 10.0, 0.0, 0.5)
        sort_by = st.selectbox("Sort by", ["rating", "release_year", "title"])

    try:
        movies = api.list_movies(
            search=search or None, genre=genre or None,
            year_min=year_min if year_min > 1900 else None,
            year_max=year_max if year_max < 2100 else None,
            min_rating=min_rating if min_rating > 0 else None,
            sort_by=sort_by, page_size=20,
        )
        render_movie_grid(movies)
    except api.APIError as e:
        st.error(str(e))


# ---------------------------------------------------------------------------
# Page: Search & Mood (Modules 4 and 6: NLP semantic search + mood)
# ---------------------------------------------------------------------------
MOODS = ["", "happy", "emotional", "romantic", "inspirational", "suspenseful", "relaxing", "thought-provoking"]


def render_search_and_mood():
    st.header("Describe what you're in the mood for")
    st.caption('Try things like "an emotional science-fiction movie with a surprising ending", '
               'or just pick a mood below.')

    query = st.text_input("Natural-language search")
    mood = st.selectbox("...or pick a mood", MOODS, format_func=lambda m: m or "— none —")
    n = st.slider("Number of results", 5, 20, 10)

    if st.button("Find movies", type="primary"):
        if not query and not mood:
            st.warning("Enter a search phrase or pick a mood first.")
            return
        try:
            results = api.recommend(
                token=st.session_state.token, query=query or None, mood=mood or None, n=n,
            )
            render_movie_grid(results, show_explanation=True)
        except api.APIError as e:
            st.error(str(e))


# ---------------------------------------------------------------------------
# Page: Recommended for you (personalized, needs login for full effect)
# ---------------------------------------------------------------------------
def render_recommendations():
    st.header("Recommended for you")
    st.caption("Based on your ratings and watchlist. Add a few liked titles below to refine it further.")

    liked_input = st.text_input("Movies you like (comma-separated, optional)")
    liked_titles = [t.strip() for t in liked_input.split(",") if t.strip()]
    n = st.slider("Number of results", 5, 20, 10, key="rec_n")

    if st.button("Get recommendations", type="primary"):
        try:
            results = api.recommend(
                token=st.session_state.token, liked_titles=liked_titles, n=n, use_history=True,
            )
            render_movie_grid(results, show_explanation=True)
        except api.APIError as e:
            st.error(str(e))


# ---------------------------------------------------------------------------
# Page: Chat Assistant (Module 7: Conversational AI)
# ---------------------------------------------------------------------------
def render_chat_assistant():
    st.header("Chat with the CineMind assistant")
    st.caption('Tell it what you\'re in the mood for — e.g. "I want a science-fiction movie" — '
               "and it'll ask a follow-up or two before recommending something.")

    if st.session_state.chat_session_id is None:
        try:
            start = api.chat_start()
            st.session_state.chat_session_id = start["session_id"]
            st.session_state.chat_history = [("assistant", start["reply"], None)]
        except api.APIError as e:
            st.error(str(e))
            return

    if st.button("🔄 Restart conversation"):
        st.session_state.chat_session_id = None
        st.session_state.chat_history = []
        st.rerun()

    for role, text, recs in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(text)
            if recs:
                render_movie_grid(recs, columns=min(5, len(recs)), show_explanation=True)

    user_message = st.chat_input("Type your message...")
    if user_message:
        st.session_state.chat_history.append(("user", user_message, None))
        try:
            result = api.chat_message(st.session_state.chat_session_id, user_message)
            st.session_state.chat_history.append(
                ("assistant", result["reply"], result.get("recommendations"))
            )
        except api.APIError as e:
            st.session_state.chat_history.append(("assistant", f"⚠️ {e}", None))
        st.rerun()


# ---------------------------------------------------------------------------
# Page: Watchlist
# ---------------------------------------------------------------------------
def render_watchlist():
    st.header("Your watchlist")
    if not is_logged_in():
        st.info("Log in (top right) to build your list.")
        return

    try:
        items = api.get_watchlist(st.session_state.token)
    except api.APIError as e:
        st.error(str(e))
        return

    if not items:
        st.caption("Your watchlist is empty. Add movies from the Discover page or a movie's detail page.")
        return

    for item in items:
        col1, col2, col3 = st.columns([3, 1, 1])
        col1.write(f"**{item['title']}**")
        if col2.button("View", key=f"wl_view_{item['movie_id']}"):
            st.session_state.selected_movie_id = item["movie_id"]
            st.rerun()
        if col3.button("Remove", key=f"wl_remove_{item['movie_id']}"):
            try:
                api.remove_from_watchlist(st.session_state.token, item["movie_id"])
                st.rerun()
            except api.APIError as e:
                st.error(str(e))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    init_state()
    inject_theme()

    if not is_logged_in() and not st.session_state.guest:
        render_auth_gate()
        return

    render_nav()
    st.write("")

    if st.session_state.selected_movie_id is not None:
        render_movie_detail(st.session_state.selected_movie_id)
    else:
        page = st.session_state.page
        if page == "Home":
            render_home()
        elif page == "Discover":
            render_discover()
        elif page == "AI Picks":
            render_ai_picks()
        elif page == "My List":
            render_watchlist()

    st.markdown(
        '<div class="site-footer">CineMind is a student project. Picks combine content similarity, semantic '
        'search, collaborative filtering and review sentiment. Posters and movie details come from TMDB. '
        'This product uses the TMDB API but is not endorsed or certified by TMDB.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
