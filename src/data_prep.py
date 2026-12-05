"""
CineMind - Step 2: Data collection & preprocessing
--------------------------------------------------
Input  (data/raw/):
    tmdb_5000_movies.csv
    tmdb_5000_credits.csv

Output:
    data/processed/movies_clean.csv   (used by the ML modules)
    data/cinemind.db                  (SQLite DB following the ER diagram)

Run from the project root:
    python src/data_prep.py
"""

import ast
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DB_PATH = ROOT / "data" / "cinemind.db"

MOVIES_CSV = RAW_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = RAW_DIR / "tmdb_5000_credits.csv"

TOP_CAST = 5  # number of cast members kept per movie


# ---------------------------------------------------------------------------
# 1. Helpers for parsing the JSON-like string columns
# ---------------------------------------------------------------------------
def parse_json_list(value):
    """Safely turn a string like "[{'id': 28, 'name': 'Action'}]" into a list."""
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def extract_names(value, limit=None):
    """Return a list of 'name' fields from a JSON-like string column."""
    names = [d.get("name", "") for d in parse_json_list(value) if isinstance(d, dict)]
    names = [n for n in names if n]
    return names[:limit] if limit else names


def extract_director(value):
    """Find the director in the crew list."""
    for member in parse_json_list(value):
        if isinstance(member, dict) and member.get("job") == "Director":
            return member.get("name", "")
    return ""


def squash(name):
    """'Sam Worthington' -> 'samworthington' so a full name stays ONE token
    in TF-IDF (avoids matching every 'Sam' or 'Chris')."""
    return name.replace(" ", "").lower()


# ---------------------------------------------------------------------------
# 2. Load, merge, clean
# ---------------------------------------------------------------------------
def load_and_merge():
    if not MOVIES_CSV.exists() or not CREDITS_CSV.exists():
        raise FileNotFoundError(
            f"Place tmdb_5000_movies.csv and tmdb_5000_credits.csv in {RAW_DIR}"
        )

    movies = pd.read_csv(MOVIES_CSV)
    credits = pd.read_csv(CREDITS_CSV)

    # credits uses 'movie_id'; movies uses 'id'. Drop credits' duplicate title.
    credits = credits.rename(columns={"movie_id": "id"}).drop(columns=["title"])
    df = movies.merge(credits, on="id", how="inner")
    print(f"Merged dataset: {len(df)} rows")
    return df


def clean(df):
    df = df.copy()

    # --- Parse JSON-like columns ---
    df["genres_list"] = df["genres"].apply(extract_names)
    df["keywords_list"] = df["keywords"].apply(extract_names)
    df["cast_list"] = df["cast"].apply(lambda v: extract_names(v, TOP_CAST))
    df["director"] = df["crew"].apply(extract_director)

    # --- Basic cleaning ---
    df["overview"] = df["overview"].fillna("").str.strip()
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = df["release_date"].dt.year

    df = df.drop_duplicates(subset="id")
    df = df.drop_duplicates(subset=["title", "release_year"])
    df = df[df["overview"] != ""]          # semantic search needs an overview
    df = df.dropna(subset=["title"])

    df["runtime"] = df["runtime"].fillna(df["runtime"].median())
    df["release_year"] = df["release_year"].fillna(0).astype(int)
    df["vote_average"] = df["vote_average"].fillna(0.0)
    df["vote_count"] = df["vote_count"].fillna(0).astype(int)

    # --- Text columns used by the models ---
    df["genre"] = df["genres_list"].apply(lambda g: ", ".join(g))
    df["keywords_text"] = df["keywords_list"].apply(lambda k: ", ".join(k))
    df["cast_text"] = df["cast_list"].apply(lambda c: ", ".join(c))

    # Combined "soup" for TF-IDF / content-based filtering (Module 3)
    def build_soup(row):
        parts = [row["overview"]]
        parts += [squash(g) for g in row["genres_list"]] * 2   # weight genres x2
        parts += [squash(k) for k in row["keywords_list"]]
        parts += [squash(c) for c in row["cast_list"]]
        if row["director"]:
            parts += [squash(row["director"])] * 2             # weight director x2
        return " ".join(parts)

    df["soup"] = df.apply(build_soup, axis=1)

    # Natural-language text for sentence embeddings (Module 4).
    # Kept readable (no squashing) because transformer models expect real text.
    df["semantic_text"] = (
        df["title"] + ". " + df["genre"] + ". " + df["overview"] + " "
        + "Keywords: " + df["keywords_text"] + "."
    )

    out = pd.DataFrame(
        {
            "movie_id": df["id"].astype(int),
            "title": df["title"],
            "genre": df["genre"],
            "release_year": df["release_year"],
            "overview": df["overview"],
            "keywords": df["keywords_text"],
            "cast": df["cast_text"],
            "director": df["director"],
            "rating": df["vote_average"],
            "vote_count": df["vote_count"],
            "language": df["original_language"],
            "runtime": df["runtime"],
            "soup": df["soup"],
            "semantic_text": df["semantic_text"],
        }
    ).reset_index(drop=True)

    print(f"After cleaning: {len(out)} movies")
    return out


# ---------------------------------------------------------------------------
# 3. SQLite schema (from the ER diagram, Section 9)
# ---------------------------------------------------------------------------
SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS movie (
    movie_id      INTEGER PRIMARY KEY,
    title         TEXT NOT NULL,
    genre         TEXT,
    release_year  INTEGER,
    overview      TEXT,
    keywords      TEXT,
    cast          TEXT,
    director      TEXT,
    rating        REAL,
    vote_count    INTEGER,
    language      TEXT,
    runtime       REAL,
    soup          TEXT,
    semantic_text TEXT,
    avg_sentiment REAL            -- filled in by the sentiment module (Step 4)
);

CREATE TABLE IF NOT EXISTS user (
    user_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE,
    password    TEXT NOT NULL,     -- store a HASH, never plain text
    preferences TEXT               -- JSON string, e.g. {"genres": ["Sci-Fi"]}
);

CREATE TABLE IF NOT EXISTS rating (
    rating_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES user(user_id),
    movie_id     INTEGER NOT NULL REFERENCES movie(movie_id),
    rating_value REAL NOT NULL CHECK (rating_value BETWEEN 0.5 AND 5),
    UNIQUE (user_id, movie_id)
);

CREATE TABLE IF NOT EXISTS review (
    review_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    movie_id    INTEGER NOT NULL REFERENCES movie(movie_id),
    user_id     INTEGER REFERENCES user(user_id),   -- NULL for imported reviews
    review_text TEXT NOT NULL,
    sentiment   TEXT CHECK (sentiment IN ('positive', 'negative', 'neutral'))
);

CREATE TABLE IF NOT EXISTS watchlist (
    watchlist_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES user(user_id),
    movie_id     INTEGER NOT NULL REFERENCES movie(movie_id),
    added_date   TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, movie_id)
);

CREATE TABLE IF NOT EXISTS recommendation (
    recommendation_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id              INTEGER NOT NULL REFERENCES user(user_id),
    movie_id             INTEGER NOT NULL REFERENCES movie(movie_id),
    recommendation_score REAL,
    explanation          TEXT
);

CREATE INDEX IF NOT EXISTS idx_movie_title ON movie(title);
CREATE INDEX IF NOT EXISTS idx_rating_user ON rating(user_id);
CREATE INDEX IF NOT EXISTS idx_watchlist_user ON watchlist(user_id);
"""


def load_into_sqlite(movies_df):
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)
        conn.execute("DELETE FROM movie")   # makes the script safe to re-run
        movies_df.assign(avg_sentiment=None).to_sql(
            "movie", conn, if_exists="append", index=False
        )
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM movie").fetchone()[0]
        print(f"SQLite: {count} movies loaded into {DB_PATH}")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_merge()
    movies = clean(df)

    csv_path = PROCESSED_DIR / "movies_clean.csv"
    movies.to_csv(csv_path, index=False)
    print(f"Saved cleaned CSV -> {csv_path}")

    load_into_sqlite(movies)

    print("\nSample row:")
    print(movies.iloc[0][["movie_id", "title", "genre", "director", "rating"]])


if __name__ == "__main__":
    main()
