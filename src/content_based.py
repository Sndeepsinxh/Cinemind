"""
CineMind - Step 3: Content-based filtering (Module 3)
-----------------------------------------------------
TF-IDF on the combined "soup" column + cosine similarity.

Usage (from project root):
    from src.content_based import ContentBasedRecommender

    rec = ContentBasedRecommender()
    rec.recommend_similar("Avatar", n=10)
    rec.recommend_for_profile(["Avatar", "Interstellar"], n=10)

Quick test:
    python src/content_based.py "The Dark Knight"
"""

import difflib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "processed" / "movies_clean.csv"

RESULT_COLS = ["movie_id", "title", "genre", "release_year", "rating", "similarity"]


def _split(text):
    """'Action, Drama' -> {'action', 'drama'} (lower-cased set)."""
    if not isinstance(text, str) or not text.strip():
        return set()
    return {t.strip().lower() for t in text.split(",") if t.strip()}


class ContentBasedRecommender:
    def __init__(self, csv_path=DEFAULT_CSV):
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"{csv_path} not found. Run `python src/data_prep.py` first."
            )
        self.movies = pd.read_csv(csv_path).fillna("").reset_index(drop=True)

        # Sparse TF-IDF matrix: one row per movie. L2-normalised by default,
        # so a dot product between rows == cosine similarity.
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2 if len(self.movies) > 500 else 1,
            max_features=50_000,
            sublinear_tf=True,
        )
        self.tfidf = self.vectorizer.fit_transform(self.movies["soup"])

        self._title_to_idx = {
            t.lower(): i for i, t in enumerate(self.movies["title"])
        }
        self._id_to_idx = {m: i for i, m in enumerate(self.movies["movie_id"])}

    # ------------------------------------------------------------------
    # Title lookup (handles case differences and small typos)
    # ------------------------------------------------------------------
    def find_index(self, title):
        key = title.strip().lower()
        if key in self._title_to_idx:
            return self._title_to_idx[key]
        close = difflib.get_close_matches(key, self._title_to_idx.keys(), n=1, cutoff=0.6)
        if close:
            return self._title_to_idx[close[0]]
        raise KeyError(f"Movie '{title}' not found in the dataset.")

    # ------------------------------------------------------------------
    # 1. Similar movies (Scope: "Similar movie discovery")
    # ------------------------------------------------------------------
    def recommend_similar(self, title, n=10):
        idx = self.find_index(title)
        scores = linear_kernel(self.tfidf[idx], self.tfidf).ravel()
        scores[idx] = -1  # exclude the movie itself
        return self._top_n(scores, n)

    # ------------------------------------------------------------------
    # 2. Personalised: average the vectors of movies the user likes
    #    (favourites, watchlist, high ratings) into one "taste profile"
    # ------------------------------------------------------------------
    def recommend_for_profile(self, liked_titles=None, liked_ids=None, weights=None, n=10):
        indices = []
        for t in liked_titles or []:
            indices.append(self.find_index(t))
        for m in liked_ids or []:
            if m in self._id_to_idx:
                indices.append(self._id_to_idx[m])
        if not indices:
            raise ValueError("Provide at least one liked movie.")

        w = np.ones(len(indices)) if weights is None else np.asarray(weights, dtype=float)
        if len(w) != len(indices):
            raise ValueError("weights must match the number of liked movies.")

        # weighted mean of TF-IDF rows -> dense (1, n_features) profile vector
        profile = np.asarray(self.tfidf[indices].T.dot(w)).reshape(1, -1) / w.sum()
        scores = linear_kernel(profile, self.tfidf).ravel()
        scores[indices] = -1  # don't recommend what they already picked
        return self._top_n(scores, n)

    # ------------------------------------------------------------------
    # 3. Raw score vector for the hybrid module (Step 6)
    # ------------------------------------------------------------------
    def score_all_for_profile(self, liked_ids):
        """Return an array of similarity scores aligned with self.movies rows."""
        indices = [self._id_to_idx[m] for m in liked_ids if m in self._id_to_idx]
        if not indices:
            return np.zeros(len(self.movies))
        profile = np.asarray(self.tfidf[indices].mean(axis=0))
        scores = linear_kernel(profile, self.tfidf).ravel()
        scores[indices] = 0.0
        return scores

    # ------------------------------------------------------------------
    # 4. What two movies have in common (feeds Module 8 explanations)
    # ------------------------------------------------------------------
    def shared_features(self, title_a, title_b):
        a = self.movies.iloc[self.find_index(title_a)]
        b = self.movies.iloc[self.find_index(title_b)]
        return {
            "genres": sorted(_split(a["genre"]) & _split(b["genre"])),
            "keywords": sorted(_split(a["keywords"]) & _split(b["keywords"])),
            "cast": sorted(_split(a["cast"]) & _split(b["cast"])),
            "director": a["director"] if a["director"] and a["director"] == b["director"] else None,
        }

    # ------------------------------------------------------------------
    def _top_n(self, scores, n):
        top = np.argsort(-scores)[:n]
        out = self.movies.iloc[top].copy()
        out["similarity"] = np.round(scores[top], 4)
        return out[RESULT_COLS].reset_index(drop=True)


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "Avatar"
    recommender = ContentBasedRecommender()
    print(f"Movies similar to '{query}':\n")
    print(recommender.recommend_similar(query, n=10).to_string(index=False))
