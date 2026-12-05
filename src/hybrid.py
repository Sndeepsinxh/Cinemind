"""
CineMind - Step 7: Hybrid recommendation engine (Module 3) +
                   Explainable recommendations (Module 8)
--------------------------------------------------------------
Combines four signals into one ranked list:

    content    - TF-IDF similarity to the user's liked movies      (content_based.py)
    semantic   - meaning-based match to a natural-language query   (semantic_search.py)
    collaborative - predicted rating from similar users' taste     (collaborative.py)
    sentiment  - how positively other viewers reviewed the movie   (sentiment.py, via DB)

Each signal is optional: if the user has no rating history, `collaborative`
is skipped and its weight is redistributed across the other signals rather
than treating the missing signal as zero (which would unfairly punish new
users - a deliberate cold-start choice).

Usage:
    from src.hybrid import HybridRecommender

    hybrid = HybridRecommender()          # loads/trains sub-recommenders lazily
    hybrid.recommend(
        user_id=1,
        liked_titles=["Avatar", "Interstellar"],
        query="an emotional sci-fi movie with a surprising ending",
        n=10,
    )

CLI:
    python src/hybrid.py --query "funny romantic movie" --liked Avatar
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_MOVIES_CSV = PROCESSED_DIR / "movies_clean.csv"
DEFAULT_DB = ROOT / "data" / "cinemind.db"

DEFAULT_WEIGHTS = {"content": 0.35, "semantic": 0.25, "collaborative": 0.25, "sentiment": 0.15}

# A handful of mood -> natural-language query expansions (Module 6). A single
# word like "happy" is a weak sentence-embedding query, so it's expanded into
# a fuller description before being handed to semantic search.
MOOD_QUERIES = {
    "happy": "an upbeat, feel-good movie with a joyful and heartwarming tone",
    "emotional": "an emotional, moving story that explores deep feelings",
    "romantic": "a romantic movie about love and relationships",
    "inspirational": "an inspirational, motivational story about overcoming challenges",
    "suspenseful": "a tense, suspenseful movie that keeps you on the edge of your seat",
    "relaxing": "a light, easy-going movie that is relaxing and comforting to watch",
    "thought-provoking": "a thought-provoking movie that explores deep philosophical ideas",
}

RESULT_COLS = [
    "movie_id", "title", "genre", "release_year", "rating",
    "final_score", "explanation",
]


def _normalize(arr):
    """Min-max scale to [0, 1]. A constant array (e.g. every score tied)
    is returned as all-zeros rather than dividing by zero."""
    arr = np.asarray(arr, dtype=float)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if not np.isfinite(hi - lo) or hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class HybridRecommender:
    def __init__(self, movies_csv=DEFAULT_MOVIES_CSV, db_path=DEFAULT_DB,
                 content=None, semantic=None, collaborative=None,
                 weights=None):
        movies_csv = Path(movies_csv)
        if not movies_csv.exists():
            raise FileNotFoundError(f"{movies_csv} not found. Run data_prep.py first.")

        self.movies = pd.read_csv(movies_csv).fillna("").reset_index(drop=True)
        self.db_path = Path(db_path)
        self.weights = dict(weights or DEFAULT_WEIGHTS)

        # Sub-recommenders can be injected (tests, or to reuse already-built
        # instances) or left None to be built lazily on first use, since
        # semantic/collaborative are the expensive ones to construct.
        self._content = content
        self._semantic = semantic
        self._collaborative = collaborative

        self.movies["avg_sentiment"] = self._load_sentiment_column()

    # ------------------------------------------------------------------
    # Lazy accessors
    # ------------------------------------------------------------------
    @property
    def content(self):
        if self._content is None:
            from src.content_based import ContentBasedRecommender
            self._content = ContentBasedRecommender()
        return self._content

    @property
    def semantic(self):
        if self._semantic is None:
            from src.semantic_search import SemanticSearch
            self._semantic = SemanticSearch()
        return self._semantic

    @property
    def collaborative(self):
        if self._collaborative is None:
            from src.collaborative import CollaborativeRecommender
            self._collaborative = CollaborativeRecommender()
        return self._collaborative

    def _load_sentiment_column(self):
        if not self.db_path.exists():
            return np.zeros(len(self.movies))
        try:
            conn = sqlite3.connect(self.db_path)
            db_sent = pd.read_sql(
                "SELECT movie_id, avg_sentiment FROM movie", conn
            )
            conn.close()
            merged = self.movies[["movie_id"]].merge(db_sent, on="movie_id", how="left")
            return merged["avg_sentiment"].fillna(0.0).to_numpy()
        except Exception:
            return np.zeros(len(self.movies))

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def recommend(self, user_id=None, liked_titles=None, liked_ids=None,
                  query=None, mood=None, n=10, exclude_ids=None, explain=True):
        liked_ids = self._resolve_liked_ids(liked_titles, liked_ids)

        if mood and not query:
            query = MOOD_QUERIES.get(mood.lower(), mood)

        signals, active_weights = self._gather_signals(user_id, liked_ids, query)
        normalized = {name: _normalize(arr) for name, arr in signals.items()}
        final = np.zeros(len(self.movies))
        for name, arr in normalized.items():
            final += active_weights[name] * arr

        mask = np.ones(len(self.movies), dtype=bool)
        exclude = set(liked_ids) | set(exclude_ids or [])
        if exclude:
            mask &= ~self.movies["movie_id"].isin(exclude).to_numpy()

        scores = np.where(mask, final, -np.inf)
        n = min(n, int(mask.sum()))
        top = np.argsort(-scores)[:n]

        out = self.movies.iloc[top].copy()
        out["final_score"] = np.round(scores[top], 4)

        if explain:
            out["explanation"] = [
                self._explain(self.movies.iloc[i], liked_ids, query, normalized, i)
                for i in top
            ]
        else:
            out["explanation"] = ""

        return out[RESULT_COLS].reset_index(drop=True)

    # ------------------------------------------------------------------
    def _resolve_liked_ids(self, liked_titles, liked_ids):
        ids = set(liked_ids or [])
        for t in liked_titles or []:
            idx = self.content.find_index(t)
            ids.add(int(self.content.movies.iloc[idx]["movie_id"]))
        return list(ids)

    def _gather_signals(self, user_id, liked_ids, query):
        signals = {}

        if liked_ids:
            signals["content"] = self.content.score_all_for_profile(liked_ids)

        if query:
            try:
                signals["semantic"] = self.semantic.score_all(query)
            except FileNotFoundError:
                pass  # embeddings/model not available - skip this signal

        if user_id is not None:
            try:
                cf = self.collaborative
                if user_id in cf._user_idx:
                    signals["collaborative"] = cf.score_all_for_user(user_id)
            except (FileNotFoundError, ValueError):
                pass  # MovieLens files missing or user unknown - skip

        signals["sentiment"] = self.movies["avg_sentiment"].to_numpy()

        # Redistribute weight from any signal that had nothing to contribute
        # (e.g. no liked_ids -> no content signal) across the ones that did,
        # so a missing signal never silently shrinks every score toward 0.
        active = [k for k in self.weights if k in signals]
        total = sum(self.weights[k] for k in active) or 1.0
        active_weights = {k: self.weights[k] / total for k in active}
        return signals, active_weights

    # ------------------------------------------------------------------
    # Module 8: explanations
    # ------------------------------------------------------------------
    def _explain(self, movie, liked_ids, query, normalized, row_idx):
        """`normalized` holds each signal's [0,1] score per movie; a signal is
        only mentioned when it actually contributed strongly to THIS movie
        (score above SIGNAL_THRESHOLD), not merely because it was active for
        the request - otherwise every result in a batch gets the same
        boilerplate reason regardless of whether it earned it."""
        SIGNAL_THRESHOLD = 0.5
        reasons = []

        if "content" in normalized and liked_ids and normalized["content"][row_idx] >= SIGNAL_THRESHOLD:
            best_liked, best_shared = self._best_shared_features(movie, liked_ids)
            if best_shared and best_liked:
                bits = []
                if best_shared["genres"]:
                    bits.append(f"the {', '.join(best_shared['genres'][:2])} genre")
                if best_shared["director"]:
                    bits.append(f"director {best_shared['director']}")
                if best_shared["keywords"]:
                    bits.append(f"themes like {', '.join(best_shared['keywords'][:2])}")
                if bits:
                    reasons.append(
                        f"shares {', and '.join(bits)} with '{best_liked}', which you liked"
                    )

        if "semantic" in normalized and query and normalized["semantic"][row_idx] >= SIGNAL_THRESHOLD:
            reasons.append(f"closely matches your search for \"{query}\"")

        if "collaborative" in normalized and normalized["collaborative"][row_idx] >= SIGNAL_THRESHOLD:
            reasons.append("was highly rated by users with similar taste to you")

        sentiment = movie.get("avg_sentiment", 0.0)
        if sentiment >= 0.3:
            reasons.append("has largely positive viewer reviews")
        elif sentiment <= -0.3:
            reasons.append("has mixed-to-negative viewer reviews, so watch with tempered expectations")

        if not reasons:
            if movie.get("rating", 0) >= 7.5:
                reasons.append("is a highly-rated movie overall")
            else:
                reasons.append("matches your overall preferences")

        return "Recommended because it " + "; and ".join(reasons) + "."

    def _best_shared_features(self, movie, liked_ids):
        best_count, best_title, best_feats = 0, None, None
        id_to_title = dict(zip(self.movies["movie_id"], self.movies["title"]))
        for lid in liked_ids:
            liked_title = id_to_title.get(lid)
            if not liked_title:
                continue
            try:
                feats = self.content.shared_features(liked_title, movie["title"])
            except KeyError:
                continue
            count = len(feats["genres"]) + len(feats["keywords"]) + (1 if feats["director"] else 0)
            if count > best_count:
                best_count, best_title, best_feats = count, liked_title, feats
        return best_title, best_feats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CineMind hybrid recommender")
    parser.add_argument("--liked", nargs="*", default=[], help="Titles you like")
    parser.add_argument("--query", default=None, help="Natural-language search")
    parser.add_argument("--mood", default=None, help="e.g. happy, emotional, suspenseful")
    parser.add_argument("--user", type=int, default=None, help="User ID for collaborative signal")
    parser.add_argument("-n", type=int, default=10)
    args = parser.parse_args()

    hybrid = HybridRecommender()
    result = hybrid.recommend(
        user_id=args.user, liked_titles=args.liked, query=args.query,
        mood=args.mood, n=args.n,
    )
    with pd.option_context("display.max_colwidth", 80):
        print(result.to_string(index=False))
