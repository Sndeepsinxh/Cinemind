"""
CineMind - Step 4: NLP & semantic search (Module 4)
---------------------------------------------------
Embeds every movie's `semantic_text` with a Sentence Transformer and finds
the movies closest in meaning to a natural-language query.

    from src.semantic_search import SemanticSearch

    ss = SemanticSearch()        # first run encodes all movies (~1-3 min on CPU),
                                 # later runs load the cached embeddings instantly
    ss.search("emotional science-fiction movie with a surprising ending", n=10)
    ss.search("funny romantic movie", genre="Comedy", year_min=2000)

Quick test:
    python src/semantic_search.py "a motivational movie with a positive ending"
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_CSV = PROCESSED_DIR / "movies_clean.csv"

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim, fast on CPU, good quality
RESULT_COLS = ["movie_id", "title", "genre", "release_year", "rating", "similarity"]


# ---------------------------------------------------------------------------
# Light rule-based parsing of year hints in a query
# ---------------------------------------------------------------------------
def extract_year_filters(query):
    """
    'sci-fi after 2010'   -> (2011, None)
    'thriller before 2000'-> (None, 1999)
    'comedy from the 90s' -> (1990, 1999)
    'movie from 2015'     -> (2015, 2015)
    Returns (year_min, year_max); either may be None.
    """
    q = query.lower()

    m = re.search(r"\b(?:after|since)\s+((?:19|20)\d{2})\b", q)
    if m:
        return int(m.group(1)) + (1 if "after" in m.group(0) else 0), None

    m = re.search(r"\bbefore\s+((?:19|20)\d{2})\b", q)
    if m:
        return None, int(m.group(1)) - 1

    m = re.search(r"\b(?:the\s+)?((?:19|20)\d0|\d0)['’]?s\b", q)     # 90s, 1990s, 2000s
    if m:
        d = int(m.group(1))
        start = d if d >= 1000 else (1900 + d if d >= 30 else 2000 + d)
        return start, start + 9

    m = re.search(r"\b(?:from|in)\s+((?:19|20)\d{2})\b", q)
    if m:
        y = int(m.group(1))
        return y, y

    return None, None


class SemanticSearch:
    def __init__(self, csv_path=DEFAULT_CSV, model_name=MODEL_NAME,
                 cache_dir=PROCESSED_DIR, model=None):
        """`model` can be injected (e.g. in tests); otherwise it is loaded lazily."""
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"{csv_path} not found. Run `python src/data_prep.py` first."
            )
        self.movies = pd.read_csv(csv_path).fillna("").reset_index(drop=True)
        self.model_name = model_name
        self._model = model
        self.cache_dir = Path(cache_dir)
        self.embeddings = self._load_or_build_embeddings()

    # ------------------------------------------------------------------
    # Model + embeddings (cached on disk)
    # ------------------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _fingerprint(self):
        """Changes whenever the movie set, the text, or the model changes,
        so a stale cache is never used by accident."""
        h = hashlib.md5()
        h.update(self.model_name.encode())
        h.update(",".join(map(str, self.movies["movie_id"])).encode())
        h.update(self.movies["semantic_text"].str.len().sum().astype(str).encode())
        return h.hexdigest()

    def _encode(self, texts, show_progress=False):
        vecs = self.model.encode(
            list(texts),
            batch_size=64,
            show_progress_bar=show_progress,
            normalize_embeddings=True,     # unit length -> dot product == cosine
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def _load_or_build_embeddings(self):
        emb_path = self.cache_dir / "movie_embeddings.npy"
        meta_path = self.cache_dir / "movie_embeddings.json"
        fp = self._fingerprint()

        if emb_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("fingerprint") == fp:
                emb = np.load(emb_path)
                if emb.shape[0] == len(self.movies):
                    return emb

        print(f"Encoding {len(self.movies)} movies with '{self.model_name}' ...")
        emb = self._encode(self.movies["semantic_text"], show_progress=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, emb)
        meta_path.write_text(json.dumps({"fingerprint": fp, "model": self.model_name}))
        return emb

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def score_all(self, query):
        """Cosine similarity of the query to every movie (aligned with self.movies).
        Also used by the hybrid module (Step 6) and the mood module."""
        q = self._encode([query])[0]
        return self.embeddings @ q

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(self, query, n=10, genre=None, year_min=None, year_max=None,
               min_rating=None, min_votes=0, language=None, parse_years=True):
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        if parse_years and year_min is None and year_max is None:
            year_min, year_max = extract_year_filters(query)

        scores = self.score_all(query)
        mask = self._filter_mask(genre, year_min, year_max, min_rating, min_votes, language)
        scores = np.where(mask, scores, -np.inf)

        n = min(n, int(mask.sum()))
        if n == 0:
            return pd.DataFrame(columns=RESULT_COLS)

        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        out = self.movies.iloc[top].copy()
        out["similarity"] = np.round(scores[top], 4)
        return out[RESULT_COLS].reset_index(drop=True)

    def _filter_mask(self, genre, year_min, year_max, min_rating, min_votes, language):
        m = self.movies
        mask = np.ones(len(m), dtype=bool)
        if genre:
            mask &= m["genre"].str.contains(genre, case=False, regex=False).to_numpy()
        if year_min is not None:
            mask &= (m["release_year"] >= year_min).to_numpy()
        if year_max is not None:
            mask &= ((m["release_year"] <= year_max) & (m["release_year"] > 0)).to_numpy()
        if min_rating is not None:
            mask &= (m["rating"] >= min_rating).to_numpy()
        if min_votes:
            mask &= (m["vote_count"] >= min_votes).to_numpy()
        if language:
            mask &= (m["language"].str.lower() == language.lower()).to_numpy()
        return mask


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "an emotional science-fiction movie with a surprising ending"
    ss = SemanticSearch()
    print(f"Query: {q}\n")
    print(ss.search(q, n=10, min_votes=100).to_string(index=False))
