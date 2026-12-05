"""
CineMind - Step 6: Collaborative filtering (Module 3)
------------------------------------------------------
Matrix-factorisation (SVD) recommender trained on MovieLens ratings
(Koren, Bell & Volinsky, 2009 - see bibliography item 3).

MovieLens IDs are NOT the same as TMDB IDs used elsewhere in CineMind, so
this module uses MovieLens' own `links.csv` to translate `movieId` ->
`tmdbId`, which is the same ID as `movie_id` everywhere else in the project.

Files needed (download the "ml-latest-small" dataset from grouplens.org):
    data/raw/ratings.csv   (userId, movieId, rating, timestamp)
    data/raw/links.csv     (movieId, imdbId, tmdbId)

Usage:
    from src.collaborative import CollaborativeRecommender

    cf = CollaborativeRecommender()          # trains once, ~seconds for ml-latest-small
    cf.recommend_for_user(user_id=1, n=10)
    cf.predict(user_id=1, movie_id=19995)
    cf.evaluate()                            # RMSE / MAE on a held-out split

CLI:
    python src/collaborative.py evaluate
    python src/collaborative.py recommend 1
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

DEFAULT_RATINGS_CSV = RAW_DIR / "ratings.csv"
DEFAULT_LINKS_CSV = RAW_DIR / "links.csv"
DEFAULT_MOVIES_CSV = PROCESSED_DIR / "movies_clean.csv"

RESULT_COLS = ["movie_id", "title", "genre", "release_year", "rating", "predicted_rating"]


class CollaborativeRecommender:
    def __init__(
        self,
        ratings_csv=DEFAULT_RATINGS_CSV,
        links_csv=DEFAULT_LINKS_CSV,
        movies_csv=DEFAULT_MOVIES_CSV,
        n_factors=50,
        min_ratings_per_user=5,
        min_ratings_per_movie=5,
        rating_scale=(0.5, 5.0),
    ):
        ratings_csv, links_csv, movies_csv = Path(ratings_csv), Path(links_csv), Path(movies_csv)
        for p in (ratings_csv, links_csv, movies_csv):
            if not p.exists():
                raise FileNotFoundError(f"{p} not found.")

        self.n_factors = n_factors
        self.rating_scale = rating_scale
        self.movies = pd.read_csv(movies_csv)
        self._valid_movie_ids = set(self.movies["movie_id"])

        ratings = self._load_and_map_ratings(ratings_csv, links_csv)
        ratings = self._filter_sparse(ratings, min_ratings_per_user, min_ratings_per_movie)
        if ratings.empty:
            raise ValueError(
                "No ratings left after filtering/mapping. Check links.csv coverage "
                "or lower min_ratings_per_user / min_ratings_per_movie."
            )
        self.ratings = ratings
        self._fit(ratings)

    # ------------------------------------------------------------------
    # Data prep
    # ------------------------------------------------------------------
    def _load_and_map_ratings(self, ratings_csv, links_csv):
        ratings = pd.read_csv(ratings_csv)[["userId", "movieId", "rating"]]
        links = pd.read_csv(links_csv)[["movieId", "tmdbId"]].dropna()
        links["tmdbId"] = links["tmdbId"].astype(int)

        merged = ratings.merge(links, on="movieId", how="inner")
        merged = merged[merged["tmdbId"].isin(self._valid_movie_ids)]
        merged = merged.rename(columns={"tmdbId": "movie_id"})[["userId", "movie_id", "rating"]]

        dropped = len(ratings) - len(merged)
        print(f"Mapped MovieLens -> TMDB: kept {len(merged)} ratings, "
              f"dropped {dropped} (no tmdbId match or movie not in our catalog).")
        return merged

    def _filter_sparse(self, ratings, min_user, min_movie):
        """Drop users/movies with too few ratings - reduces noise from a single
        rating dominating a factor. Iterated once each way since filtering one
        side can push the other below its own threshold."""
        for _ in range(2):
            user_counts = ratings["userId"].value_counts()
            ratings = ratings[ratings["userId"].isin(user_counts[user_counts >= min_user].index)]
            movie_counts = ratings["movie_id"].value_counts()
            ratings = ratings[ratings["movie_id"].isin(movie_counts[movie_counts >= min_movie].index)]
        return ratings

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _fit(self, ratings):
        self.user_ids = np.sort(ratings["userId"].unique())
        self.item_ids = np.sort(ratings["movie_id"].unique())
        self._user_idx = {u: i for i, u in enumerate(self.user_ids)}
        self._item_idx = {m: i for i, m in enumerate(self.item_ids)}

        n_users, n_items = len(self.user_ids), len(self.item_ids)

        # Per-user mean rating (bias term) - centering the matrix around each
        # user's own average is standard practice for SVD-based CF, since
        # users' overall generosity/harshness would otherwise be learned as
        # signal rather than removed as noise.
        self.user_mean = ratings.groupby("userId")["rating"].mean().reindex(self.user_ids).values
        self.global_mean = ratings["rating"].mean()

        rows = ratings["userId"].map(self._user_idx).values
        cols = ratings["movie_id"].map(self._item_idx).values
        centered = ratings["rating"].values - self.user_mean[rows]

        matrix = csr_matrix((centered, (rows, cols)), shape=(n_users, n_items))

        k = min(self.n_factors, max(1, min(n_users, n_items) - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=42)
        self.user_factors = self.svd.fit_transform(matrix)          # (n_users, k)
        self.item_factors = self.svd.components_.T                  # (n_items, k)

        print(f"Trained SVD: {n_users} users x {n_items} items, {k} latent factors.")

        # Which movies has each user already rated? (to exclude from recs)
        self._seen = ratings.groupby("userId")["movie_id"].apply(set).to_dict()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, user_id, movie_id):
        lo, hi = self.rating_scale
        if user_id not in self._user_idx:
            return round(self.global_mean, 3)          # cold-start user -> global average
        if movie_id not in self._item_idx:
            return round(self.user_mean[self._user_idx[user_id]], 3)  # cold-start item -> user average

        u, m = self._user_idx[user_id], self._item_idx[movie_id]
        pred = self.user_mean[u] + self.user_factors[u].dot(self.item_factors[m])
        return round(float(np.clip(pred, lo, hi)), 3)

    def score_all_for_user(self, user_id):
        """Predicted rating for every movie in self.movies (aligned rows), for
        the hybrid module. Movies outside the training catalog get the
        user's (or global) mean rating rather than 0, so they don't get
        unfairly zeroed out in the hybrid blend."""
        lo, hi = self.rating_scale
        baseline = (
            self.user_mean[self._user_idx[user_id]]
            if user_id in self._user_idx else self.global_mean
        )
        scores = np.full(len(self.movies), baseline, dtype=float)

        if user_id in self._user_idx:
            u = self._user_idx[user_id]
            preds = self.user_mean[u] + self.user_factors[u].dot(self.item_factors.T)
            preds = np.clip(preds, lo, hi)
            id_to_row = {mid: i for i, mid in enumerate(self.movies["movie_id"])}
            for item_pos, mid in enumerate(self.item_ids):
                if mid in id_to_row:
                    scores[id_to_row[mid]] = preds[item_pos]
        return scores

    def recommend_for_user(self, user_id, n=10, exclude_seen=True):
        scores = self.score_all_for_user(user_id)
        mask = np.ones(len(self.movies), dtype=bool)
        if exclude_seen:
            seen = self._seen.get(user_id, set())
            mask &= ~self.movies["movie_id"].isin(seen).to_numpy()

        scores = np.where(mask, scores, -np.inf)
        n = min(n, int(mask.sum()))
        top = np.argsort(-scores)[:n]
        out = self.movies.iloc[top].copy()
        out["predicted_rating"] = np.round(scores[top], 3)
        return out[RESULT_COLS].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Evaluation (Step 10: Model evaluation)
    # ------------------------------------------------------------------
    def evaluate(self, test_size=0.2, random_state=42):
        """Hold out a random slice of ratings, retrain on the rest, and
        report RMSE / MAE on the held-out ratings. Prints the numbers to
        use in your testing chapter."""
        rng = np.random.RandomState(random_state)
        shuffled = self.ratings.sample(frac=1, random_state=rng)
        cut = int(len(shuffled) * (1 - test_size))
        train, test = shuffled.iloc[:cut], shuffled.iloc[cut:]

        temp = CollaborativeRecommender.__new__(CollaborativeRecommender)
        temp.n_factors, temp.rating_scale = self.n_factors, self.rating_scale
        temp.movies, temp._valid_movie_ids = self.movies, self._valid_movie_ids
        temp.ratings = train
        temp._fit(train)

        preds = np.array([temp.predict(u, m) for u, m in zip(test["userId"], test["movie_id"])])
        actual = test["rating"].values
        rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))
        mae = float(np.mean(np.abs(preds - actual)))

        print(f"Evaluated on {len(test)} held-out ratings (train={len(train)}):")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        return {"rmse": rmse, "mae": mae, "n_test": len(test)}


# ---------------------------------------------------------------------------
# Optional: load MovieLens users/ratings into the CineMind SQLite DB so
# collaborative signals are visible from the app / hybrid module too.
# ---------------------------------------------------------------------------
def import_movielens_to_db(db_path, ratings_csv=DEFAULT_RATINGS_CSV,
                            links_csv=DEFAULT_LINKS_CSV, movies_csv=DEFAULT_MOVIES_CSV,
                            max_users=None):
    import sqlite3

    movies = pd.read_csv(movies_csv)
    valid_ids = set(movies["movie_id"])
    ratings = pd.read_csv(ratings_csv)[["userId", "movieId", "rating"]]
    links = pd.read_csv(links_csv)[["movieId", "tmdbId"]].dropna()
    links["tmdbId"] = links["tmdbId"].astype(int)
    merged = ratings.merge(links, on="movieId", how="inner")
    merged = merged[merged["tmdbId"].isin(valid_ids)]

    if max_users:
        keep_users = merged["userId"].drop_duplicates().head(max_users)
        merged = merged[merged["userId"].isin(keep_users)]

    conn = sqlite3.connect(db_path)
    try:
        for uid in sorted(merged["userId"].unique()):
            conn.execute(
                "INSERT OR IGNORE INTO user (user_id, name, email, password, preferences) "
                "VALUES (?, ?, ?, ?, ?)",
                (int(uid), f"movielens_user_{uid}", f"ml_user_{uid}@placeholder.local",
                 "not-a-real-account", None),
            )
        conn.executemany(
            "INSERT OR IGNORE INTO rating (user_id, movie_id, rating_value) VALUES (?, ?, ?)",
            [(int(r.userId), int(r.tmdbId), float(r.rating)) for r in merged.itertuples()],
        )
        conn.commit()
        print(f"Imported {len(merged)} ratings from {merged['userId'].nunique()} MovieLens users.")
    finally:
        conn.close()


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    cf = CollaborativeRecommender()
    if command == "evaluate":
        cf.evaluate()
    elif command == "recommend":
        uid = int(sys.argv[2]) if len(sys.argv) > 2 else int(cf.user_ids[0])
        print(f"Recommendations for user {uid}:\n")
        print(cf.recommend_for_user(uid, n=10).to_string(index=False))
    else:
        print(__doc__)
