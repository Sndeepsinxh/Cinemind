"""
CineMind - Step 5: Sentiment & review analysis (Module 5)
----------------------------------------------------------
Since we're using the IMDB 50K dataset only to build/validate the sentiment
model (it isn't linked to specific movies), this module has two jobs:

  1. Classify any piece of review text as positive / negative / neutral,
     using VADER (rule-based, no training data needed).
  2. Evaluate that classifier against the labelled IMDB 50K dataset, so you
     have an accuracy/F1 number for your report (Step 10: Model evaluation).

Real per-movie reviews come from users writing them inside the CineMind app
(the REVIEW table: movie_id, user_id, review_text). Every time a review is
added, this module scores it and refreshes that movie's `avg_sentiment`.

Usage:
    from src.sentiment import SentimentAnalyzer, add_review, evaluate_on_imdb

    sa = SentimentAnalyzer()
    sa.classify("This movie was absolutely wonderful, I loved it!")
    # -> {'label': 'positive', 'compound': 0.86}

    add_review(db_path, movie_id=1, user_id=1, review_text="Amazing film!")

    evaluate_on_imdb("data/raw/imdb_50k.csv")   # prints accuracy / F1 / confusion matrix

CLI:
    python src/sentiment.py classify "I loved this movie, it was fantastic"
    python src/sentiment.py evaluate data/raw/imdb_50k.csv
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "cinemind.db"

POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


class SentimentAnalyzer:
    """
    Wraps VADER (vaderSentiment). VADER is a rule/lexicon-based analyzer
    tuned for short, informal text like reviews and social media, and it
    needs no training data or GPU.

    Install with: pip install vaderSentiment

    If the package isn't installed, a tiny built-in fallback lexicon is used
    instead so the rest of the pipeline can still run. The fallback is for
    development only, e.g. when offline - swap to real VADER before you
    report evaluation numbers.
    """

    def __init__(self):
        self._analyzer = None
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._analyzer = SentimentIntensityAnalyzer()
            self._backend = "vader"
        except ImportError:
            self._analyzer = _FallbackAnalyzer()
            self._backend = "fallback"
            print(
                "[sentiment] vaderSentiment not installed - using a tiny "
                "built-in fallback lexicon. Run `pip install vaderSentiment` "
                "for real results.",
                file=sys.stderr,
            )

    @property
    def backend(self):
        return self._backend

    def classify(self, text):
        """Return {'label': 'positive'|'negative'|'neutral', 'compound': float}."""
        if not isinstance(text, str) or not text.strip():
            return {"label": "neutral", "compound": 0.0}

        compound = self._analyzer.polarity_scores(text)["compound"]
        if compound >= POSITIVE_THRESHOLD:
            label = "positive"
        elif compound <= NEGATIVE_THRESHOLD:
            label = "negative"
        else:
            label = "neutral"
        return {"label": label, "compound": round(compound, 4)}

    def classify_batch(self, texts):
        return [self.classify(t) for t in texts]


class _FallbackAnalyzer:
    """Minimal lexicon-based stand-in used only when vaderSentiment isn't
    installed. Not a substitute for VADER in the final report."""

    _POS = {"good", "great", "excellent", "amazing", "wonderful", "love", "loved",
            "best", "fantastic", "brilliant", "enjoyed", "beautiful", "perfect",
            "happy", "positive", "recommend", "masterpiece", "fun", "funny"}
    _NEG = {"bad", "worst", "terrible", "awful", "boring", "hate", "hated",
            "poor", "disappointing", "waste", "dull", "weak", "negative",
            "horrible", "mediocre", "annoying", "predictable"}
    _NEGATORS = {"not", "no", "never", "n't"}

    def polarity_scores(self, text):
        words = text.lower().replace(".", " ").replace(",", " ").split()
        score = 0
        for i, w in enumerate(words):
            negate = i > 0 and words[i - 1] in self._NEGATORS
            if w in self._POS:
                score += -1 if negate else 1
            elif w in self._NEG:
                score += 1 if negate else -1
        compound = max(-1.0, min(1.0, score / max(len(words) ** 0.5, 1)))
        return {"compound": compound}


# ---------------------------------------------------------------------------
# Part 1: Evaluate the classifier on the labelled IMDB 50K dataset
# ---------------------------------------------------------------------------
def evaluate_on_imdb(csv_path, text_col="review", label_col="sentiment", sample_size=None):
    """
    Expects the standard IMDB 50K CSV: columns 'review' (text) and
    'sentiment' ('positive' / 'negative'). Prints accuracy, precision,
    recall, F1, and a confusion matrix - use these numbers in your
    Step 10 (Model evaluation) testing section.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found.")

    df = pd.read_csv(csv_path)
    if sample_size:
        df = df.sample(n=min(sample_size, len(df)), random_state=42)

    sa = SentimentAnalyzer()
    df = df.dropna(subset=[text_col, label_col]).copy()
    df["true_label"] = df[label_col].str.lower().str.strip()
    df["pred_label"] = [sa.classify(t)["label"] for t in df[text_col]]

    # IMDB has no 'neutral' ground truth, so a predicted 'neutral' always
    # counts as a miss - reported as its own row, not silently dropped.
    labels = ["positive", "negative", "neutral"]
    counts = {l: {"tp": 0, "fp": 0, "fn": 0} for l in labels}
    correct = 0
    matrix = pd.crosstab(df["true_label"], df["pred_label"], dropna=False)

    for true, pred in zip(df["true_label"], df["pred_label"]):
        if true == pred:
            correct += 1
            counts[true]["tp"] += 1
        else:
            counts[pred]["fp"] += 1
            counts[true]["fn"] += 1

    accuracy = correct / len(df)
    print(f"Backend: {sa.backend}")
    print(f"Samples evaluated: {len(df)}")
    print(f"Accuracy: {accuracy:.4f}\n")
    print("Confusion matrix (rows = true label, cols = predicted):")
    print(matrix, "\n")

    print(f"{'Label':<10}{'Precision':>10}{'Recall':>10}{'F1':>10}")
    for l in labels:
        tp, fp, fn = counts[l]["tp"], counts[l]["fp"], counts[l]["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        print(f"{l:<10}{precision:>10.3f}{recall:>10.3f}{f1:>10.3f}")

    return {"accuracy": accuracy, "confusion_matrix": matrix}


# ---------------------------------------------------------------------------
# Part 2: Score real in-app reviews and keep movie.avg_sentiment up to date
# ---------------------------------------------------------------------------
def add_review(db_path, movie_id, review_text, user_id=None, analyzer=None):
    """Classify a new review, store it, and refresh the movie's avg_sentiment.
    user_id may be None for reviews imported from an external source."""
    sa = analyzer or SentimentAnalyzer()
    result = sa.classify(review_text)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO review (movie_id, user_id, review_text, sentiment) "
            "VALUES (?, ?, ?, ?)",
            (movie_id, user_id, review_text, result["label"]),
        )
        conn.commit()
        _refresh_movie_sentiment(conn, movie_id)
        conn.commit()
    finally:
        conn.close()
    return result


def _refresh_movie_sentiment(conn, movie_id):
    """avg_sentiment stored as a -1..1 score: positive=+1, neutral=0, negative=-1,
    averaged over all reviews for that movie."""
    rows = conn.execute(
        "SELECT sentiment FROM review WHERE movie_id = ?", (movie_id,)
    ).fetchall()
    if not rows:
        return
    mapping = {"positive": 1, "neutral": 0, "negative": -1}
    scores = [mapping.get(r[0], 0) for r in rows]
    avg = sum(scores) / len(scores)
    conn.execute(
        "UPDATE movie SET avg_sentiment = ? WHERE movie_id = ?", (avg, movie_id)
    )


def refresh_all_movie_sentiments(db_path):
    """Recompute avg_sentiment for every movie that has at least one review.
    Useful after a bulk import of reviews."""
    conn = sqlite3.connect(db_path)
    try:
        movie_ids = [
            r[0] for r in conn.execute("SELECT DISTINCT movie_id FROM review")
        ]
        for mid in movie_ids:
            _refresh_movie_sentiment(conn, mid)
        conn.commit()
        print(f"Refreshed avg_sentiment for {len(movie_ids)} movies.")
    finally:
        conn.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    command = sys.argv[1]
    if command == "classify":
        text = " ".join(sys.argv[2:]) or "This movie was okay, nothing special."
        print(SentimentAnalyzer().classify(text))
    elif command == "evaluate":
        path = sys.argv[2] if len(sys.argv) > 2 else "data/raw/imdb_50k.csv"
        evaluate_on_imdb(path, sample_size=5000)
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
