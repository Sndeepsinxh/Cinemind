"""
CineMind backend - database.py
--------------------------------
SQLAlchemy engine/session setup plus ORM models mapped onto the SAME
SQLite schema that src/data_prep.py created (Section 9's ER diagram).
Because the table and column names match exactly, this can point at the
same data/cinemind.db file that the ML scripts already populate.
"""

import os
from pathlib import Path

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text, ForeignKey, CheckConstraint,
    UniqueConstraint, DateTime, func,
)
from sqlalchemy.orm import declarative_base, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "cinemind.db"

# Allow overriding via an environment variable for tests/deployment.
DB_PATH = Path(os.environ.get("CINEMIND_DB_PATH", DEFAULT_DB_PATH))
SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

# check_same_thread=False is required for SQLite + FastAPI, since FastAPI can
# serve a single session from a different thread than the one that created it.
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM models - one per entity in the Section 9 ER diagram
# ---------------------------------------------------------------------------
class Movie(Base):
    __tablename__ = "movie"

    movie_id = Column(Integer, primary_key=True)
    title = Column(String, nullable=False)
    genre = Column(String)
    release_year = Column(Integer)
    overview = Column(Text)
    keywords = Column(Text)
    cast = Column(Text)
    director = Column(String)
    rating = Column(Float)          # TMDB's own rating (vote_average)
    vote_count = Column(Integer)
    language = Column(String)
    runtime = Column(Float)
    soup = Column(Text)             # internal - used by content_based.py
    semantic_text = Column(Text)    # internal - used by semantic_search.py
    avg_sentiment = Column(Float)   # kept in sync by src/sentiment.py


class User(Base):
    __tablename__ = "user"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    email = Column(String, nullable=False, unique=True)
    password = Column(String, nullable=False)   # bcrypt HASH - never plain text
    preferences = Column(Text)                  # JSON string, e.g. {"genres": [...]}


class Rating(Base):
    __tablename__ = "rating"

    rating_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("user.user_id"), nullable=False)
    movie_id = Column(Integer, ForeignKey("movie.movie_id"), nullable=False)
    rating_value = Column(Float, nullable=False)

    __table_args__ = (
        CheckConstraint("rating_value BETWEEN 0.5 AND 5", name="ck_rating_range"),
        UniqueConstraint("user_id", "movie_id", name="uq_user_movie_rating"),
    )


class Review(Base):
    __tablename__ = "review"

    review_id = Column(Integer, primary_key=True, autoincrement=True)
    movie_id = Column(Integer, ForeignKey("movie.movie_id"), nullable=False)
    user_id = Column(Integer, ForeignKey("user.user_id"))   # nullable: imported reviews
    review_text = Column(Text, nullable=False)
    sentiment = Column(String)   # 'positive' | 'negative' | 'neutral'


class Watchlist(Base):
    __tablename__ = "watchlist"

    watchlist_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("user.user_id"), nullable=False)
    movie_id = Column(Integer, ForeignKey("movie.movie_id"), nullable=False)
    added_date = Column(DateTime, server_default=func.current_timestamp())

    __table_args__ = (UniqueConstraint("user_id", "movie_id", name="uq_user_movie_watchlist"),)


class Recommendation(Base):
    __tablename__ = "recommendation"

    recommendation_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("user.user_id"), nullable=False)
    movie_id = Column(Integer, ForeignKey("movie.movie_id"), nullable=False)
    recommendation_score = Column(Float)
    explanation = Column(Text)


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------
def get_db():
    """Yields a session per-request and always closes it, even on error."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create any tables that don't already exist. Safe to call every startup:
    it does NOT touch tables that data_prep.py already created and filled."""
    Base.metadata.create_all(bind=engine)
