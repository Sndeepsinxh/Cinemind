"""
CineMind backend - schemas.py
--------------------------------
Pydantic models: what the API accepts (request bodies) and returns
(response bodies). Kept separate from database.py's SQLAlchemy models,
since the API surface deliberately hides internal columns like `soup`,
`semantic_text`, and password hashes.
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, EmailStr, Field


# ---------------------------------------------------------------------------
# Auth / User
# ---------------------------------------------------------------------------
class UserCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=6, description="Minimum 6 characters")


class UserOut(BaseModel):
    user_id: int
    name: str
    email: EmailStr

    class Config:
        from_attributes = True


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ---------------------------------------------------------------------------
# Movies
# ---------------------------------------------------------------------------
class MovieOut(BaseModel):
    movie_id: int
    title: str
    genre: Optional[str] = None
    release_year: Optional[int] = None
    rating: Optional[float] = None
    vote_count: Optional[int] = None
    runtime: Optional[float] = None
    director: Optional[str] = None
    avg_sentiment: Optional[float] = None
    poster_url: Optional[str] = None

    class Config:
        from_attributes = True


class MovieDetail(MovieOut):
    overview: Optional[str] = None
    keywords: Optional[str] = None
    cast: Optional[str] = None
    language: Optional[str] = None
    community_rating: Optional[float] = None   # average of in-app user ratings
    community_rating_count: int = 0


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------
class RatingCreate(BaseModel):
    movie_id: int
    rating_value: float = Field(..., ge=0.5, le=5.0)


class RatingOut(BaseModel):
    rating_id: int
    movie_id: int
    rating_value: float

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------------------
class ReviewCreate(BaseModel):
    movie_id: int
    review_text: str = Field(..., min_length=1, max_length=5000)


class ReviewOut(BaseModel):
    review_id: int
    movie_id: int
    user_id: Optional[int] = None
    review_text: str
    sentiment: Optional[str] = None

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------
class WatchlistCreate(BaseModel):
    movie_id: int


class WatchlistOut(BaseModel):
    watchlist_id: int
    movie_id: int
    title: str
    added_date: Optional[datetime] = None

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------
class RecommendationOut(BaseModel):
    movie_id: int
    title: str
    genre: Optional[str] = None
    release_year: Optional[int] = None
    rating: Optional[float] = None
    final_score: float
    explanation: str
    poster_url: Optional[str] = None


class RecommendationRequest(BaseModel):
    query: Optional[str] = Field(None, description="Natural-language search, e.g. "
                                  "'an emotional sci-fi movie with a surprising ending'")
    mood: Optional[str] = Field(None, description="happy, emotional, romantic, "
                                 "inspirational, suspenseful, relaxing, thought-provoking")
    liked_titles: List[str] = Field(default_factory=list)
    n: int = Field(10, ge=1, le=50)
    use_history: bool = Field(
        True, description="If logged in, also personalize using the user's own "
        "ratings and watchlist, not just the fields above."
    )


# ---------------------------------------------------------------------------
# Conversational AI (Module 7)
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(..., description="Returned by POST /chat/start; "
                             "reuse it for every message in the same conversation.")


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    done: bool
    recommendations: Optional[List[RecommendationOut]] = None
