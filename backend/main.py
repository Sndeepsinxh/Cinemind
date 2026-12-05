"""
CineMind backend - main.py
--------------------------------
FastAPI application wiring the database (Module 1, 2) and the four ML
modules - content_based, semantic_search, sentiment, collaborative, hybrid
(Modules 3-6, 8) - into a REST API for the frontend (Step 9).

Run from the project root:
    uvicorn backend.main:app --reload

Then open http://127.0.0.1:8000/docs for interactive Swagger docs.
"""

import sys
import uuid
from pathlib import Path
from typing import List, Optional

# Make `src/` importable when this file is run as `backend.main` from the
# project root (uvicorn's default working directory).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database import (
    Movie, Rating, Recommendation, Review, User, Watchlist, get_db, init_db,
)
from backend.schemas import (
    ChatRequest, ChatResponse, MovieDetail, MovieOut, RatingCreate, RatingOut,
    RecommendationOut, RecommendationRequest, ReviewCreate, ReviewOut, Token,
    UserCreate, UserOut, WatchlistCreate, WatchlistOut,
)
from backend.security import create_access_token, decode_access_token, hash_password, verify_password

app = FastAPI(
    title="CineMind API",
    description="AI-powered personalized movie recommendation and discovery system",
    version="0.1.0",
)

# Dev-friendly CORS so the Streamlit/React frontend (a different port) can
# call this API. Tighten `allow_origins` to your real frontend URL before
# deploying anywhere public.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login", auto_error=False)


@app.on_event("startup")
def on_startup():
    init_db()


# ---------------------------------------------------------------------------
# Hybrid recommender: built once, lazily, and reused across requests instead
# of re-fitting TF-IDF / re-loading embeddings on every call.
# ---------------------------------------------------------------------------
_hybrid = None


def get_hybrid():
    global _hybrid
    if _hybrid is None:
        from src.hybrid import HybridRecommender
        _hybrid = HybridRecommender()
    return _hybrid


def _clean_records(records: List[dict]) -> List[dict]:
    """pandas/numpy scalar types (int64, float64, NaN) don't always play
    nicely with SQLAlchemy binding or strict Pydantic validation, so
    normalize to plain Python types before they leave this module. Also
    attaches poster_url (batched, cached) so every caller gets posters
    without needing to remember a separate step."""
    for r in records:
        r["movie_id"] = int(r["movie_id"])
        r["final_score"] = float(r["final_score"])
        r["release_year"] = int(r["release_year"]) if r.get("release_year") not in (None, "", 0) else None
        r["rating"] = float(r["rating"]) if r.get("rating") not in (None, "") else None
    return _with_posters(records)


def _with_posters(records: List[dict]) -> List[dict]:
    """Batch-attaches poster_url to a list of movie-like dicts (each must
    have a 'movie_id' key). Cached lookups return instantly; only movies
    never seen before hit the TMDB API, and that happens concurrently."""
    from src.posters import get_poster_urls
    if not records:
        return records
    posters = get_poster_urls([r["movie_id"] for r in records])
    for r in records:
        r["poster_url"] = posters.get(r["movie_id"])
    return records


def _movies_to_dicts(orm_movies) -> List[dict]:
    """Converts a list of SQLAlchemy Movie rows into MovieOut-shaped dicts
    with posters attached, for endpoints that query the DB directly rather
    than going through the hybrid recommender."""
    dicts = [MovieOut.model_validate(m).model_dump() for m in orm_movies]
    return _with_posters(dicts)


# ---------------------------------------------------------------------------
# In-memory conversation store for the chatbot (Module 7). One
# ConversationManager per session_id. This is fine for a single-process
# class project demo; a production deployment would move this to Redis or
# a DB table keyed by session_id, since it doesn't survive a server restart
# or work across multiple worker processes.
# ---------------------------------------------------------------------------
_conversations = {}


# ---------------------------------------------------------------------------
# Auth dependencies
# ---------------------------------------------------------------------------
def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    """Required auth: raises 401 if there's no valid token."""
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if token is None:
        raise credentials_error
    payload = decode_access_token(token)
    if payload is None or "sub" not in payload:
        raise credentials_error
    user = db.get(User, int(payload["sub"]))
    if user is None:
        raise credentials_error
    return user


def get_current_user_optional(
    token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)
) -> Optional[User]:
    """Optional auth, for endpoints (like /recommendations) that work for
    anonymous visitors but personalize further when logged in."""
    if token is None:
        return None
    payload = decode_access_token(token)
    if payload is None:
        return None
    return db.get(User, int(payload["sub"]))


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Auth (Module 1: User Management)
# ---------------------------------------------------------------------------
@app.post("/auth/register", response_model=UserOut, status_code=201, tags=["auth"])
def register(payload: UserCreate, db: Session = Depends(get_db)):
    user = User(name=payload.name, email=payload.email, password=hash_password(payload.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    db.refresh(user)
    return user


@app.post("/auth/login", response_model=Token, tags=["auth"])
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    # OAuth2PasswordRequestForm's `username` field carries the email here.
    user = db.query(User).filter(User.email == form.username).first()
    if not user or not verify_password(form.password, user.password):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    token = create_access_token(subject=str(user.user_id))
    return Token(access_token=token)


@app.get("/auth/me", response_model=UserOut, tags=["auth"])
def read_me(current_user: User = Depends(get_current_user)):
    return current_user


# ---------------------------------------------------------------------------
# Movies (Module 2: Movie Dataset and Metadata)
# ---------------------------------------------------------------------------
@app.get("/movies", response_model=List[MovieOut], tags=["movies"])
def list_movies(
    search: Optional[str] = Query(None, description="Match against the title"),
    genre: Optional[str] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    min_rating: Optional[float] = None,
    min_votes: Optional[int] = Query(None, ge=0, description="Only movies with at least this many TMDB votes"),
    sort_by: str = Query("rating", pattern="^(rating|release_year|title)$"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    q = db.query(Movie)
    if search:
        q = q.filter(Movie.title.ilike(f"%{search}%"))
    if genre:
        q = q.filter(Movie.genre.ilike(f"%{genre}%"))
    if year_min is not None:
        q = q.filter(Movie.release_year >= year_min)
    if year_max is not None:
        q = q.filter(Movie.release_year <= year_max)
    if min_rating is not None:
        q = q.filter(Movie.rating >= min_rating)
    if min_votes is not None:
        q = q.filter(Movie.vote_count >= min_votes)

    sort_col = {"rating": Movie.rating, "release_year": Movie.release_year, "title": Movie.title}[sort_by]
    q = q.order_by(sort_col.desc() if sort_by != "title" else sort_col.asc())

    rows = q.offset((page - 1) * page_size).limit(page_size).all()
    return _movies_to_dicts(rows)


@app.get("/movies/{movie_id}", response_model=MovieDetail, tags=["movies"])
def get_movie(movie_id: int, db: Session = Depends(get_db)):
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status_code=404, detail="Movie not found.")

    community = db.query(
        func.avg(Rating.rating_value), func.count(Rating.rating_id)
    ).filter(Rating.movie_id == movie_id).one()

    detail = MovieDetail.model_validate(movie)
    detail.community_rating = round(community[0], 2) if community[0] is not None else None
    detail.community_rating_count = community[1] or 0
    from src.posters import get_poster_url
    detail.poster_url = get_poster_url(movie_id)
    return detail


@app.get("/movies/{movie_id}/similar", response_model=List[MovieOut], tags=["movies"])
def similar_movies(movie_id: int, n: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    movie = db.get(Movie, movie_id)
    if movie is None:
        raise HTTPException(status_code=404, detail="Movie not found.")

    hybrid = get_hybrid()
    try:
        similar = hybrid.content.recommend_similar(movie.title, n=n)
    except KeyError:
        raise HTTPException(status_code=404, detail="Movie not found in the content model.")

    ids = similar["movie_id"].tolist()
    rows = db.query(Movie).filter(Movie.movie_id.in_(ids)).all()
    by_id = {m.movie_id: m for m in rows}
    ordered = [by_id[i] for i in ids if i in by_id]   # preserve similarity order
    return _movies_to_dicts(ordered)


@app.get("/movies/{movie_id}/reviews", response_model=List[ReviewOut], tags=["movies"])
def get_reviews(movie_id: int, db: Session = Depends(get_db)):
    return db.query(Review).filter(Review.movie_id == movie_id).all()


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------
@app.post("/ratings", response_model=RatingOut, tags=["ratings"])
def rate_movie(
    payload: RatingCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if db.get(Movie, payload.movie_id) is None:
        raise HTTPException(status_code=404, detail="Movie not found.")

    existing = db.query(Rating).filter(
        Rating.user_id == current_user.user_id, Rating.movie_id == payload.movie_id
    ).first()
    if existing:
        existing.rating_value = payload.rating_value          # update, don't duplicate
        db.commit()
        db.refresh(existing)
        return existing

    rating = Rating(
        user_id=current_user.user_id, movie_id=payload.movie_id,
        rating_value=payload.rating_value,
    )
    db.add(rating)
    db.commit()
    db.refresh(rating)
    return rating


@app.get("/me/ratings", response_model=List[RatingOut], tags=["ratings"])
def my_ratings(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.query(Rating).filter(Rating.user_id == current_user.user_id).all()


# ---------------------------------------------------------------------------
# Reviews (Module 5: Sentiment) - scoring happens here, at write time
# ---------------------------------------------------------------------------
@app.post("/reviews", response_model=ReviewOut, tags=["reviews"])
def add_review(
    payload: ReviewCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if db.get(Movie, payload.movie_id) is None:
        raise HTTPException(status_code=404, detail="Movie not found.")

    from src.sentiment import SentimentAnalyzer
    result = SentimentAnalyzer().classify(payload.review_text)

    review = Review(
        movie_id=payload.movie_id, user_id=current_user.user_id,
        review_text=payload.review_text, sentiment=result["label"],
    )
    db.add(review)
    db.commit()
    db.refresh(review)

    _refresh_movie_sentiment(db, payload.movie_id)
    return review


def _refresh_movie_sentiment(db: Session, movie_id: int):
    """avg_sentiment stored as -1..1: positive=+1, neutral=0, negative=-1."""
    mapping = {"positive": 1, "neutral": 0, "negative": -1}
    labels = [r.sentiment for r in db.query(Review.sentiment).filter(Review.movie_id == movie_id)]
    if not labels:
        return
    avg = sum(mapping.get(l, 0) for l in labels) / len(labels)
    db.query(Movie).filter(Movie.movie_id == movie_id).update({"avg_sentiment": avg})
    db.commit()


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------
@app.post("/watchlist", response_model=WatchlistOut, status_code=201, tags=["watchlist"])
def add_to_watchlist(
    payload: WatchlistCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    movie = db.get(Movie, payload.movie_id)
    if movie is None:
        raise HTTPException(status_code=404, detail="Movie not found.")

    existing = db.query(Watchlist).filter(
        Watchlist.user_id == current_user.user_id, Watchlist.movie_id == payload.movie_id
    ).first()
    if existing:
        return WatchlistOut(
            watchlist_id=existing.watchlist_id, movie_id=movie.movie_id,
            title=movie.title, added_date=existing.added_date,
        )

    entry = Watchlist(user_id=current_user.user_id, movie_id=payload.movie_id)
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return WatchlistOut(
        watchlist_id=entry.watchlist_id, movie_id=movie.movie_id,
        title=movie.title, added_date=entry.added_date,
    )


@app.get("/watchlist", response_model=List[WatchlistOut], tags=["watchlist"])
def get_watchlist(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(Watchlist, Movie.title)
        .join(Movie, Movie.movie_id == Watchlist.movie_id)
        .filter(Watchlist.user_id == current_user.user_id)
        .all()
    )
    return [
        WatchlistOut(watchlist_id=w.watchlist_id, movie_id=w.movie_id, title=title, added_date=w.added_date)
        for w, title in rows
    ]


@app.delete("/watchlist/{movie_id}", status_code=204, tags=["watchlist"])
def remove_from_watchlist(
    movie_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    deleted = db.query(Watchlist).filter(
        Watchlist.user_id == current_user.user_id, Watchlist.movie_id == movie_id
    ).delete()
    db.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Movie not in your watchlist.")


# ---------------------------------------------------------------------------
# Recommendations (Modules 3, 4, 6, 8: hybrid engine + explanations)
# ---------------------------------------------------------------------------
@app.post("/recommendations", response_model=List[RecommendationOut], tags=["recommendations"])
def recommend(
    payload: RecommendationRequest,
    current_user: Optional[User] = Depends(get_current_user_optional),
    db: Session = Depends(get_db),
):
    liked_ids = []
    user_id = None

    if current_user and payload.use_history:
        user_id = current_user.user_id
        # Treat 4+ star ratings and watchlist entries as implicit "likes" so
        # a logged-in user gets personalization without listing titles.
        liked_ids += [
            r.movie_id for r in db.query(Rating).filter(
                Rating.user_id == user_id, Rating.rating_value >= 4.0
            )
        ]
        liked_ids += [
            w.movie_id for w in db.query(Watchlist).filter(Watchlist.user_id == user_id)
        ]

    if not payload.query and not payload.mood and not payload.liked_titles and not liked_ids:
        raise HTTPException(
            status_code=400,
            detail="Provide at least a query, a mood, liked_titles, or log in with rating history.",
        )

    hybrid = get_hybrid()
    try:
        result = hybrid.recommend(
            user_id=user_id,
            liked_titles=payload.liked_titles,
            liked_ids=liked_ids,
            query=payload.query,
            mood=payload.mood,
            n=payload.n,
        )
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    records = _clean_records(result.to_dict(orient="records"))

    # Persist to the `recommendation` table (ER diagram's "receives" relation)
    # so recommendation history is queryable later - only for logged-in users.
    if user_id is not None:
        db.add_all([
            Recommendation(
                user_id=user_id, movie_id=r["movie_id"],
                recommendation_score=r["final_score"], explanation=r["explanation"],
            )
            for r in records
        ])
        db.commit()

    return records


# ---------------------------------------------------------------------------
# Conversational AI (Module 7)
# ---------------------------------------------------------------------------
@app.post("/chat/start", response_model=ChatResponse, tags=["chat"])
def chat_start(current_user: Optional[User] = Depends(get_current_user_optional)):
    """Begins a new conversation and returns a session_id. Pass that
    session_id back on every subsequent call to POST /chat."""
    from src.conversational import ConversationManager

    session_id = str(uuid.uuid4())
    convo = ConversationManager()
    greeting = convo.start()
    _conversations[session_id] = convo
    return ChatResponse(session_id=session_id, reply=greeting, done=False, recommendations=None)


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(payload: ChatRequest):
    convo = _conversations.get(payload.session_id)
    if convo is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown session_id. Call POST /chat/start first to begin a conversation.",
        )

    result = convo.handle_message(payload.message)
    recommendations = _clean_records(result["recommendations"]) if result["recommendations"] else None
    return ChatResponse(
        session_id=payload.session_id, reply=result["reply"],
        done=result["done"], recommendations=recommendations,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
