"""
CineMind frontend - api_client.py
------------------------------------
A thin wrapper around `requests` for every backend endpoint (Step 8). Kept
separate from the Streamlit UI code so it can be unit-tested on its own,
and so the UI file only deals with what to show, not how to call the API.

All functions take an optional `token` (the JWT from /auth/login) and raise
APIError with a readable message on failure - the Streamlit app catches
this at the UI layer and shows st.error(...).
"""

import os
from typing import Dict, List, Optional

import requests

BASE_URL = os.environ.get("CINEMIND_API_URL", "http://127.0.0.1:8000")
TIMEOUT = 15  # seconds - generous, since the first /recommendations call
              # can be slow while the hybrid model warms up


class APIError(Exception):
    """Raised for any non-2xx response or connection failure, with a
    message suitable for showing directly in the UI."""
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _auth_headers(token: Optional[str]) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _handle(response: requests.Response):
    if response.ok:
        return response.json() if response.content else None
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text or f"HTTP {response.status_code}"
    raise APIError(str(detail), status_code=response.status_code)


def _request(method, path, token=None, **kwargs):
    url = f"{BASE_URL}{path}"
    try:
        response = requests.request(method, url, headers=_auth_headers(token), timeout=TIMEOUT, **kwargs)
    except requests.exceptions.ConnectionError:
        raise APIError(
            f"Can't reach the CineMind API at {BASE_URL}. "
            "Is the backend running (`uvicorn backend.main:app`)?"
        )
    except requests.exceptions.Timeout:
        raise APIError("The request timed out. The server might be under heavy load.")
    return _handle(response)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def register(name: str, email: str, password: str) -> dict:
    return _request("POST", "/auth/register", json={"name": name, "email": email, "password": password})


def login(email: str, password: str) -> str:
    """Returns the access token string. Note: FastAPI's OAuth2 password flow
    expects form data (not JSON) with the email in the `username` field."""
    data = _request("POST", "/auth/login", data={"username": email, "password": password})
    return data["access_token"]


def me(token: str) -> dict:
    return _request("GET", "/auth/me", token=token)


# ---------------------------------------------------------------------------
# Movies
# ---------------------------------------------------------------------------
def list_movies(search=None, genre=None, year_min=None, year_max=None,
                 min_rating=None, min_votes=None, sort_by="rating", page=1, page_size=20) -> List[dict]:
    params = {
        "search": search, "genre": genre, "year_min": year_min, "year_max": year_max,
        "min_rating": min_rating, "min_votes": min_votes, "sort_by": sort_by, "page": page, "page_size": page_size,
    }
    params = {k: v for k, v in params.items() if v not in (None, "")}
    return _request("GET", "/movies", params=params)


def get_movie(movie_id: int) -> dict:
    return _request("GET", f"/movies/{movie_id}")


def similar_movies(movie_id: int, n=10) -> List[dict]:
    return _request("GET", f"/movies/{movie_id}/similar", params={"n": n})


def get_reviews(movie_id: int) -> List[dict]:
    return _request("GET", f"/movies/{movie_id}/reviews")


# ---------------------------------------------------------------------------
# Ratings & reviews
# ---------------------------------------------------------------------------
def rate_movie(token: str, movie_id: int, rating_value: float) -> dict:
    return _request("POST", "/ratings", token=token, json={"movie_id": movie_id, "rating_value": rating_value})


def my_ratings(token: str) -> List[dict]:
    return _request("GET", "/me/ratings", token=token)


def add_review(token: str, movie_id: int, review_text: str) -> dict:
    return _request("POST", "/reviews", token=token, json={"movie_id": movie_id, "review_text": review_text})


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------
def get_watchlist(token: str) -> List[dict]:
    return _request("GET", "/watchlist", token=token)


def add_to_watchlist(token: str, movie_id: int) -> dict:
    return _request("POST", "/watchlist", token=token, json={"movie_id": movie_id})


def remove_from_watchlist(token: str, movie_id: int) -> None:
    return _request("DELETE", f"/watchlist/{movie_id}", token=token)


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------
def recommend(token: Optional[str] = None, query=None, mood=None,
              liked_titles=None, n=10, use_history=True) -> List[dict]:
    payload = {
        "query": query, "mood": mood, "liked_titles": liked_titles or [],
        "n": n, "use_history": use_history,
    }
    return _request("POST", "/recommendations", token=token, json=payload)


# ---------------------------------------------------------------------------
# Conversational AI (Module 7)
# ---------------------------------------------------------------------------
def chat_start(token: Optional[str] = None) -> dict:
    """Returns {'session_id', 'reply', 'done', 'recommendations'}. Keep the
    session_id and pass it to every chat_message() call in the conversation."""
    return _request("POST", "/chat/start", token=token, json={})


def chat_message(session_id: str, message: str) -> dict:
    return _request("POST", "/chat", json={"session_id": session_id, "message": message})
