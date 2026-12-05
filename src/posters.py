"""
CineMind - posters.py
------------------------
Fetches movie poster images from TMDB's API and caches the results locally
(data/processed/poster_cache.json) so each movie is only ever looked up
once. Since our movie_id IS the TMDB id (data_prep.py used TMDB's own 'id'
column), no extra ID mapping is needed here - unlike collaborative.py's
MovieLens/TMDB mapping problem.

Requires a free TMDB API key (v3 auth), NOT the same as a Kaggle account:
    1. Create an account at https://www.themoviedb.org/signup
    2. Go to Settings -> API -> request a free "Developer" API key
    3. Set it as an environment variable before starting the backend:
         Windows (current session): $env:TMDB_API_KEY = "your_key_here"
         Windows (permanent):       setx TMDB_API_KEY "your_key_here"
         (then open a NEW terminal for setx to take effect)

If no key is set, every lookup returns None and the frontend falls back
to a placeholder card - the app still works, just without real posters.
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "processed" / "poster_cache.json"
TMDB_API_KEY = os.environ.get("TMDB_API_KEY")
IMAGE_BASE = "https://image.tmdb.org/t/p/w342"
TIMEOUT = 4  # seconds - fail fast so one slow lookup doesn't stall a whole page

_lock = threading.Lock()
_cache = None


def _load_cache():
    global _cache
    if _cache is None:
        if CACHE_PATH.exists():
            try:
                _cache = json.loads(CACHE_PATH.read_text())
            except (json.JSONDecodeError, OSError):
                _cache = {}
        else:
            _cache = {}
    return _cache


def _save_cache():
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        CACHE_PATH.write_text(json.dumps(_cache))


def get_poster_url(movie_id: int, base_url: str = "https://api.themoviedb.org/3") -> Optional[str]:
    """Returns a full poster image URL, or None if unavailable (no API key,
    no poster on TMDB, or a request error). A successful API response is
    cached permanently (even a 'no poster' result); a network error is NOT
    cached, so a transient outage gets retried on the next request rather
    than being remembered as a permanent failure."""
    if not TMDB_API_KEY:
        return None

    cache = _load_cache()
    key = str(movie_id)
    if key in cache:
        return cache[key]

    try:
        resp = requests.get(
            f"{base_url}/movie/{movie_id}",
            params={"api_key": TMDB_API_KEY},
            timeout=TIMEOUT,
        )
    except requests.exceptions.RequestException:
        return None  # transient - don't cache, so it's retried later

    if not resp.ok:
        return None  # e.g. bad key or rate-limited - don't cache, allow retry

    poster_path = resp.json().get("poster_path")
    url = f"{IMAGE_BASE}{poster_path}" if poster_path else None

    with _lock:
        cache[key] = url
    _save_cache()
    return url


def get_poster_urls(movie_ids, base_url: str = "https://api.themoviedb.org/3") -> dict:
    """Batch version: looks up many movies concurrently. Only movies not
    already cached actually hit the network, so repeat page loads are fast."""
    movie_ids = list(movie_ids)
    if not TMDB_API_KEY:
        return {mid: None for mid in movie_ids}

    cache = _load_cache()
    to_fetch = [mid for mid in movie_ids if str(mid) not in cache]

    if to_fetch:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda mid: get_poster_url(mid, base_url), to_fetch))

    cache = _load_cache()
    return {mid: cache.get(str(mid)) for mid in movie_ids}
