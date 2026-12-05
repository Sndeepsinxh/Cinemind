"""
CineMind - Step 10: Conversational AI (Module 7)
--------------------------------------------------
A rule-based, slot-filling dialogue manager that refines a movie request
over a few turns, matching the synopsis's Section 7 example:

    User:   "I want a science-fiction movie."
    System: "Do you prefer something emotional, action-oriented, or philosophical?"
    User:   "Something emotional."
    System: [recommends emotional sci-fi movies]

It is intentionally rule-based (keyword/slot matching), not a full LLM
dialogue agent - this keeps it fast, free to run, and easy to explain and
defend in a viva, while still satisfying the "conversational interaction"
objective from Sections 1 and 4.

Entry point:
    ConversationManager - the reusable state machine (import into the
    backend or a chat UI; one instance per user session).

CLI (type messages, "quit" to exit):
    python src/conversational.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.semantic_search import extract_year_filters

MAX_CLARIFYING_QUESTIONS = 2
RESTART_PHRASES = {"restart", "start over", "reset", "new search", "something else", "different"}

# Free text -> a canonical genre name matching the `genre` column values.
# Order matters: more specific multi-word phrases are checked first.
GENRE_SYNONYMS = {
    "science fiction": "Science Fiction", "sci-fi": "Science Fiction", "scifi": "Science Fiction",
    "rom-com": "Romance", "romcom": "Romance", "romance": "Romance",
    "action": "Action", "comedy": "Comedy", "funny": "Comedy",
    "horror": "Horror", "thriller": "Thriller", "drama": "Drama",
    "fantasy": "Fantasy", "animation": "Animation", "animated": "Animation",
    "documentary": "Documentary", "crime": "Crime", "mystery": "Mystery",
    "war": "War", "western": "Western", "family": "Family",
    "musical": "Music", "history": "History", "historical": "History",
}

# Free text -> one of hybrid.py's MOOD_QUERIES keys.
MOOD_SYNONYMS = {
    "emotional": "emotional", "sad": "emotional", "touching": "emotional", "moving": "emotional",
    "happy": "happy", "upbeat": "happy", "feel-good": "happy", "feelgood": "happy",
    "light-hearted": "happy", "lighthearted": "happy",
    "romantic": "romantic",
    "inspirational": "inspirational", "motivational": "inspirational", "uplifting": "inspirational",
    "suspenseful": "suspenseful", "tense": "suspenseful", "thrilling": "suspenseful",
    "exciting": "suspenseful", "action-oriented": "suspenseful", "action oriented": "suspenseful",
    "relaxing": "relaxing", "chill": "relaxing", "easy-going": "relaxing", "easygoing": "relaxing",
    "philosophical": "thought-provoking", "thought-provoking": "thought-provoking",
    "thought provoking": "thought-provoking", "deep": "thought-provoking",
}

FOLLOWUP_MORE = {"more", "more like this", "similar", "show me more", "more please"}
FOLLOWUP_LIGHTER = {"something lighter", "lighter", "less intense", "not so dark", "too dark"}


def _first_match(lower_text, synonym_map):
    """Hyphens are normalized to spaces on both sides before matching, so
    'science-fiction' (as a user is likely to type it) matches the
    'science fiction' synonym key just as well as a spaced variant would."""
    norm_text = lower_text.replace("-", " ")
    for phrase, canonical in synonym_map.items():
        norm_phrase = phrase.replace("-", " ")
        if re.search(rf"\b{re.escape(norm_phrase)}\b", norm_text):
            return canonical
    return None


class ConversationManager:
    """One instance per user session (a Streamlit session, a WebSocket
    connection, etc.) - it is NOT thread-safe to share across users."""

    def __init__(self, hybrid=None, n_results=5):
        self.hybrid = hybrid   # injected for tests; built lazily otherwise
        self.n_results = n_results
        self.reset()

    def reset(self):
        self.slots = {"genre": None, "mood": None, "era": None}
        self.context_text = []          # raw turns, appended to the final query for nuance
        self.turns = 0
        self.state = "collecting"       # 'collecting' | 'done'
        self.last_results = None

    def start(self):
        self.reset()
        return "Hi! I'm your CineMind assistant. What kind of movie are you in the mood for tonight?"

    # ------------------------------------------------------------------
    def handle_message(self, message: str) -> dict:
        """Returns {'reply': str, 'recommendations': list[dict] | None, 'done': bool}."""
        text = (message or "").strip()
        if not text:
            return self._reply("Could you tell me a bit about what you'd like to watch?")

        lower = text.lower()
        if lower in RESTART_PHRASES:
            self.reset()
            return self._reply(self.start())

        if self.state == "done":
            return self._handle_followup(text, lower)

        self._extract_slots(text, lower)
        self.turns += 1
        self.context_text.append(text)

        ready = (
            self._is_rich_freeform(text)
            or self._has_enough_slots()
            or self.turns >= MAX_CLARIFYING_QUESTIONS
        )
        if ready:
            return self._produce_recommendations()
        return self._ask_next_question()

    # ------------------------------------------------------------------
    # Slot extraction
    # ------------------------------------------------------------------
    def _extract_slots(self, text, lower):
        genre = _first_match(lower, GENRE_SYNONYMS)
        if genre:
            self.slots["genre"] = genre

        mood = _first_match(lower, MOOD_SYNONYMS)
        if mood:
            self.slots["mood"] = mood

        year_min, year_max = extract_year_filters(lower)
        if year_min is not None or year_max is not None:
            self.slots["era"] = (year_min, year_max)

    def _is_rich_freeform(self, text):
        """A long, descriptive message (roughly a full sentence of detail)
        is treated as a complete request on its own - a user who already
        typed "an emotional sci-fi movie with a surprising ending" shouldn't
        be forced through slot-filling questions they've already answered."""
        return len(text.split()) >= 8

    def _has_enough_slots(self):
        return bool(self.slots["genre"] and self.slots["mood"])

    # ------------------------------------------------------------------
    # Questions
    # ------------------------------------------------------------------
    def _ask_next_question(self):
        if not self.slots["genre"]:
            return self._reply(
                "What genre are you in the mood for? "
                "(e.g. action, romance, sci-fi, comedy, horror...)"
            )
        if not self.slots["mood"]:
            return self._reply(
                f"Got it, {self.slots['genre']}. Do you want something emotional, "
                "action-oriented, light-hearted, or philosophical?"
            )
        return self._produce_recommendations()   # fallback safety net

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------
    def _build_query(self):
        from src.hybrid import MOOD_QUERIES
        parts = []
        if self.slots["genre"]:
            parts.append(f"a {self.slots['genre']} movie")
        if self.slots["mood"]:
            parts.append(MOOD_QUERIES.get(self.slots["mood"], self.slots["mood"]))
        parts.extend(self.context_text)
        return ". ".join(p for p in parts if p) or " ".join(self.context_text)

    def _produce_recommendations(self):
        query = self._build_query()

        hybrid = self._get_hybrid()
        try:
            results = hybrid.recommend(query=query, mood=self.slots["mood"], n=self.n_results)
        except Exception as e:
            return self._reply(f"Sorry, I ran into a problem finding recommendations ({e}). "
                                "Could you try rephrasing?")

        self.state = "done"
        self.last_results = results
        titles = ", ".join(results["title"].tolist())
        reply = (
            f"Here are a few I think you'll like: {titles}. "
            "Want more like one of these, something lighter, or a new search?"
        )
        return self._reply(reply, results)

    def _handle_followup(self, text, lower):
        if any(p in lower for p in FOLLOWUP_MORE):
            if self.last_results is not None and len(self.last_results):
                liked_title = self.last_results.iloc[0]["title"]
                hybrid = self._get_hybrid()
                results = hybrid.recommend(liked_titles=[liked_title], mood=self.slots["mood"],
                                            n=self.n_results)
                self.last_results = results
                titles = ", ".join(results["title"].tolist())
                return self._reply(
                    f"Since you liked the look of '{liked_title}', here's more in that vein: {titles}.",
                    results,
                )

        if any(p in lower for p in FOLLOWUP_LIGHTER):
            self.slots["mood"] = "relaxing"
            return self._produce_recommendations()

        # Anything else is treated as a brand-new request.
        self.reset()
        self._extract_slots(text, lower)
        self.context_text.append(text)
        if self._is_rich_freeform(text) or self._has_enough_slots():
            return self._produce_recommendations()
        return self._ask_next_question()

    # ------------------------------------------------------------------
    def _get_hybrid(self):
        if self.hybrid is None:
            from src.hybrid import HybridRecommender
            self.hybrid = HybridRecommender()
        return self.hybrid

    @staticmethod
    def _reply(text, results=None):
        return {
            "reply": text,
            "recommendations": results.to_dict(orient="records") if results is not None else None,
            "done": results is not None,
        }


if __name__ == "__main__":
    convo = ConversationManager()
    print(convo.start())
    while True:
        try:
            user_input = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.strip().lower() in {"quit", "exit"}:
            break
        result = convo.handle_message(user_input)
        print(result["reply"])
