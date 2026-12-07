"""graph/memory.py - Thread-safe multi-turn SessionStore (DIP Protocol + InMemory TTL store).

Zero extra infrastructure required on Render Free:
  - Stores bounded recent (user, assistant) turns per session_id with sliding TTL & LRU eviction.
  - Behind SessionStore Protocol so swapping in Redis or Postgres later requires zero API edits.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Protocol


class SessionStore(Protocol):
    """Abstract interface for multi-turn conversation history storage."""

    def get(self, session_id: str) -> list[dict[str, str]]:
        """Return recent sanitized turns [{'role': 'user'|'assistant', 'content': '...'}]."""
        ...

    def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        """Persist one completed (user, assistant) exchange for session_id."""
        ...

    def clear(self, session_id: str) -> None:
        """Delete stored conversation history for session_id."""
        ...


class InMemorySessionStore:
    """Thread-safe LRU + TTL in-memory session store bounded for 512 MB Free Tier containers."""

    def __init__(
        self,
        *,
        max_sessions: int = 500,
        max_turns: int = 6,
        ttl_seconds: float = 3600.0,
        max_chars_per_message: int = 600,
    ) -> None:
        """Configure session capacity, turn window, TTL expiry, and per-message truncation."""
        self.max_sessions = max(1, max_sessions)
        self.max_turns = max(1, max_turns)
        self.ttl_seconds = max(0.01, ttl_seconds)
        self.max_chars_per_message = max(80, max_chars_per_message)
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[float, list[dict[str, str]]]] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [
            sid
            for sid, (updated_at, _) in self._sessions.items()
            if now - updated_at > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get(self, session_id: str) -> list[dict[str, str]]:
        """Return a copy of non-expired turns for session_id (empty list if missing/expired)."""
        sid = session_id.strip()
        if not sid:
            return []
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            entry = self._sessions.get(sid)
            if entry is None:
                return []
            self._sessions.move_to_end(sid)
            return [dict(msg) for msg in entry[1]]

    def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        """Append one (user, assistant) turn, trimming to max_turns and enforcing max_sessions."""
        sid = session_id.strip()
        if not sid:
            return
        user_clean = user_message.strip()[: self.max_chars_per_message]
        asst_clean = assistant_message.strip()[: self.max_chars_per_message]
        if not user_clean or not asst_clean:
            return

        now = time.monotonic()
        max_messages = self.max_turns * 2
        with self._lock:
            self._evict_expired(now)
            existing = self._sessions.get(sid)
            turns = list(existing[1]) if existing is not None else []
            turns.append({"role": "user", "content": user_clean})
            turns.append({"role": "assistant", "content": asst_clean})
            if len(turns) > max_messages:
                turns = turns[-max_messages:]
            self._sessions[sid] = (now, turns)
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> None:
        """Remove session_id from memory if present."""
        sid = session_id.strip()
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)
