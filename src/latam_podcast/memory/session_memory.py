"""Persistent ADK SQLite session service, async memory, and compaction (Rubric 2.2-2.4)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events import Event
from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.models.google_llm import Gemini
from google.adk.sessions.session import Session
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from latam_podcast.config import PodcastSettings
from latam_podcast.observability.logging_json import get_agentops_logger, log_agentops_event
from latam_podcast.observability.pii_redactor import DEFAULT_REDACTOR, PIIRedactor

_WORD_RE = re.compile(r"[\wáéíóúüñ]+", re.IGNORECASE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "al",
        "and",
        "con",
        "de",
        "del",
        "el",
        "en",
        "for",
        "in",
        "la",
        "las",
        "lo",
        "los",
        "of",
        "on",
        "or",
        "para",
        "por",
        "que",
        "sobre",
        "the",
        "to",
        "un",
        "una",
        "unos",
        "unas",
        "y",
    }
)


def _tokenize_query(query: str) -> list[str]:
    raw_tokens = [tok.lower() for tok in _WORD_RE.findall(query)]
    meaningful = [tok for tok in raw_tokens if len(tok) >= 2 and tok not in _STOPWORDS]
    if meaningful:
        return list(dict.fromkeys(meaningful))
    return list(dict.fromkeys(raw_tokens))


def _extract_event_text(event: Event) -> str:
    content = getattr(event, "content", None)
    if content is None or not getattr(content, "parts", None):
        return ""
    fragments: list[str] = []
    for part in content.parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            fragments.append(text.strip())
            continue
        fc = getattr(part, "function_call", None)
        if fc is not None and getattr(fc, "name", None):
            args_str = json.dumps(getattr(fc, "args", None) or {}, ensure_ascii=False, default=str)
            fragments.append(f"[tool_call:{fc.name}] {args_str}")
            continue
        fr = getattr(part, "function_response", None)
        if fr is not None and getattr(fr, "name", None):
            resp_str = json.dumps(
                getattr(fr, "response", None) or {}, ensure_ascii=False, default=str
            )
            fragments.append(f"[tool_response:{fr.name}] {resp_str}")
    return "\n".join(fragments).strip()


def _format_event_timestamp(raw_ts: Any) -> str:
    if isinstance(raw_ts, str) and raw_ts.strip():
        return raw_ts.strip()
    if isinstance(raw_ts, (int, float)):
        return datetime.fromtimestamp(float(raw_ts), tz=UTC).isoformat()
    return datetime.now(tz=UTC).isoformat()


def create_session_service(db_path: Path | str) -> SqliteSessionService:
    """Create a persistent ADK SqliteSessionService, ensuring parent directories exist."""
    db_str = str(db_path)
    if db_str != ":memory:" and not db_str.startswith("file:"):
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSessionService(db_path=db_str)


class PersistentMemoryService(BaseMemoryService):
    """Async SQLite-backed ADK BaseMemoryService with PII redaction and background tasks."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._redactor = redactor or DEFAULT_REDACTOR
        self._init_lock = asyncio.Lock()
        self._initialized = False
        self._memory_conn: aiosqlite.Connection | None = None
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._logger = get_agentops_logger("latam_podcast.memory")

        if not self._is_memory and not self.db_path.startswith("file:"):
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    async def _ensure_schema(self, db: aiosqlite.Connection) -> None:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                app_name TEXT NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                event_key TEXT NOT NULL,
                author TEXT,
                timestamp TEXT,
                text_content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                UNIQUE(app_name, user_id, session_id, event_key)
            )
            """
        )
        await db.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_app_user
            ON memories (app_name, user_id)
            """
        )
        await db.commit()

    async def _run_with_db(self, fn: Any) -> Any:
        if self._is_memory:
            async with self._init_lock:
                if self._memory_conn is None:
                    self._memory_conn = await aiosqlite.connect(":memory:")
                if not self._initialized:
                    await self._ensure_schema(self._memory_conn)
                    self._initialized = True
                return await fn(self._memory_conn)

        async with aiosqlite.connect(self.db_path, timeout=30.0) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute("PRAGMA busy_timeout=3000")
            if not self._initialized:
                async with self._init_lock:
                    if not self._initialized:
                        await self._ensure_schema(db)
                        self._initialized = True
            return await fn(db)

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Scrub PII/secrets from events and persist deduplicated memory rows to SQLite."""
        resolved_session_id = session_id or "default"
        scrubbed_meta = self._redactor.redact(dict(custom_metadata or {}))
        meta_json = json.dumps(scrubbed_meta, ensure_ascii=False, default=str)
        now_utc = datetime.now(tz=UTC).isoformat()

        rows_to_insert: list[tuple[str, str, str, str, str | None, str, str, str, str]] = []
        for idx, event in enumerate(events):
            raw_text = _extract_event_text(event)
            if not raw_text:
                continue
            scrubbed_text = self._redactor.redact_text(raw_text)
            if not scrubbed_text.strip():
                continue

            author = getattr(event, "author", None)
            ts_str = _format_event_timestamp(getattr(event, "timestamp", None))
            event_id = getattr(event, "id", None)
            if isinstance(event_id, str) and event_id.strip():
                event_key = event_id.strip()
            else:
                digest = hashlib.sha256(
                    f"{author}:{ts_str}:{scrubbed_text}:{idx}".encode()
                ).hexdigest()[:24]
                event_key = f"h_{digest}"

            rows_to_insert.append(
                (
                    app_name,
                    user_id,
                    resolved_session_id,
                    event_key,
                    str(author) if author is not None else None,
                    ts_str,
                    scrubbed_text,
                    meta_json,
                    now_utc,
                )
            )

        if not rows_to_insert:
            return

        async def _insert(db: aiosqlite.Connection) -> None:
            await db.executemany(
                """
                INSERT INTO memories (
                    app_name, user_id, session_id, event_key,
                    author, timestamp, text_content, metadata_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(app_name, user_id, session_id, event_key) DO UPDATE SET
                    text_content = excluded.text_content,
                    metadata_json = excluded.metadata_json,
                    timestamp = excluded.timestamp
                """,
                rows_to_insert,
            )
            await db.commit()

        await self._run_with_db(_insert)

    async def add_session_to_memory(self, session: Session) -> None:
        """Consolidate session events (and safe non-temp state summary if needed) into memory."""
        events = list(getattr(session, "events", None) or ())
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=events,
            session_id=session.id,
        )

        # Fallback: if session has no text events but carries persistent state keys, record summary.
        if not any(_extract_event_text(ev) for ev in events):
            raw_state = getattr(session, "state", None) or {}
            safe_state = {str(k): v for k, v in raw_state.items() if not str(k).startswith("temp:")}
            if safe_state:
                scrubbed_state = self._redactor.redact(safe_state)
                summary_text = json.dumps(scrubbed_state, ensure_ascii=False, default=str)
                synthetic_event = Event(
                    author="session_state",
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=summary_text)],
                    ),
                )
                await self.add_events_to_memory(
                    app_name=session.app_name,
                    user_id=session.user_id,
                    events=[synthetic_event],
                    session_id=session.id,
                    custom_metadata={"source": "session_state_fallback"},
                )

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        """Search scrubbed SQLite memory rows using bilingual Spanish/English token scoring."""
        tokens = _tokenize_query(query)
        normalized_query = query.strip().lower()

        async def _query_rows(db: aiosqlite.Connection) -> list[tuple[Any, ...]]:
            async with db.execute(
                """
                SELECT id, author, timestamp, text_content, metadata_json
                FROM memories
                WHERE app_name = ? AND user_id = ?
                ORDER BY id DESC
                LIMIT 500
                """,
                (app_name, user_id),
            ) as cursor:
                return list(await cursor.fetchall())

        rows = await self._run_with_db(_query_rows)
        scored: list[tuple[int, int, MemoryEntry]] = []

        for row_id, author, timestamp, text_content, metadata_json in rows:
            lowered = (text_content or "").lower()
            if tokens:
                hits = sum(1 for tok in tokens if tok in lowered)
                if hits == 0:
                    continue
                phrase_bonus = 2 if normalized_query and normalized_query in lowered else 0
                score = hits + phrase_bonus
            else:
                score = 1

            try:
                parsed_meta = json.loads(metadata_json) if metadata_json else {}
            except json.JSONDecodeError:
                parsed_meta = {}
            if not isinstance(parsed_meta, dict):
                parsed_meta = {"raw_metadata": parsed_meta}

            entry = MemoryEntry(
                id=str(row_id),
                author=author,
                timestamp=timestamp,
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text_content)],
                ),
                custom_metadata=parsed_meta,
            )
            scored.append((score, int(row_id), entry))

        scored.sort(key=lambda item: (-item[0], -item[1]))
        return SearchMemoryResponse(memories=[item[2] for item in scored[:20]])

    async def _safe_consolidate(self, session: Session) -> None:
        try:
            await self.add_session_to_memory(session)
            log_agentops_event(
                self._logger,
                event_type="outcome",
                message=(
                    f"outcome=SUCCESS action=background_memory_consolidation "
                    f"session_id={session.id}"
                ),
                extra={"status": "SUCCESS", "session_id": session.id},
            )
        except Exception as exc:
            log_agentops_event(
                self._logger,
                event_type="outcome",
                message=(
                    f"outcome=ERROR action=background_memory_consolidation "
                    f"session_id={session.id} error={exc}"
                ),
                extra={"status": "ERROR", "session_id": session.id, "error": str(exc)},
            )

    def schedule_consolidation(self, session: Session) -> asyncio.Task[None]:
        """Schedule non-blocking background memory consolidation tracked for clean teardown."""
        task = asyncio.create_task(self._safe_consolidate(session))
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def flush(self) -> None:
        """Await any in-flight background memory consolidation tasks."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    async def close(self) -> None:
        """Flush pending consolidation tasks and close any in-memory SQLite connection."""
        await self.flush()
        if self._memory_conn is not None:
            await self._memory_conn.close()
            self._memory_conn = None


def create_memory_service(
    db_path: Path | str,
    *,
    redactor: PIIRedactor | None = None,
) -> PersistentMemoryService:
    """Create a PersistentMemoryService backed by SQLite."""
    return PersistentMemoryService(db_path=db_path, redactor=redactor)


def create_events_compaction_config(
    settings: PodcastSettings,
    *,
    api_key: str | None = None,
) -> EventsCompactionConfig:
    """Create ADK EventsCompactionConfig with LlmEventSummarizer on settings.fast_model.

    Uses client_kwargs={'api_key': ...} when an explicit key is supplied because Gemini(BaseLlm)
    silently drops an 'api_key=' field. Never sets ContextCacheConfig (forbidden on Gemini 4).
    """
    llm_kwargs: dict[str, Any] = {"model": settings.fast_model}
    if api_key:
        llm_kwargs["client_kwargs"] = {"api_key": api_key}

    summarizer = LlmEventSummarizer(llm=Gemini(**llm_kwargs))
    return EventsCompactionConfig(
        summarizer=summarizer,
        compaction_interval=settings.compaction_interval,
        overlap_size=settings.compaction_overlap_size,
    )


__all__ = [
    "PersistentMemoryService",
    "SqliteSessionService",
    "create_events_compaction_config",
    "create_memory_service",
    "create_session_service",
]
