"""HTTP API for text conversations."""

import json
import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field, field_validator

from .conversation import ConversationService, SessionError, SessionStore
from .llm import ProviderName

logger = logging.getLogger(__name__)


class ChatTurnRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    session_token: str = Field(min_length=32, max_length=128)
    message: str = Field(min_length=1, max_length=4000)
    language: str = Field(default="en", pattern="^(en|nl)$")
    llm_provider: ProviderName | None = None

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


def create_app(
    service: ConversationService,
    *,
    session_ttl_seconds: int = 3600,
    max_sessions: int = 10_000,
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]] | None = None,
    log_utterances: bool = False,
) -> FastAPI:
    markdown = MarkdownIt("commonmark", {"html": False}).disable("image")
    sessions = SessionStore(ttl_seconds=session_ttl_seconds, max_sessions=max_sessions)
    app = FastAPI(title="Dega Dexter", version="0.1.0", lifespan=lifespan)
    web_directory = Path(__file__).parent / "web"
    app.mount("/static", StaticFiles(directory=web_directory), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(web_directory / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/chat/session")
    def create_session() -> dict[str, str]:
        try:
            conversation_id, session_token = sessions.create()
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail="Chat capacity is temporarily full") from error
        return {"conversation_id": conversation_id, "session_token": session_token}

    @app.post("/api/chat")
    def chat(payload: ChatTurnRequest) -> dict[str, Any]:
        try:
            session = sessions.acquire(payload.conversation_id, payload.session_token)
        except SessionError as error:
            raise HTTPException(status_code=401, detail=str(error)) from error
        with session.lock:
            if log_utterances:
                logger.info(
                    "utterance conversation_id=%s role=user content=%s",
                    payload.conversation_id,
                    json.dumps(payload.message.strip(), ensure_ascii=True),
                )
            result = service.handle(
                payload.message.strip(),
                conversation_id=payload.conversation_id,
                language=payload.language,
                session=session,
                llm_provider=payload.llm_provider,
            )
            if log_utterances:
                logger.info(
                    "utterance conversation_id=%s role=assistant content=%s",
                    payload.conversation_id,
                    json.dumps(result["response"], ensure_ascii=True),
                )
            return {**result, "response_html": markdown.render(result["response"])}

    return app
