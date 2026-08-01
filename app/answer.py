"""Optional answer synthesis over retrieved chunks, using Claude.

Retrieval works without this. When ANTHROPIC_API_KEY is set, the /api/ask
endpoint additionally writes a cited prose answer grounded in the retrieved
passages.
"""

from __future__ import annotations

import os
from typing import Any

from .config import settings

SYSTEM_PROMPT = """You answer questions using only the numbered source passages \
provided by the user. The passages come from a document library the user has \
uploaded.

Rules:
- Ground every factual claim in the passages. Cite them inline as [1], [2], and \
so on, using the numbers given.
- If the passages do not contain the answer, say so plainly and name what is \
missing. Do not fall back on general knowledge to fill the gap.
- Quote short phrases verbatim when the exact wording matters.
- Keep responses focused and concise; lead with the answer, then the supporting \
detail. Do not restate the question or summarize the passages you were given.
"""


class AnswerUnavailable(RuntimeError):
    pass


def is_available() -> bool:
    if not settings.answer_enabled:
        return False
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get(
        "ANTHROPIC_AUTH_TOKEN"
    ):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _format_context(results: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for number, result in enumerate(results, start=1):
        locator = []
        if result.get("section"):
            locator.append(str(result["section"]))
        if result.get("page"):
            locator.append(f"page {result['page']}")
        where = f" ({', '.join(locator)})" if locator else ""
        parts.append(
            f"[{number}] {result['document_title']}{where}\n{result['text']}"
        )
    return "\n\n---\n\n".join(parts)


def answer(question: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    if not is_available():
        raise AnswerUnavailable(
            "Answer synthesis is off. Set ANTHROPIC_API_KEY (and install the "
            "'anthropic' package) to enable it."
        )
    if not results:
        return {
            "answer": "Nothing in the library matches that question.",
            "model": None,
            "refusal": False,
        }

    import anthropic

    client = anthropic.Anthropic()
    user_content = (
        f"Source passages:\n\n{_format_context(results)}\n\n"
        f"Question: {question.strip()}"
    )
    request: dict[str, Any] = {
        "model": settings.answer_model,
        "max_tokens": settings.answer_max_tokens,
        "system": [
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                # The system prompt is byte-stable across requests, so it is
                # worth a cache breakpoint; the passages vary and sit after it.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": settings.answer_effort},
        "messages": [{"role": "user", "content": user_content}],
    }

    message = _create(client, request)

    if getattr(message, "stop_reason", None) == "refusal":
        return {
            "answer": (
                "Claude declined to answer this request. Try rephrasing, or read "
                "the retrieved passages directly."
            ),
            "model": getattr(message, "model", settings.answer_model),
            "refusal": True,
        }

    text = "".join(
        block.text for block in message.content if getattr(block, "type", "") == "text"
    ).strip()
    usage = getattr(message, "usage", None)
    return {
        "answer": text,
        "model": getattr(message, "model", settings.answer_model),
        "refusal": False,
        "usage": {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
        }
        if usage
        else None,
    }


def _create(client: Any, request: dict[str, Any]) -> Any:
    """Stream the request, with a server-side refusal fallback when supported.

    Streaming avoids HTTP timeouts on long answers; `get_final_message()` gives
    back the assembled message. The fallback beta re-runs a policy decline on
    another model inside the same call — if this deployment does not have that
    beta, we retry the plain request rather than failing the user's question.
    """
    try:
        with client.beta.messages.stream(
            **request,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            return stream.get_final_message()
    except Exception as exc:  # noqa: BLE001 - narrow retry, then re-raise
        import anthropic

        if not isinstance(exc, (anthropic.BadRequestError, anthropic.NotFoundError)):
            raise
    with client.messages.stream(**request) as stream:
        return stream.get_final_message()
