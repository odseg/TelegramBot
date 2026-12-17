# Text Ollama helper

from __future__ import annotations

import logging
from typing import Any, Dict, List

import requests

from .capabilities import estimate_tokens
from .config import OLLAMA_BASE_URL
from .state import ChatState


logger = logging.getLogger(__name__)


def _messages_token_count(messages: List[Dict[str, Any]]) -> int:
    return sum(
        estimate_tokens(str(message.get("content") or "")) + 4
        for message in messages
    )


def _normalize_messages(
    messages: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge all system messages into one leading block required by chat templates."""
    system_parts = [
        str(message.get("content") or "").strip()
        for message in messages
        if message.get("role") == "system"
        and str(message.get("content") or "").strip()
    ]
    normalized: List[Dict[str, Any]] = []
    if system_parts:
        normalized.append(
            {"role": "system", "content": "\n\n".join(system_parts)}
        )
    normalized.extend(
        dict(message)
        for message in messages
        if message.get("role") != "system"
    )
    return normalized


def _fit_messages_to_context(
    messages: List[Dict[str, Any]],
    max_tokens: int,
    context_length: int,
) -> List[Dict[str, Any]]:
    """Keep the request below num_ctx without modifying the saved chat history."""
    output_reserve = max_tokens if max_tokens > 0 else max(128, context_length // 4)
    prompt_budget = max(128, context_length - output_reserve - 64)
    fitted = [dict(message) for message in messages]
    original_count = _messages_token_count(fitted)
    if original_count <= prompt_budget:
        return fitted

    # Discard the oldest conversational messages first; keep system prompts and
    # the current user request. The persistent history itself remains unchanged.
    while _messages_token_count(fitted) > prompt_budget and len(fitted) > 1:
        removable = next(
            (
                index
                for index, message in enumerate(fitted[:-1])
                if message.get("role") != "system"
            ),
            None,
        )
        if removable is None:
            break
        fitted.pop(removable)

    fixed_tokens = _messages_token_count(fitted[:-1])
    current_tokens = _messages_token_count(fitted[-1:])
    allowed_tokens = max(64, prompt_budget - fixed_tokens)
    if current_tokens > allowed_tokens:
        content = str(fitted[-1].get("content") or "")
        marker = "\n\n[Содержимое сокращено, чтобы запрос поместился в контекст модели.]"
        allowed_chars = max(128, (allowed_tokens - 8) * 3)
        fitted[-1]["content"] = content[:max(0, allowed_chars - len(marker))] + marker

    logger.warning(
        "Ollama request reduced: estimated prompt tokens %d -> %d; budget=%d",
        original_count,
        _messages_token_count(fitted),
        prompt_budget,
    )
    return fitted


def _response_error(response: requests.Response) -> str:
    try:
        detail = response.json().get("error") or response.text
    except (ValueError, AttributeError):
        detail = response.text
    return str(detail).strip()[:2000] or "Unknown Ollama error"


def post_ollama_chat(payload: Dict[str, Any], timeout: int = 240) -> Dict[str, Any]:
    """Post a chat request, fitting large inputs and exposing Ollama error text."""
    options = payload.get("options") or {}
    context_length = options.get("num_ctx")
    max_tokens = options.get("num_predict") or 0
    original_messages = _normalize_messages(payload.get("messages") or [])
    fitting_context = context_length

    for attempt in range(2):
        request_payload = dict(payload)
        if fitting_context:
            request_payload["messages"] = _fit_messages_to_context(
                original_messages,
                max_tokens,
                fitting_context,
            )
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=request_payload,
            timeout=timeout,
        )
        error = _response_error(response) if response.status_code >= 400 else ""
        is_context_error = (
            response.status_code == 400
            and "exceeds the available context size" in error
        )
        if is_context_error and attempt == 0 and fitting_context:
            logger.warning("Ollama rejected prompt size; retrying with a smaller input: %s", error)
            fitting_context = max(512, fitting_context // 2)
            continue
        if response.status_code >= 400:
            raise RuntimeError(
                f"Ollama /api/chat HTTP {response.status_code}: {error}"
            )
        return response.json()

    raise RuntimeError("Ollama request failed after context reduction")


def call_ollama_chat(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    context_length: int | None = None,
) -> str:
    """
    Call Ollama /api/chat with the given messages and return assistant content.
    """
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        # Thinking tokens share num_predict with the answer on thinking models.
        # Disable hidden reasoning so it cannot leave a truncated visible reply.
        "think": False,
        "options": {"temperature": temperature},
    }
    if max_tokens > 0:
        payload["options"]["num_predict"] = max_tokens
    if context_length:
        payload["options"]["num_ctx"] = context_length

    data = post_ollama_chat(payload)
    message = data["message"]
    content = message["content"]
    done_reason = data.get("done_reason")
    logger.info(
        "Ollama response: model=%s, done_reason=%s, "
        "prompt_tokens=%s, output_tokens=%s, content_chars=%d",
        model,
        done_reason,
        data.get("prompt_eval_count"),
        data.get("eval_count"),
        len(content),
    )
    if done_reason == "length":
        logger.warning(
            "Ollama stopped at num_predict=%s; the answer may be incomplete",
            max_tokens,
        )
    return content


def build_ollama_messages(state: ChatState, user_text: str) -> List[Dict[str, str]]:
    """
    Build a message list containing system prompt, history and new user message.
    """
    messages: List[Dict[str, str]] = []
    if state.config.system_prompt:
        messages.append({"role": "system", "content": state.config.system_prompt})
    messages.extend(state.history)
    messages.append({"role": "user", "content": user_text})
    return messages


def list_ollama_models() -> List[str]:
    """
    Call /api/tags on the Ollama server and return available model names.
    """
    url = f"{OLLAMA_BASE_URL}/api/tags"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
