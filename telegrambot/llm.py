# Text Ollama helper

from __future__ import annotations

import logging
from typing import Any, Dict, List

import requests

from .config import OLLAMA_BASE_URL
from .state import ChatState


logger = logging.getLogger(__name__)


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
    url = f"{OLLAMA_BASE_URL}/api/chat"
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

    resp = requests.post(url, json=payload, timeout=240)
    resp.raise_for_status()
    data = resp.json()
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
