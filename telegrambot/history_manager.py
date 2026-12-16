from __future__ import annotations

import asyncio
import logging

from .capabilities import estimate_tokens
from .llm import call_ollama_chat
from .state import ChatState

SUMMARY_PREFIX = "[Автоматически сжатая история диалога]"


def history_token_count(state: ChatState) -> int:
    return sum(
        estimate_tokens(message.get("content", "")) + 4
        for message in state.history
    )


def _transcript(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f"{message.get('role', 'user')}: {message.get('content', '')}"
        for message in messages
    )


def _rolling_summary(messages: list[dict[str, str]], state: ChatState) -> str:
    """Summarize large histories in context-sized chunks without dropping chunks."""
    config = state.config
    summary_tokens = max(128, min(512, config.history_token_budget // 3))
    source_tokens = max(
        512,
        config.context_length - config.max_output_tokens - summary_tokens - 256,
    )
    chunk_chars = max(2000, source_tokens * 3)
    transcript = _transcript(messages)
    chunks = [
        transcript[index:index + chunk_chars]
        for index in range(0, len(transcript), chunk_chars)
    ]
    summary = ""

    for index, chunk in enumerate(chunks, 1):
        prompt = (
            "Обнови краткое содержание истории диалога по очередному фрагменту. "
            "Сохрани факты, решения, имена файлов, важный распознанный текст, "
            "пользовательские настройки и незавершённые задачи. "
            "Не добавляй новых сведений. Отвечай на языке исходного диалога.\n\n"
            f"Предыдущее содержание:\n{summary or '[пока пусто]'}\n\n"
            f"Фрагмент {index} из {len(chunks)}:\n{chunk}"
        )
        summary = call_ollama_chat(
            [
                {
                    "role": "system",
                    "content": "Ты точно и компактно суммаризируешь историю диалога.",
                },
                {"role": "user", "content": prompt},
            ],
            config.model,
            0.1,
            summary_tokens,
            config.context_length,
        ).strip()

    if not summary:
        raise RuntimeError("Model returned an empty history summary")
    return summary


def _compress_history_sync(state: ChatState) -> bool:
    budget = state.config.history_token_budget
    before = history_token_count(state)
    if before <= budget:
        return False

    original = list(state.history)
    recent = original[-4:] if len(original) > 4 else []
    older = original[:-4] if recent else original

    if older:
        summary = _rolling_summary(older, state)
        candidate = [
            {"role": "system", "content": f"{SUMMARY_PREFIX}\n{summary}"}
        ] + recent
        if history_token_count_for(candidate) <= budget:
            state.history[:] = candidate
            logging.info(
                "History compressed: %s -> %s estimated tokens",
                before,
                history_token_count(state),
            )
            return True

    # If the latest messages themselves are too large, compress the whole history.
    summary = _rolling_summary(original, state)
    state.history[:] = [
        {"role": "system", "content": f"{SUMMARY_PREFIX}\n{summary}"}
    ]
    if history_token_count(state) > budget:
        # The summary limit normally prevents this; retain a bounded tail as a safeguard.
        state.history[0]["content"] = state.history[0]["content"][-budget * 3:]
    logging.info(
        "History fully compressed: %s -> %s estimated tokens",
        before,
        history_token_count(state),
    )
    return True


def history_token_count_for(messages: list[dict[str, str]]) -> int:
    return sum(estimate_tokens(message.get("content", "")) + 4 for message in messages)


def _trim_history_fallback(state: ChatState) -> None:
    """Keep the bot usable if the model is unavailable during compression."""
    budget = state.config.history_token_budget
    while state.history and history_token_count(state) > budget:
        state.history.pop(0)
    if state.history and history_token_count(state) > budget:
        prefix = "[Старое содержимое обрезано из-за недоступности сжатия]\n"
        content = state.history[-1].get("content", "")
        available_tokens = max(32, budget - estimate_tokens(prefix) - 4)
        state.history[-1]["content"] = (
            prefix + content[-available_tokens * 3:]
        )


async def _compress_locked(state: ChatState) -> bool:
    try:
        return await asyncio.to_thread(_compress_history_sync, state)
    except Exception as exc:
        logging.exception("Automatic history compression failed: %s", exc)
        _trim_history_fallback(state)
        return False


async def append_exchange(
    state: ChatState,
    user_content: str,
    assistant_content: str,
) -> None:
    """Append one exchange and automatically compress it over the calculated budget."""
    async with state.history_lock:
        state.history.append({"role": "user", "content": user_content})
        state.history.append({"role": "assistant", "content": assistant_content})
        await _compress_locked(state)


async def compress_history_if_needed(state: ChatState) -> bool:
    async with state.history_lock:
        return await _compress_locked(state)
