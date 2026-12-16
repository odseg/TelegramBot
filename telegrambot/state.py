from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Dict, List

from .capabilities import (
    GPUInfo,
    HistoryBudget,
    ModelProfile,
    calculate_history_budget,
)
from .config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
)


@dataclass
class ChatConfig:
    model: str = DEFAULT_MODEL
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS  # 0 = automatic safe output limit.
    mode: str = "default"
    model_profile: ModelProfile | None = None
    gpu: GPUInfo | None = None
    context_length: int = 8192
    history_token_budget: int = 2048
    max_output_tokens: int = 2048


@dataclass
class ChatState:
    config: ChatConfig = field(default_factory=ChatConfig)
    history: List[Dict[str, str]] = field(default_factory=list)
    history_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)


_chat_states: Dict[int, ChatState] = {}
_default_profile = ModelProfile(name=DEFAULT_MODEL)
_default_gpu: GPUInfo | None = None


def recalculate_chat_config(config: ChatConfig) -> HistoryBudget:
    profile = config.model_profile or ModelProfile(name=config.model)
    budget = calculate_history_budget(
        profile,
        config.gpu,
        config.system_prompt,
        config.max_tokens,
    )
    config.model_profile = profile
    config.context_length = budget.context_tokens
    config.history_token_budget = budget.history_tokens
    config.max_output_tokens = budget.max_output_tokens
    return budget


def configure_runtime(profile: ModelProfile, gpu: GPUInfo | None) -> HistoryBudget:
    """Set the profile inherited by chats created after startup."""
    global _default_profile, _default_gpu
    _default_profile = profile
    _default_gpu = gpu
    config = ChatConfig()
    config.model = profile.name
    config.model_profile = profile
    config.gpu = gpu
    return recalculate_chat_config(config)


def apply_model_profile(
    state: ChatState,
    profile: ModelProfile,
    gpu: GPUInfo | None,
) -> HistoryBudget:
    state.config.model = profile.name
    state.config.model_profile = profile
    state.config.gpu = gpu
    return recalculate_chat_config(state.config)


def get_state(chat_id: int) -> ChatState:
    if chat_id not in _chat_states:
        config = ChatConfig(model_profile=_default_profile, gpu=_default_gpu)
        recalculate_chat_config(config)
        _chat_states[chat_id] = ChatState(config=config)
    return _chat_states[chat_id]
