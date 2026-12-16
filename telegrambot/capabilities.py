from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import OLLAMA_BASE_URL


@dataclass
class GPUInfo:
    name: str
    total_vram_bytes: int | None
    source: str
    approximate: bool = False


@dataclass
class ModelProfile:
    name: str
    capabilities: list[str] = field(default_factory=list)
    max_context_length: int = 8192
    runtime_context_length: int | None = None
    size_bytes: int | None = None
    size_vram_bytes: int | None = None
    kv_cache_bytes_per_token: int | None = None
    projector_info: dict[str, Any] | None = None

    @property
    def supports_vision(self) -> bool:
        if self.capabilities:
            return "vision" in self.capabilities
        lowered = self.name.lower()
        return bool(self.projector_info) or any(
            marker in lowered for marker in ("vision", "llava", "gemma3", "qwen-vl")
        )


@dataclass
class HistoryBudget:
    context_tokens: int
    history_tokens: int
    max_output_tokens: int
    vram_context_tokens: int | None = None


def _positive_int(value: Any) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if result > 0 else None


def _same_model(left: str, right: str) -> bool:
    def normalize(value: str) -> str:
        return value if ":" in value.rsplit("/", 1)[-1] else f"{value}:latest"

    return left == right or normalize(left) == normalize(right)


def _detect_nvidia_gpu() -> GPUInfo | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=6,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    candidates = []
    for line in result.stdout.splitlines():
        name, separator, memory = line.rpartition(",")
        memory_mb = _positive_int(memory.strip())
        if separator and name.strip() and memory_mb:
            candidates.append((memory_mb, name.strip()))
    if not candidates:
        return None
    memory_mb, name = max(candidates)
    return GPUInfo(name, memory_mb * 1024 * 1024, "nvidia-smi")


def _detect_windows_gpu() -> GPUInfo | None:
    executable = shutil.which("powershell.exe") or shutil.which("powershell")
    if os.name != "nt" or not executable:
        return None
    try:
        result = subprocess.run(
            [
                executable,
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=True,
        )
        payload = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None

    adapters = payload if isinstance(payload, list) else [payload]
    candidates = []
    for adapter in adapters:
        if not isinstance(adapter, dict) or not adapter.get("Name"):
            continue
        candidates.append(
            (_positive_int(adapter.get("AdapterRAM")) or 0, str(adapter["Name"]))
        )
    if not candidates:
        return None
    memory_bytes, name = max(candidates)
    return GPUInfo(
        name=name,
        total_vram_bytes=memory_bytes or None,
        source="Windows CIM",
        approximate=True,
    )


def detect_gpu() -> GPUInfo | None:
    """Return the GPU with the largest reported VRAM, if one can be detected."""
    return _detect_nvidia_gpu() or _detect_windows_gpu()


def _find_model(items: list[dict[str, Any]], model: str) -> dict[str, Any] | None:
    for item in items:
        if _same_model(str(item.get("model") or item.get("name") or ""), model):
            return item
    return None


def _model_context_and_kv(model_info: dict[str, Any]) -> tuple[int, int | None]:
    context_length = 8192
    architecture = None
    for key, value in model_info.items():
        if key.endswith(".context_length"):
            context_length = _positive_int(value) or context_length
            architecture = key[: -len(".context_length")]
            break

    if not architecture:
        return context_length, None

    def info_number(suffix: str) -> int | None:
        return _positive_int(model_info.get(f"{architecture}.{suffix}"))

    layers = info_number("block_count")
    kv_heads = info_number("attention.head_count_kv")
    key_length = info_number("attention.key_length")
    value_length = info_number("attention.value_length") or key_length
    if not key_length:
        embedding_length = info_number("embedding_length")
        head_count = info_number("attention.head_count")
        if embedding_length and head_count:
            key_length = embedding_length // head_count
            value_length = value_length or key_length

    if layers and kv_heads and key_length and value_length:
        # K + V, FP16/BF16 cache. Quantized/Sliding-window caches may use less.
        kv_bytes = 2 * layers * kv_heads * (key_length + value_length)
        return context_length, kv_bytes
    return context_length, None


def inspect_model(model: str) -> ModelProfile:
    """Read local model capabilities and memory data from Ollama."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/show",
        json={"model": model},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    model_info = data.get("model_info") or {}
    max_context, kv_bytes = _model_context_and_kv(model_info)
    capabilities = [str(item) for item in data.get("capabilities") or []]
    profile = ModelProfile(
        name=model,
        capabilities=capabilities,
        max_context_length=max_context,
        kv_cache_bytes_per_token=kv_bytes,
        projector_info=data.get("projector_info"),
    )

    try:
        tags_response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=8)
        tags_response.raise_for_status()
        tag = _find_model(tags_response.json().get("models") or [], model)
        if tag:
            profile.size_bytes = _positive_int(tag.get("size"))
    except (requests.RequestException, ValueError, TypeError):
        pass

    try:
        ps_response = requests.get(f"{OLLAMA_BASE_URL}/api/ps", timeout=8)
        ps_response.raise_for_status()
        running = _find_model(ps_response.json().get("models") or [], model)
        if running:
            profile.runtime_context_length = _positive_int(running.get("context_length"))
            profile.size_bytes = _positive_int(running.get("size")) or profile.size_bytes
            profile.size_vram_bytes = _positive_int(running.get("size_vram"))
    except (requests.RequestException, ValueError, TypeError):
        pass

    return profile


def estimate_tokens(text: str) -> int:
    """Conservative tokenizer-free estimate, suitable for mixed Russian/English."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def calculate_history_budget(
    profile: ModelProfile,
    gpu: GPUInfo | None,
    system_prompt: str,
    configured_max_tokens: int,
) -> HistoryBudget:
    """Choose a safe context and reserve about 65% of free input for history."""
    max_context = max(512, profile.max_context_length)
    if profile.runtime_context_length:
        context = min(max_context, profile.runtime_context_length)
    elif gpu and gpu.total_vram_bytes:
        vram_gib = gpu.total_vram_bytes / (1024 ** 3)
        # Match Ollama's conservative defaults rather than allocating the model maximum.
        default_context = 4096 if vram_gib < 24 else 32768 if vram_gib < 48 else 262144
        context = min(max_context, default_context)
    else:
        context = min(max_context, 8192)

    vram_context = None
    if (
        gpu
        and not gpu.approximate
        and gpu.total_vram_bytes
        and profile.kv_cache_bytes_per_token
        and (profile.size_vram_bytes or profile.size_bytes)
    ):
        model_memory = profile.size_vram_bytes or profile.size_bytes or 0
        free_vram = gpu.total_vram_bytes - model_memory - 512 * 1024 * 1024
        vram_context = max(512, free_vram // profile.kv_cache_bytes_per_token)
        context = min(context, vram_context)

    context = max(512, context)
    if configured_max_tokens > 0:
        max_output = min(configured_max_tokens, max(128, context // 3))
    else:
        max_output = max(128, context // 4)

    system_tokens = estimate_tokens(system_prompt)
    safety_reserve = max(128, context // 20)
    available_input = max(128, context - max_output - system_tokens - safety_reserve)
    history_tokens = max(128, int(available_input * 0.65))
    return HistoryBudget(
        context_tokens=context,
        history_tokens=history_tokens,
        max_output_tokens=max_output,
        vram_context_tokens=vram_context,
    )
