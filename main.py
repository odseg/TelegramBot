from __future__ import annotations

import logging
from telegram.ext import ApplicationBuilder

from telegrambot.capabilities import ModelProfile, detect_gpu, inspect_model
from telegrambot.config import BOT_TOKEN, DEFAULT_MODEL, TELEGRAM_OWNER_ID
from telegrambot.handlers import register_handlers
from telegrambot.state import configure_runtime

def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

    if not BOT_TOKEN or BOT_TOKEN == "PUT_YOUR_TOKEN_HERE":
        raise RuntimeError(
            "Set TELEGRAM_BOT_TOKEN env var or edit BOT_TOKEN in personalbot/config.py."
        )

    if TELEGRAM_OWNER_ID is None:
        logging.warning(
            "Set TELEGRAM_OWNER_ID in telegrambot/config.py; "
            "all settings-changing commands are currently disabled"
        )

    gpu = detect_gpu()
    try:
        profile = inspect_model(DEFAULT_MODEL)
    except Exception as exc:
        logging.warning("Could not inspect default model %s: %s", DEFAULT_MODEL, exc)
        profile = ModelProfile(name=DEFAULT_MODEL)

    budget = configure_runtime(profile, gpu)
    capabilities = ", ".join(profile.capabilities) or "unknown"
    logging.info("Model: %s", profile.name)
    logging.info("Capabilities: %s; vision=%s", capabilities, profile.supports_vision)
    if gpu:
        vram = (
            f"{gpu.total_vram_bytes / (1024 ** 3):.1f} GiB"
            if gpu.total_vram_bytes
            else "unknown"
        )
        logging.info(
            "GPU: %s; VRAM: %s; source=%s%s",
            gpu.name,
            vram,
            gpu.source,
            " (approximate)" if gpu.approximate else "",
        )
    else:
        logging.warning("GPU was not detected; using a conservative history budget")
    logging.info(
        "Context: %d tokens; history budget: %d tokens; output reserve: %d tokens",
        budget.context_tokens,
        budget.history_tokens,
        budget.max_output_tokens,
    )

    application = ApplicationBuilder().token(BOT_TOKEN).build()
    register_handlers(application)
    application.run_polling()


if __name__ == "__main__":
    main()
