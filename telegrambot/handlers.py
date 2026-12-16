# handlers.py

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from .state import get_state
from .history_manager import append_exchange
from .ocr_handler import OCRHandler
from .markdown_utils import reply_markdown
from .llm import build_ollama_messages, call_ollama_chat
from .link_loader import (
    MAX_LINKS_PER_MESSAGE,
    extract_urls,
    load_link,
    remove_urls,
)
from .vision import analyze_image_with_ollama, analyze_images_with_ollama
from .config import DOWNLOAD_DIR
from . import commands as cmd

MAX_DOCUMENT_SIZE = 1_000_000   # Скачиваем файлы до 1 МБ.
MAX_DOCUMENT_CHARS = 30_000     # Ограничение текста, передаваемого модели.
MEDIA_GROUP_WAIT_SECONDS = 1.0  # Ждём остальные элементы Telegram-альбома.

async def handle_document(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Обрабатывает документ и текст его подписи."""
    message = update.message
    if not message or not message.document:
        return

    document = message.document
    file_name = document.file_name or "unnamed_file"
    caption = (message.caption or "").strip()

    if document.file_size and document.file_size > MAX_DOCUMENT_SIZE:
        await message.reply_text(
            f"Файл «{file_name}» получен, но он слишком большой. "
            "Максимальный размер текстового файла — 1 МБ."
        )
        return

    try:
        telegram_file = await context.bot.get_file(document.file_id)
        file_data = await telegram_file.download_as_bytearray()
    except Exception as exc:
        await message.reply_text(
            f"Не удалось скачать файл «{file_name}»: {exc}"
        )
        return

    if len(file_data) > MAX_DOCUMENT_SIZE:
        await message.reply_text(
            f"Файл «{file_name}» получен, но он слишком большой. "
            "Максимальный размер текстового файла — 1 МБ."
        )
        return

    # Пробуем определить, является ли файл текстовым.
    file_text = None

    if b"\x00" not in file_data[:4096]:
        for encoding in ("utf-8-sig", "cp1251", "utf-8"):
            try:
                file_text = file_data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

    if file_text is None:
        if not caption:
            await message.reply_text(
                f"Файл «{file_name}» получен.\n"
                "Его содержимое нельзя прочитать как текст. "
                "Для анализа кода отправьте текстовый файл."
            )
            return

        # Подпись обрабатываем даже если сам файл бинарный.
        user_text = (
            f"{caption}\n\n"
            f"Пользователь прикрепил файл «{file_name}», "
            "но его содержимое является бинарным и не передано. "
            "Не выдумывай содержимое файла."
        )
    else:
        truncated = len(file_text) > MAX_DOCUMENT_CHARS
        file_text = file_text[:MAX_DOCUMENT_CHARS]

        request = caption or (
            "Проанализируй прикреплённый файл: "
            "объясни его назначение и укажи возможные ошибки."
        )

        user_text = (
            f"{request}\n\n"
            f"Имя файла: {file_name}\n"
            "Содержимое файла находится между маркерами:\n"
            "--- BEGIN FILE ---\n"
            f"{file_text}\n"
            "--- END FILE ---"
        )

        if truncated:
            user_text += (
                "\n\nСодержимое файла было обрезано до "
                f"{MAX_DOCUMENT_CHARS} символов."
            )

    state = get_state(update.effective_chat.id)
    messages = build_ollama_messages(state, user_text)

    try:
        answer = await asyncio.to_thread(
            call_ollama_chat,
            messages,
            state.config.model,
            state.config.temperature,
            state.config.max_output_tokens,
            state.config.context_length,
        )
    except Exception as exc:
        await reply_markdown(
            update,
            context,
            f"Error talking to Ollama: `{exc}`",
        )
        return

    await append_exchange(state, user_text, answer)

    await reply_markdown(update, context, answer)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    chat_id = update.effective_chat.id
    state = get_state(chat_id)
    user_text = update.message.text

    print(">>> 1. Start handle_message:", repr(user_text))

    messages = build_ollama_messages(state, user_text)

    try:
        answer = await asyncio.to_thread(
            call_ollama_chat,
            messages,
            state.config.model,
            state.config.temperature,
            state.config.max_output_tokens,
            state.config.context_length,
        )
        print(">>> 2. Get answer from Ollama , lenght:", len(answer), "text:", repr(answer[:100]))

    except Exception as e:
        await reply_markdown(update, context, f"Error talking to Ollama: `{e}`")
        return

    await append_exchange(state, user_text, answer)

    await reply_markdown(update, context, answer)


async def handle_link_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    ocr: OCRHandler,
    urls: list[str],
) -> None:
    """Download all links and analyze them together with the user's instruction."""
    message = update.message
    if not message or not message.text:
        return

    state = get_state(update.effective_chat.id)
    selected_urls = urls[:MAX_LINKS_PER_MESSAGE]
    results = await asyncio.gather(
        *(asyncio.to_thread(load_link, url) for url in selected_urls)
    )

    content_parts: list[str] = []
    image_paths: list[str] = []
    successful_sources = 0

    try:
        for source_url, result in zip(selected_urls, results):
            if result.error:
                content_parts.append(
                    f"--- Ссылка: {source_url} ---\n"
                    f"[Не удалось обработать: {result.error}]"
                )
                continue

            if result.kind == "pdf":
                try:
                    recognized_text = await ocr.extract_pdf_text(result.data)
                except Exception as exc:
                    content_parts.append(
                        f"--- PDF «{result.name}», {result.url} ---\n"
                        f"[Ошибка обработки PDF: {exc}]"
                    )
                    continue
                content_parts.append(
                    f"--- PDF «{result.name}», {result.url} ---\n"
                    f"{recognized_text}"
                )
                successful_sources += 1
                continue

            if result.kind == "image" and result.file_path:
                image_paths.append(str(result.file_path))
                content_parts.append(
                    f"[Изображение «{result.name}»: {result.url}]"
                )
                successful_sources += 1
                continue

            if result.kind in {"webpage", "text"}:
                source_type = "Веб-страница" if result.kind == "webpage" else "Файл"
                content_parts.append(
                    f"--- {source_type} «{result.name}», {result.url} ---\n"
                    f"{result.text}"
                )
                successful_sources += 1

        if len(urls) > MAX_LINKS_PER_MESSAGE:
            content_parts.append(
                f"[Обработаны только первые {MAX_LINKS_PER_MESSAGE} ссылок; "
                f"пропущено: {len(urls) - MAX_LINKS_PER_MESSAGE}]"
            )

        if not successful_sources:
            errors = "\n".join(
                f"• {url}: {result.error or 'неподдерживаемое содержимое'}"
                for url, result in zip(selected_urls, results)
            )
            await message.reply_text(
                f"Не удалось обработать содержимое ссылок.\n{errors}"
            )
            return

        request = remove_urls(message.text).strip()
        if not request:
            request = (
                "Проанализируй содержимое всех ссылок как единый набор материалов. "
                "Опиши основное содержание и учитывай связи между источниками."
            )

        combined_text = (
            f"{request}\n\n"
            f"Количество обработанных источников: {successful_sources}\n\n"
            + "\n\n".join(content_parts)
        )

        if image_paths:
            answer = await asyncio.to_thread(
                analyze_images_with_ollama,
                image_paths,
                combined_text,
                state,
            )
        else:
            messages = build_ollama_messages(state, combined_text)
            answer = await asyncio.to_thread(
                call_ollama_chat,
                messages,
                state.config.model,
                state.config.temperature,
                state.config.max_output_tokens,
                state.config.context_length,
            )

        await append_exchange(state, combined_text, answer)
        await reply_markdown(update, context, answer)
    except Exception as exc:
        logging.exception("Error processing message links")
        await reply_markdown(update, context, f"Error processing links: `{exc}`")
    finally:
        for image_path in image_paths:
            try:
                Path(image_path).unlink(missing_ok=True)
            except Exception as exc:
                logging.warning(f"Could not delete linked image {image_path}: {exc}")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Analyze a photo or an image document with a vision model."""
    message = update.message
    if not message:
        return

    if message.photo:
        attachment = message.photo[-1]
    elif message.document:
        attachment = message.document
    else:
        return

    chat_id = update.effective_chat.id
    state = get_state(chat_id)
    caption = (message.caption or "").strip()
    question = caption or "Describe this image."
    file_path = None

    try:
        file = await context.bot.get_file(attachment.file_id)
        img_dir = DOWNLOAD_DIR / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        file_path = img_dir / f"{file.file_id}.jpg"
        await file.download_to_drive(str(file_path))

        answer = await asyncio.to_thread(
            analyze_image_with_ollama,
            str(file_path),
            question,
            state,
        )

        await append_exchange(state, f"[Image] {question}", answer)
        await reply_markdown(update, context, answer)

    except Exception as e:
        logging.exception("Error processing image")
        await reply_markdown(update, context, f"Error analyzing image: `{e}`")

    finally:
        if file_path is not None:
            try:
                file_path.unlink(missing_ok=True)
            except Exception as e:
                logging.warning(f"Could not delete temp image {file_path}: {e}")


async def handle_media_group(
    updates: list[Update],
    context: ContextTypes.DEFAULT_TYPE,
    ocr: OCRHandler,
) -> None:
    """Build one LLM request from all files in a Telegram media group."""
    ordered_updates = sorted(
        (item for item in updates if item.message),
        key=lambda item: item.message.message_id or 0,
    )
    if not ordered_updates:
        return

    first_update = ordered_updates[0]
    state = get_state(first_update.effective_chat.id)
    captions: list[str] = []
    content_parts: list[str] = []
    image_paths = []

    try:
        for item in ordered_updates:
            message = item.message
            caption = (message.caption or "").strip()
            if caption:
                captions.append(caption)

            is_image_document = bool(
                message.document
                and message.document.mime_type
                and message.document.mime_type.startswith("image/")
            )
            if message.photo or is_image_document:
                attachment = message.photo[-1] if message.photo else message.document
                file = await context.bot.get_file(attachment.file_id)
                img_dir = DOWNLOAD_DIR / "images"
                img_dir.mkdir(parents=True, exist_ok=True)
                image_path = img_dir / f"{file.file_id}.jpg"
                await file.download_to_drive(str(image_path))
                image_paths.append(str(image_path))

                image_name = (
                    attachment.file_name
                    if is_image_document and attachment.file_name
                    else f"image_{len(image_paths)}.jpg"
                )
                content_parts.append(f"[Изображение: {image_name}]")
                continue

            document = message.document
            if not document:
                continue

            file_name = document.file_name or "unnamed_file"
            is_pdf = (
                file_name.lower().endswith(".pdf")
                or document.mime_type == "application/pdf"
            )
            if is_pdf:
                recognized_text = await ocr.handle_pdf(item, context)
                content_parts.append(
                    f"--- PDF «{file_name}» ---\n"
                    + (recognized_text or "[Не удалось извлечь текст PDF]")
                )
                continue

            if document.file_size and document.file_size > MAX_DOCUMENT_SIZE:
                content_parts.append(
                    f"--- Документ «{file_name}» ---\n"
                    "[Файл пропущен: размер превышает 1 МБ]"
                )
                continue

            telegram_file = await context.bot.get_file(document.file_id)
            file_data = await telegram_file.download_as_bytearray()
            if len(file_data) > MAX_DOCUMENT_SIZE:
                content_parts.append(
                    f"--- Документ «{file_name}» ---\n"
                    "[Файл пропущен: размер превышает 1 МБ]"
                )
                continue

            file_text = None
            if b"\x00" not in file_data[:4096]:
                for encoding in ("utf-8-sig", "cp1251", "utf-8"):
                    try:
                        file_text = file_data.decode(encoding)
                        break
                    except UnicodeDecodeError:
                        continue

            if file_text is None:
                content_parts.append(
                    f"--- Документ «{file_name}» ---\n"
                    "[Бинарное содержимое не передано модели]"
                )
                continue

            truncated = len(file_text) > MAX_DOCUMENT_CHARS
            file_text = file_text[:MAX_DOCUMENT_CHARS]
            if truncated:
                file_text += (
                    f"\n[Содержимое обрезано до {MAX_DOCUMENT_CHARS} символов]"
                )
            content_parts.append(f"--- Документ «{file_name}» ---\n{file_text}")

        request = "\n".join(captions) or (
            "Проанализируй все прикреплённые файлы как единый набор материалов. "
            "Учитывай связи между ними и дай один общий ответ."
        )
        combined_text = (
            f"{request}\n\n"
            f"Количество файлов: {len(ordered_updates)}\n\n"
            + "\n\n".join(content_parts)
        )

        if image_paths:
            answer = await asyncio.to_thread(
                analyze_images_with_ollama,
                image_paths,
                combined_text,
                state,
            )
        else:
            messages = build_ollama_messages(state, combined_text)
            answer = await asyncio.to_thread(
                call_ollama_chat,
                messages,
                state.config.model,
                state.config.temperature,
                state.config.max_output_tokens,
                state.config.context_length,
            )

        await append_exchange(state, combined_text, answer)
        await reply_markdown(first_update, context, answer)

    except Exception as exc:
        logging.exception("Error processing media group")
        await reply_markdown(
            first_update,
            context,
            f"Error processing attached files: `{exc}`",
        )
    finally:
        for image_path in image_paths:
            try:
                Path(image_path).unlink(missing_ok=True)
            except Exception as exc:
                logging.warning(f"Could not delete temp image {image_path}: {exc}")


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cmd_text = ""
    if update.message and update.message.text:
        cmd_text = update.message.text.split()[0]
    text = (
        f"I don't recognize the command `{cmd_text}`.\n"
        "Use /help to see all available commands."
    )
    await reply_markdown(update, context, text)

def register_handlers(application: Application) -> None:
    """Register command handlers first, then media and plain-text handlers."""

    ocr = OCRHandler(application)
    pending_media_groups: dict[str, dict] = {}
    media_group_lock = asyncio.Lock()

    async def flush_media_group_later(
        media_group_id: str,
        group: dict,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        try:
            await asyncio.sleep(MEDIA_GROUP_WAIT_SECONDS)
        except asyncio.CancelledError:
            return

        async with media_group_lock:
            if pending_media_groups.get(media_group_id) is not group:
                return
            updates = list(group["updates"])
            pending_media_groups.pop(media_group_id, None)

        await handle_media_group(updates, context, ocr)

    async def collect_media_group(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> bool:
        message = update.message
        media_group_id = message.media_group_id if message else None
        if not media_group_id:
            return False

        async with media_group_lock:
            group = pending_media_groups.setdefault(
                media_group_id,
                {"updates": [], "task": None},
            )
            group["updates"].append(update)
            previous_task = group["task"]
            if previous_task and not previous_task.done():
                previous_task.cancel()
            group["task"] = asyncio.create_task(
                flush_media_group_later(media_group_id, group, context)
            )
        return True

    async def route_image(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Collect image albums or send a single image to the vision model."""
        if await collect_media_group(update, context):
            return
        await handle_photo(update, context)

    async def route_document(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Collect file albums; OCR a single PDF or analyze a single document."""
        message = update.message
        if not message or not message.document:
            return

        if await collect_media_group(update, context):
            return

        document = message.document
        file_name = document.file_name or "document.pdf"
        is_pdf = (
            file_name.lower().endswith(".pdf")
            or document.mime_type == "application/pdf"
        )

        if not is_pdf:
            await handle_document(update, context)
            return

        recognized_text = await ocr.handle_pdf(update, context)
        if not recognized_text:
            return

        # Keep the recognized representation instead of the unavailable binary PDF.
        # Subsequent messages can therefore refer to the document's actual text.
        state = get_state(update.effective_chat.id)
        await append_exchange(
            state,
            f"Пользователь загрузил PDF «{file_name}».",
            recognized_text,
        )

        # A caption is an optional instruction for the recognized document.
        caption = (message.caption or "").strip()
        if not caption:
            await message.reply_text(
                f"PDF «{file_name}» обработан. "
                "Теперь можно задавать вопросы по его содержимому."
            )
            return

        messages = build_ollama_messages(state, caption)
        try:
            answer = await asyncio.to_thread(
                call_ollama_chat,
                messages,
                state.config.model,
                state.config.temperature,
                state.config.max_output_tokens,
                state.config.context_length,
            )
        except Exception as exc:
            await reply_markdown(
                update,
                context,
                f"Error talking to Ollama: `{exc}`",
            )
            return

        await append_exchange(state, caption, answer)
        await reply_markdown(update, context, answer)

    async def route_message(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Read links when present; keep ordinary messages on the fast path."""
        text = update.message.text if update.message else None
        urls = extract_urls(text) if text else []
        if urls:
            await handle_link_message(update, context, ocr, urls)
            return
        await handle_message(update, context)

    # Commands must precede message handlers so they never reach the LLM as text.
    application.add_handler(CommandHandler("start", cmd.start))
    application.add_handler(CommandHandler("help", cmd.help_command))
    application.add_handler(CommandHandler("see_models", cmd.see_models))
    application.add_handler(CommandHandler("current_model", cmd.current_model))
    application.add_handler(CommandHandler("change_model", cmd.change_model))
    application.add_handler(CommandHandler("reset", cmd.reset))
    application.add_handler(CommandHandler("set_system", cmd.set_system))
    application.add_handler(CommandHandler("see_system", cmd.see_system))
    application.add_handler(CommandHandler("mode", cmd.mode_command))
    application.add_handler(CommandHandler("set_temperature", cmd.set_temperature))
    application.add_handler(CommandHandler("see_temperature", cmd.see_temperature))
    application.add_handler(CommandHandler("set_max_tokens", cmd.set_max_tokens))
    application.add_handler(CommandHandler("see_max_tokens", cmd.see_max_tokens))
    application.add_handler(CommandHandler("context", cmd.context_cmd))
    application.add_handler(CommandHandler("ping", cmd.ping))
    application.add_handler(CommandHandler("summarize", cmd.summarize_text))
    application.add_handler(CommandHandler("summarize_before", cmd.summarize_before))
    application.add_handler(CommandHandler("translate", cmd.translate_cmd))
    application.add_handler(CommandHandler("web", cmd.web_cmd))

    application.add_handler(MessageHandler(
        filters.PHOTO | filters.Document.IMAGE,
        route_image,
    ))
    application.add_handler(MessageHandler(
        filters.Document.ALL & ~filters.Document.IMAGE,
        route_document,
    ))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, route_message)
    )

    # Unknown commands must remain last.
    application.add_handler(MessageHandler(filters.COMMAND, unknown_command))