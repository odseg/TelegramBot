from __future__ import annotations

import asyncio
import io

import easyocr
import numpy as np
from PIL import Image
from telegram import Update
from telegram.ext import ContextTypes
import pymupdf

# Инициализация модели
reader = easyocr.Reader(["ru", "en"], gpu=True)


class OCRHandler:
    def __init__(self, bot):
        self.bot = bot
        self.reader = reader

    async def extract_pdf_text(
        self,
        file_data: bytes | bytearray,
        max_pages: int = 20,
    ) -> str:
        """Extract PDF bytes, using OCR for pages without a text layer."""
        pages_text = []

        with pymupdf.open(
            stream=bytes(file_data),
            filetype="pdf",
        ) as pdf:
            if pdf.needs_pass:
                raise ValueError("PDF защищён паролем. Обработка невозможна.")

            total_pages = len(pdf)
            for page_index in range(min(total_pages, max_pages)):
                page = pdf[page_index]
                text = page.get_text("text").strip()

                if not text:
                    pixmap = page.get_pixmap(dpi=150, alpha=False)
                    image = Image.open(
                        io.BytesIO(pixmap.tobytes("png"))
                    ).convert("RGB")
                    results = await asyncio.to_thread(
                        self.reader.readtext,
                        np.asarray(image),
                    )
                    text = "\n".join(
                        str(result[1]) for result in results
                    ).strip()

                if text:
                    pages_text.append(
                        f"--- Страница {page_index + 1} ---\n{text}"
                    )

        if not pages_text:
            raise ValueError("Не удалось найти или распознать текст в PDF.")

        full_text = "\n\n".join(pages_text)
        if total_pages > max_pages:
            full_text += (
                f"\n\nОбработаны первые {max_pages} страниц из {total_pages}."
            )
        return full_text

    async def handle_pdf(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> str | None:
        """Download a Telegram PDF and return its recognized text."""
        message = update.message
        if not message or not message.document:
            return None

        document = message.document
        if document.file_size and document.file_size > 20_000_000:
            await message.reply_text(
                "PDF слишком большой. Максимальный размер — 20 МБ."
            )
            return None

        try:
            telegram_file = await context.bot.get_file(document.file_id)
            file_data = await telegram_file.download_as_bytearray()
            if len(file_data) > 20_000_000:
                await message.reply_text(
                    "PDF слишком большой. Максимальный размер — 20 МБ."
                )
                return None
            return await self.extract_pdf_text(file_data)
        except ValueError as exc:
            await message.reply_text(str(exc))
            return None
        except Exception as exc:
            await message.reply_text(f"Ошибка OCR PDF: {exc}")
            return None
