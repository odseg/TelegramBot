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

    async def handle_pdf(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> str | None:
        """Return PDF text, using OCR for pages without a text layer."""
        message = update.message
        if not message or not message.document:
            return

        document = message.document
        file_name = document.file_name or "document.pdf"
        max_pages = 20

        if document.file_size and document.file_size > 20_000_000:
            await message.reply_text(
                "PDF слишком большой. Максимальный размер — 20 МБ."
            )
            return

        try:
            telegram_file = await context.bot.get_file(document.file_id)
            file_data = await telegram_file.download_as_bytearray()

            pages_text = []

            with pymupdf.open(
                stream=bytes(file_data),
                filetype="pdf",
            ) as pdf:
                if pdf.needs_pass:
                    await message.reply_text(
                        "PDF защищён паролем. Обработка невозможна."
                    )
                    return

                total_pages = len(pdf)

                for page_index in range(min(total_pages, max_pages)):
                    page = pdf[page_index]

                    # Сначала пытаемся получить обычный текстовый слой.
                    text = page.get_text("text").strip()

                    # Если текстового слоя нет — это скан, запускаем EasyOCR.
                    if not text:
                        pixmap = page.get_pixmap(
                            dpi=150,
                            alpha=False,
                        )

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
                await message.reply_text(
                    "Не удалось найти или распознать текст в PDF."
                )
                return

            full_text = "\n\n".join(pages_text)
            if total_pages > max_pages:
                full_text += (
                    f"\n\nОбработаны первые {max_pages} страниц "
                    f"из {total_pages}."
                )

            return full_text

        except Exception as exc:
            await message.reply_text(f"Ошибка OCR PDF: {exc}")
            return None
