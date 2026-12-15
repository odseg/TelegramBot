from __future__ import annotations

from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import ContextTypes
from chatgpt_md_converter import telegram_format
from telegram_text_splitter import split_markdown_into_chunks

def markdown_to_telegram_html(text: str) -> str:
    """Convert ChatGPT-style Markdown into Telegram-safe HTML."""
    return telegram_format(text)


async def reply_markdown(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text: str,
) -> None:
    """Reply to the current message using Markdown rendered as Telegram HTML."""
    if not update.message:
        return
#    html = markdown_to_telegram_html(text)
#    await update.message.reply_text(html, parse_mode=ParseMode.HTML)

# Step 1: Split the Markdown into chunks suitable for Telegram
    chunks = split_markdown_into_chunks(text)

# Step 2: Convert each chunk to Telegram-compatible HTML and send
    for chunk in chunks:
        html_chunk = telegram_format(chunk)
        print(html_chunk)  # Replace this with bot.send_message(...) using ParseMode.HTML
        await update.message.reply_text(html_chunk, parse_mode=ParseMode.HTML)
