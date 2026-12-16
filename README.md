# TelegramBot — Local Ollama Chatbot

[Русский](#русский) · [English](#english)

---

## Русский

Telegram-бот для работы с локальными языковыми моделями через Ollama. Поддерживает текстовый диалог, анализ изображений, автоматическое OCR PDF, совместную обработку нескольких файлов, веб-поиск и адаптивное сжатие истории.

История и настройки чатов хранятся только в памяти и сбрасываются при перезапуске.

### Возможности

- Диалог с учётом контекста для каждого Telegram-чата.
- Просмотр и переключение локальных моделей Ollama.
- Системные промпты, режимы, температура и лимит генерации.
- Определение возможностей модели, GPU и VRAM при запуске и смене модели.
- Автоматический расчёт контекста, лимита ответа и бюджета истории.
- Автоматическая суммаризация истории при превышении рассчитанного бюджета.
- Анализ фотографий и изображений-документов vision-моделью.
- Автоматическое извлечение текста из PDF и OCR сканированных страниц.
- Объединение файлов Telegram-альбома в один общий запрос к модели.
- Веб-поиск через DuckDuckGo с формированием ответа по результатам.
- Анализ веб-страниц и прямых ссылок на PDF, изображения и текстовые файлы.
- Суммаризация и перевод.
- Преобразование Markdown в Telegram HTML и разбиение длинных ответов.
- Команды изменения настроек доступны только владельцу бота.

### Требования

- Python 3.10 или новее.
- Установленный и запущенный Ollama.
- Telegram-бот, созданный через `@BotFather`.
- Локальная модель Ollama. Для изображений нужна модель с поддержкой vision.
- GPU рекомендуется для EasyOCR и больших моделей, но обработка текстового диалога может работать и на CPU.

### Установка

```bash
git clone https://github.com/odseg/TelegramBot.git
cd TelegramBot
python -m venv .venv
```

Активация окружения:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Установка зависимостей и пример загрузки модели:

```bash
pip install -r requirements.txt
ollama pull gemma3:4b
```

### Настройка

Основные параметры находятся в `telegrambot/config.py`.

| Параметр | Назначение |
|---|---|
| `BOT_TOKEN` | Токен Telegram-бота. В репозитории используется `PUT_YOUR_TOKEN_HERE`. |
| `TELEGRAM_OWNER_ID` | Числовой Telegram ID владельца без кавычек. По умолчанию `None`. |
| `OLLAMA_BASE_URL` | Адрес Ollama, по умолчанию `http://localhost:11434`. |
| `DEFAULT_MODEL` | Модель, загружаемая при старте, например `gemma3:4b`. |
| `DEFAULT_TEMPERATURE` | Начальная температура генерации, по умолчанию `0.4`. |
| `DEFAULT_MAX_TOKENS` | Начальный лимит генерации. `0` включает автоматический безопасный лимит. |
| `DOWNLOAD_DIR` | Каталог для временных изображений, по умолчанию `downloads`. |

Пример:

```python
BOT_TOKEN = "1234567890:replace_with_your_token"
TELEGRAM_OWNER_ID = 123456789
DEFAULT_MODEL = "gemma3:4b"
DEFAULT_TEMPERATURE = 0.4
DEFAULT_MAX_TOKENS = 16384
```

`BOT_TOKEN`, `OLLAMA_BASE_URL`, `DEFAULT_MODEL` и `DOWNLOAD_DIR` также поддерживают значения из соответствующих переменных окружения. `TELEGRAM_OWNER_ID` задаётся непосредственно в `config.py`.

Чтобы узнать свой Telegram ID, можно отправить `/start` боту `@userinfobot`. Не используйте `@username` или номер телефона.

Если `TELEGRAM_OWNER_ID = None`, команды изменения настроек отключены для всех. Первый пользователь автоматически владельцем не становится.

### Запуск

```bash
python main.py
```

При запуске в журнал выводятся:

- выбранная модель и её возможности;
- видеокарта, VRAM и источник данных;
- рассчитанный контекст;
- бюджет истории и резерв для ответа.

### Команды

#### Изменение настроек — только владелец

| Команда | Описание |
|---|---|
| `/change_model <name>` | Проверить установленную модель, переключиться на неё и пересчитать ресурсы. |
| `/reset` | Очистить историю текущего чата. |
| `/set_system <text>` | Установить пользовательский системный промпт. |
| `/mode <name>` | Выбрать `default`, `coder`, `translator` или `teacher`. |
| `/set_temperature <float>` | Установить температуру от `0.0` до `2.0`. |
| `/set_max_tokens <int>` | Установить лимит генерации; `0` — автоматический безопасный лимит. |

Значения `/set_temperature` и `/set_max_tokens` действуют до перезапуска. После него снова применяются `DEFAULT_TEMPERATURE` и `DEFAULT_MAX_TOKENS` из `config.py`.

#### Чтение и обычная работа

| Команда | Описание |
|---|---|
| `/start`, `/help` | Показать справку. |
| `/see_models` | Показать модели локального Ollama. |
| `/current_model` | Показать модель, возможности, vision и контекст. |
| `/see_system` | Показать системный промпт. |
| `/see_temperature` | Показать температуру. |
| `/see_max_tokens` | Показать пользовательский лимит генерации. |
| `/context` | Показать конфигурацию, GPU, VRAM и использование истории. |
| `/ping` | Проверить отклик бота. |
| `/summarize <text>` | Суммаризировать указанный текст без изменения истории. |
| `/summarize_before` | Суммаризировать текущую историю. |
| `/translate <lang> <text>` | Перевести текст. |
| `/web <query>` | Выполнить поиск и ответить по результатам. |

### Ссылки

Бот автоматически обрабатывает HTTP(S)-ссылки в обычном сообщении:

- с веб-страниц извлекается основной текст;
- прямые ссылки на текстовые файлы загружаются и передаются модели;
- PDF проходят извлечение текстового слоя и OCR сканированных страниц;
- изображения анализируются vision-моделью;
- несколько ссылок и текст задания объединяются в один общий запрос.

За одно сообщение обрабатываются первые 5 ссылок. Ограничения: текстовые файлы — 1 МБ, HTML — 5 МБ, PDF и изображения — 20 МБ, извлечённый текст одного источника — 30 000 символов. Ссылки на локальные и частные сети блокируются. Временные изображения удаляются после обработки, распознанный PDF отдельно не отправляется пользователю.

### PDF

PDF обрабатывается автоматически, команды OCR не требуются:

1. Извлекается существующий текстовый слой.
2. Страницы без текстового слоя обрабатываются EasyOCR.
3. Поддерживаются файлы до 20 МБ, обрабатываются первые 20 страниц.
4. Полный распознанный текст не отправляется пользователю.
5. Текст сохраняется в истории и используется для следующих вопросов вместо бинарного PDF.

Без подписи бот возвращает короткое подтверждение. Если добавить подпись, например «Сделай выжимку», бот вернёт только ответ модели на это задание.

### Несколько файлов в одном запросе

Отправьте файлы одним Telegram-альбомом. Бот собирает элементы с одинаковым `media_group_id` и небольшую паузу ждёт остальные файлы.

- PDF заменяются распознанным текстом.
- Текстовые документы включаются под своими именами.
- Изображения передаются в Ollama одним набором.
- Подписи объединяются в общую инструкцию.
- Модель вызывается один раз для всего альбома, возвращается один общий ответ.

Одиночные файлы обрабатываются независимо обычным образом.

### Адаптивная история

Ollama `/api/show`, `/api/tags` и `/api/ps` используются для определения возможностей, размера и контекста модели. GPU определяется через `nvidia-smi`; в Windows доступен резервный метод CIM, значение VRAM которого может быть приблизительным.

При расчёте резервируется место под системный промпт, ответ и служебный запас. Если доступны параметры архитектуры, дополнительно оценивается KV-cache. Оценка токенов приблизительная и не требует внешнего токенизатора.

При превышении бюджета история суммаризируется фрагментами, а последние сообщения сохраняются без сжатия, если возможно. Если Ollama недоступна во время сжатия, старые данные аварийно обрезаются.

### Структура

```text
TelegramBot/
├── main.py
├── requirements.txt
├── telegrambot/
│   ├── capabilities.py      # модель, GPU, VRAM и бюджет контекста
│   ├── commands.py          # команды и проверка владельца
│   ├── config.py            # безопасные значения по умолчанию
│   ├── handlers.py          # сообщения, документы, альбомы
│   ├── history_manager.py   # автоматическое сжатие истории
│   ├── link_loader.py       # загрузка ссылок, HTML и прямых файлов
│   ├── llm.py               # текстовые запросы Ollama
│   ├── markdown_utils.py    # Telegram HTML
│   ├── ocr_handler.py       # PDF и OCR
│   ├── state.py             # состояние чатов в памяти
│   └── vision.py            # один или несколько изображений
└── web/
    └── web_tools.py         # DuckDuckGo
```

### Конфиденциальность и безопасность

- Сообщения проходят через серверы Telegram.
- LLM-запросы отправляются в настроенный Ollama.
- История не сохраняется на диск и удаляется при перезапуске.
- Временные изображения удаляются после обработки.
- Не публикуйте реальный токен, личный Telegram ID или загруженные документы.
- Каталоги `.venv`, `downloads`, кэши и локальные копии исключены через `.gitignore`.

### Устранение неполадок

- **`ModuleNotFoundError`**: активируйте окружение и выполните `pip install -r requirements.txt`.
- **Ollama недоступна**: проверьте `ollama list` и `OLLAMA_BASE_URL`.
- **Изображения не работают**: выберите модель с возможностью `vision`.
- **Команды настроек отклоняются**: укажите свой числовой `TELEGRAM_OWNER_ID` в `config.py` и перезапустите бота.
- **VRAM определяется приблизительно**: проверьте работу `nvidia-smi`; резервный Windows CIM может сообщать неточный объём.

### Лицензия

MIT.

---

## English

A Telegram bot for local language models running through Ollama. It supports multi-turn chat, image analysis, automatic PDF OCR, combined processing of file albums, web search, and adaptive history compression.

Chat history and settings are stored in memory only and are reset when the bot restarts.

### Features

- Per-chat conversations with context.
- Local Ollama model listing and switching.
- System prompts, behavior modes, temperature, and output limits.
- Model capability, GPU, and VRAM detection at startup and after model changes.
- Automatic context, output reserve, and history-budget calculation.
- Automatic history summarization when the calculated budget is exceeded.
- Vision analysis for photos and image documents.
- Automatic PDF text-layer extraction and OCR for scanned pages.
- One combined model request for all files in a Telegram album.
- DuckDuckGo web-augmented answers.
- Webpage reading plus direct links to PDFs, images, and text files.
- Summarization and translation helpers.
- Markdown-to-Telegram HTML conversion and long-response splitting.
- Owner-only settings commands.

### Requirements

- Python 3.10 or newer.
- Ollama installed and running.
- A Telegram bot created with `@BotFather`.
- A local Ollama model; image analysis requires a vision-capable model.
- A GPU is recommended for EasyOCR and larger models, although text chat can run on CPU.

### Installation

```bash
git clone https://github.com/odseg/TelegramBot.git
cd TelegramBot
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and download an example model:

```bash
pip install -r requirements.txt
ollama pull gemma3:4b
```

### Configuration

The main settings are in `telegrambot/config.py`.

| Setting | Purpose |
|---|---|
| `BOT_TOKEN` | Telegram bot token. The repository contains `PUT_YOUR_TOKEN_HERE`. |
| `TELEGRAM_OWNER_ID` | The owner's numeric Telegram user ID, without quotes. Defaults to `None`. |
| `OLLAMA_BASE_URL` | Ollama URL; defaults to `http://localhost:11434`. |
| `DEFAULT_MODEL` | Startup model, for example `gemma3:4b`. |
| `DEFAULT_TEMPERATURE` | Initial generation temperature; defaults to `0.4`. |
| `DEFAULT_MAX_TOKENS` | Initial output limit. `0` selects an automatic safe limit. |
| `DOWNLOAD_DIR` | Temporary image directory; defaults to `downloads`. |

Example:

```python
BOT_TOKEN = "1234567890:replace_with_your_token"
TELEGRAM_OWNER_ID = 123456789
DEFAULT_MODEL = "gemma3:4b"
DEFAULT_TEMPERATURE = 0.4
DEFAULT_MAX_TOKENS = 16384
```

`BOT_TOKEN`, `OLLAMA_BASE_URL`, `DEFAULT_MODEL`, and `DOWNLOAD_DIR` also support their corresponding environment variables. `TELEGRAM_OWNER_ID` is set directly in `config.py`.

You can obtain your numeric Telegram ID by sending `/start` to `@userinfobot`. Do not use an `@username` or phone number.

While `TELEGRAM_OWNER_ID` is `None`, settings commands are disabled for everyone. The first user is never automatically made the owner.

### Running

```bash
python main.py
```

Startup logs include the selected model and capabilities, GPU and VRAM source, effective context, history budget, and output reserve.

### Commands

#### Settings changes — owner only

| Command | Description |
|---|---|
| `/change_model <name>` | Inspect an installed model, switch to it, and recalculate resource limits. |
| `/reset` | Clear the current chat history. |
| `/set_system <text>` | Set a custom system prompt. |
| `/mode <name>` | Select `default`, `coder`, `translator`, or `teacher`. |
| `/set_temperature <float>` | Set temperature from `0.0` to `2.0`. |
| `/set_max_tokens <int>` | Set the output limit; `0` selects an automatic safe limit. |

Changes made with `/set_temperature` and `/set_max_tokens` last until restart. Startup then loads `DEFAULT_TEMPERATURE` and `DEFAULT_MAX_TOKENS` from `config.py` again.

#### Read-only and general commands

| Command | Description |
|---|---|
| `/start`, `/help` | Show help. |
| `/see_models` | List local Ollama models. |
| `/current_model` | Show the model, capabilities, vision support, and context. |
| `/see_system` | Show the system prompt. |
| `/see_temperature` | Show the temperature. |
| `/see_max_tokens` | Show the configured output setting. |
| `/context` | Show configuration, GPU, VRAM, and history usage. |
| `/ping` | Check responsiveness. |
| `/summarize <text>` | Summarize arbitrary text without changing history. |
| `/summarize_before` | Summarize the current conversation. |
| `/translate <lang> <text>` | Translate text. |
| `/web <query>` | Search the web and answer from the results. |

### Links

The bot automatically processes HTTP(S) links in ordinary messages:

- extracts readable text from webpages;
- downloads text files and includes them in the model request;
- extracts PDF text layers and uses OCR for scanned pages;
- sends directly linked images to the vision model;
- combines multiple links and the user's instruction into one request.

At most the first 5 links are processed per message. Limits: text files — 1 MB, HTML — 5 MB, PDFs and images — 20 MB, extracted text per source — 30,000 characters. Local and private-network targets are blocked. Temporary images are deleted after processing, and recognized PDF text is not sent back as a separate file.

### PDF files

PDF files are processed automatically without OCR commands:

1. The existing text layer is extracted.
2. Pages without a text layer are processed with EasyOCR.
3. Files up to 20 MB are accepted; at most the first 20 pages are processed.
4. The full recognized text is not sent back to the user.
5. Recognized text is retained in history for subsequent questions instead of the binary PDF.

Without a caption, the bot returns a short confirmation. With a caption such as “Summarize this document,” it returns only the model's answer to that instruction.

### Multiple files in one request

Send the files as a single Telegram album. The bot groups updates with the same `media_group_id` and briefly waits for the remaining files.

- PDFs are replaced with recognized text.
- Text documents are included under their file names.
- Images are attached to the same Ollama request.
- Album captions are combined into one instruction.
- The model is called once for the entire album and returns one answer.

Single files retain their independent processing behavior.

### Adaptive history

Ollama `/api/show`, `/api/tags`, and `/api/ps` provide model capabilities, size, and context information. GPU detection uses `nvidia-smi`, with Windows CIM as an approximate fallback.

The budget reserves space for the system prompt, generated answer, and a safety margin. KV-cache usage is also estimated when architecture metadata is available. Token counts are approximate and require no external tokenizer.

Over-budget history is summarized in context-sized chunks, while recent messages are kept verbatim when possible. If Ollama is unavailable during compression, old data is trimmed as a fallback.

### Project structure

```text
TelegramBot/
├── main.py
├── requirements.txt
├── telegrambot/
│   ├── capabilities.py      # model, GPU, VRAM, context budget
│   ├── commands.py          # commands and owner authorization
│   ├── config.py            # safe defaults
│   ├── handlers.py          # messages, documents, albums
│   ├── history_manager.py   # automatic history compression
│   ├── link_loader.py       # URL, HTML, and direct-file loading
│   ├── llm.py               # Ollama text requests
│   ├── markdown_utils.py    # Telegram HTML
│   ├── ocr_handler.py       # PDF and OCR
│   ├── state.py             # in-memory chat state
│   └── vision.py            # single or multiple images
└── web/
    └── web_tools.py         # DuckDuckGo
```

### Privacy and security

- Messages pass through Telegram servers.
- LLM requests go to the configured Ollama instance.
- History is not persisted to disk and is cleared on restart.
- Temporary images are deleted after processing.
- Never publish a real token, personal Telegram ID, or downloaded documents.
- `.venv`, `downloads`, caches, and local backup files are excluded through `.gitignore`.

### Troubleshooting

- **`ModuleNotFoundError`**: activate the environment and run `pip install -r requirements.txt`.
- **Ollama is unavailable**: check `ollama list` and `OLLAMA_BASE_URL`.
- **Images fail**: select a model advertising the `vision` capability.
- **Settings commands are rejected**: set your numeric `TELEGRAM_OWNER_ID` in `config.py` and restart.
- **VRAM is approximate**: check `nvidia-smi`; the Windows CIM fallback may report an inaccurate value.

### License

MIT.
