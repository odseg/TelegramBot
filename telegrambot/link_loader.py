from __future__ import annotations

import ipaddress
import logging
import re
import socket
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from .config import DOWNLOAD_DIR


MAX_LINKS_PER_MESSAGE = 5
MAX_LINK_TEXT_CHARS = 30_000
MAX_TEXT_DOWNLOAD_SIZE = 1_000_000
MAX_HTML_DOWNLOAD_SIZE = 5_000_000
MAX_FILE_DOWNLOAD_SIZE = 20_000_000
MAX_REDIRECTS = 5

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".,!?;:)]}"
_TEXT_EXTENSIONS = {
    ".c", ".cfg", ".conf", ".cpp", ".cs", ".css", ".csv", ".go",
    ".h", ".hpp", ".html", ".ini", ".java", ".js", ".json", ".jsonl",
    ".log", ".md", ".php", ".py", ".rb", ".rs", ".sh", ".sql", ".toml",
    ".ts", ".tsx", ".txt", ".xml", ".yaml", ".yml",
}
_IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
_TEXT_MIME_TYPES = {
    "application/javascript",
    "application/json",
    "application/ld+json",
    "application/sql",
    "application/toml",
    "application/x-httpd-php",
    "application/x-sh",
    "application/x-yaml",
    "application/xml",
    "application/yaml",
}
_HTML_MIME_TYPES = {"application/xhtml+xml", "text/html"}

logger = logging.getLogger(__name__)


@dataclass
class LoadedLink:
    url: str
    name: str
    kind: str
    text: str = ""
    data: bytes = field(default=b"", repr=False)
    file_path: Path | None = None
    error: str | None = None


def extract_urls(text: str) -> list[str]:
    """Return unique HTTP(S) URLs in their original order."""
    urls = []
    for match in _URL_RE.finditer(text):
        url = match.group(0).rstrip(_TRAILING_PUNCTUATION)
        if url and url not in urls:
            urls.append(url)
    return urls


def remove_urls(text: str) -> str:
    """Remove URLs while preserving the user's instruction around them."""
    return _URL_RE.sub("", text).strip()


def _url_name(url: str, default: str = "downloaded_file") -> str:
    name = Path(unquote(urlsplit(url).path)).name
    return name[:255] if name else default


def _response_name(response: requests.Response, url: str) -> str:
    disposition = response.headers.get("Content-Disposition", "")
    match = re.search(
        r"filename\*?\s*=\s*(?:UTF-8''|\")?([^\";]+)",
        disposition,
        re.IGNORECASE,
    )
    if match:
        name = Path(unquote(match.group(1).strip())).name
        if name:
            return name[:255]
    return _url_name(url)


def _validate_remote_url(url: str) -> None:
    """Block local/private network targets, including every redirect."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("Допустимы только обычные HTTP(S)-ссылки")
    if parts.username or parts.password:
        raise ValueError("Ссылки с логином и паролем не поддерживаются")

    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = socket.getaddrinfo(
            parts.hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError("Не удалось разрешить доменное имя") from exc

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if not ip.is_global:
            raise ValueError("Ссылки на локальные и частные сети запрещены")


def _classify_content(url: str, name: str, mime_type: str) -> str:
    suffix = Path(name or urlsplit(url).path).suffix.lower()
    if mime_type in _HTML_MIME_TYPES or suffix in {".htm", ".html"}:
        return "webpage"
    if mime_type == "application/pdf" or suffix == ".pdf":
        return "pdf"
    if mime_type.startswith("image/") or suffix in _IMAGE_EXTENSIONS:
        return "image"
    if (
        mime_type.startswith("text/")
        or mime_type in _TEXT_MIME_TYPES
        or suffix in _TEXT_EXTENSIONS
    ):
        return "text"
    return "binary"


def _read_limited(response: requests.Response, limit: int) -> bytes:
    content_length = response.headers.get("Content-Length")
    try:
        declared_size = int(content_length) if content_length else None
    except ValueError:
        declared_size = None
    if declared_size is not None and declared_size > limit:
        raise ValueError(f"Размер превышает {limit // 1_000_000} МБ")

    chunks = []
    size = 0
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        size += len(chunk)
        if size > limit:
            raise ValueError(f"Размер превышает {limit // 1_000_000} МБ")
        chunks.append(chunk)
    return b"".join(chunks)


def _download(url: str) -> tuple[str, str, str, bytes]:
    current_url = url
    with requests.Session() as session:
        for redirect_number in range(MAX_REDIRECTS + 1):
            _validate_remote_url(current_url)
            response = session.get(
                current_url,
                stream=True,
                allow_redirects=False,
                timeout=(10, 40),
                headers={"User-Agent": "TelegramBot-Link-Reader/1.0"},
            )
            try:
                if response.status_code in {301, 302, 303, 307, 308}:
                    if redirect_number >= MAX_REDIRECTS:
                        raise ValueError("Слишком много перенаправлений")
                    location = response.headers.get("Location")
                    if not location:
                        raise ValueError("Перенаправление без адреса")
                    current_url = urljoin(current_url, location)
                    continue

                response.raise_for_status()
                name = _response_name(response, current_url)
                mime_type = response.headers.get("Content-Type", "")
                mime_type = mime_type.split(";", 1)[0].strip().lower()
                kind = _classify_content(current_url, name, mime_type)
                if kind == "text":
                    limit = MAX_TEXT_DOWNLOAD_SIZE
                elif kind == "webpage":
                    limit = MAX_HTML_DOWNLOAD_SIZE
                else:
                    limit = MAX_FILE_DOWNLOAD_SIZE
                data = _read_limited(response, limit)
                return current_url, name, mime_type, data
            finally:
                response.close()

    raise ValueError("Не удалось загрузить ссылку")


def _decode_text(data: bytes) -> str:
    if b"\x00" in data[:4096]:
        raise ValueError("Бинарное содержимое нельзя прочитать как текст")
    for encoding in ("utf-8-sig", "cp1251", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Не удалось определить кодировку текста")


def _truncate_text(text: str) -> str:
    if len(text) <= MAX_LINK_TEXT_CHARS:
        return text
    return (
        text[:MAX_LINK_TEXT_CHARS]
        + f"\n\n[Содержимое обрезано до {MAX_LINK_TEXT_CHARS} символов]"
    )


def _extract_webpage(data: bytes) -> tuple[str, str]:
    soup = BeautifulSoup(data, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else "Веб-страница"
    for element in soup(
        ["script", "style", "noscript", "svg", "form", "nav", "footer", "aside"]
    ):
        element.decompose()

    root = soup.find("article") or soup.find("main") or soup.body or soup
    lines = []
    previous_blank = False
    for line in root.get_text("\n").splitlines():
        normalized = " ".join(line.split())
        if normalized:
            lines.append(normalized)
            previous_blank = False
        elif lines and not previous_blank:
            lines.append("")
            previous_blank = True
    text = "\n".join(lines).strip()
    if not text:
        raise ValueError("На странице не найден читаемый текст")
    return title, _truncate_text(text)


def load_link(url: str) -> LoadedLink:
    """Download and convert one URL into webpage, text, PDF or image content."""
    try:
        final_url, name, mime_type, data = _download(url)
        kind = _classify_content(final_url, name, mime_type)
        if kind == "binary":
            if data.startswith(b"%PDF-"):
                kind = "pdf"
            elif (
                data.startswith(b"\x89PNG\r\n\x1a\n")
                or data.startswith(b"\xff\xd8\xff")
                or data.startswith((b"GIF87a", b"GIF89a"))
                or data.startswith(b"RIFF") and data[8:12] == b"WEBP"
            ):
                kind = "image"

        if kind == "webpage":
            title, text = _extract_webpage(data)
            return LoadedLink(final_url, title, kind, text=text)

        if kind == "pdf":
            return LoadedLink(final_url, name, kind, data=data)

        if kind == "image":
            image_dir = DOWNLOAD_DIR / "links"
            image_dir.mkdir(parents=True, exist_ok=True)
            suffix = Path(name).suffix.lower()
            if suffix not in _IMAGE_EXTENSIONS:
                suffix = ".jpg"
            path = image_dir / f"{uuid.uuid4().hex}{suffix}"
            path.write_bytes(data)
            return LoadedLink(final_url, name, kind, file_path=path)

        try:
            if len(data) > MAX_TEXT_DOWNLOAD_SIZE:
                raise ValueError("Текстовый файл превышает 1 МБ")
            text = _decode_text(data)
        except ValueError:
            if kind == "text":
                raise
            raise ValueError("Этот тип бинарного файла не поддерживается")
        return LoadedLink(
            final_url,
            name,
            "text",
            text=_truncate_text(text),
        )
    except Exception as exc:
        logger.info("Could not load link %s: %s", url, exc)
        return LoadedLink(url, _url_name(url, "link"), "error", error=str(exc))
