from __future__ import annotations

import re
from pathlib import Path
from typing import cast

from semchunk import semchunk

# Matches any ASCII alphanumeric character; chunks without a match are junk.
_ALPHANUMERIC = re.compile(r"[A-Za-z0-9]")

# Matches http(s) URLs; \S+ keeps matching until the next whitespace.
_URL = re.compile(r"https?://\S+")

# Punctuation commonly attached to a URL that is not part of it, e.g. the
# closing paren of a markdown link or a sentence-final period.
_URL_TRAILING_PUNCT = ".,;:!?)'\">"

# URLs longer than this many characters are shortened.
URL_MAX_LENGTH = 100


def _shorten_long_urls(text: str) -> str:
    """Shorten http(s) URLs longer than ``URL_MAX_LENGTH`` characters.

    Each match is stripped of trailing punctuation that belongs to the
    surrounding text (e.g. the closing paren of a markdown link or a
    sentence-final period). A remaining URL longer than ``URL_MAX_LENGTH``
    is replaced by its first ``URL_MAX_LENGTH`` characters plus ``...``.

    Args:
        text (str): The text to preprocess.

    Returns:
        str: The text with overlong URLs shortened.
    """

    def _replace(match: re.Match[str]) -> str:
        url = match.group(0)
        stripped = url.rstrip(_URL_TRAILING_PUNCT)
        if len(stripped) <= URL_MAX_LENGTH:
            return url
        return stripped[:URL_MAX_LENGTH] + "..." + url[len(stripped) :]

    return _URL.sub(_replace, text)


def chunk_text(
    text: str,
    chunk_size: int,
    *,
    drop_chunks_without_alphanumerics: bool = False,
    shorten_long_urls: bool = False,
) -> list[str]:
    """
    Split ``text`` into semantically meaningful chunks.

    Args:
        text (str): The text to split.
        chunk_size (int): Maximum tokens per chunk, as measured by tiktoken.
            Callers are responsible for sizing it to their embedder's budget.
        drop_chunks_without_alphanumerics (bool): When ``True``, drop chunks
            that contain no alphanumeric character, e.g. pure-punctuation
            fragments produced by hard-splitting overlong whitespace-free
            tokens such as giant URLs.
        shorten_long_urls (bool): When ``True``, shorten http(s) URLs longer
            than ``URL_MAX_LENGTH`` characters before chunking.

    Returns:
        list[str]: The resulting chunks.
    """

    if shorten_long_urls:
        text = _shorten_long_urls(text)

    chunker = semchunk.chunkerify("gpt-4", chunk_size)
    chunks = cast("list[str]", chunker(text))

    if drop_chunks_without_alphanumerics:
        chunks = [chunk for chunk in chunks if _ALPHANUMERIC.search(chunk)]

    return chunks


def chunk_file(
    filename: str,
    chunk_size: int,
    *,
    drop_chunks_without_alphanumerics: bool = False,
    shorten_long_urls: bool = False,
) -> list[str]:
    """
    Read and chunk the file at ``filename``.

    Args:
        filename (str): Path to the file to chunk.
        chunk_size (int): Maximum tokens per chunk, as measured by tiktoken.
            Callers are responsible for sizing it to their embedder's budget.
        drop_chunks_without_alphanumerics (bool): When ``True``, drop chunks
            that contain no alphanumeric character.
        shorten_long_urls (bool): When ``True``, shorten http(s) URLs longer
            than ``URL_MAX_LENGTH`` characters before chunking.

    Returns:
        list[str]: The resulting chunks.
    """

    contents = Path(filename).read_text()

    return chunk_text(
        contents,
        chunk_size,
        drop_chunks_without_alphanumerics=drop_chunks_without_alphanumerics,
        shorten_long_urls=shorten_long_urls,
    )
