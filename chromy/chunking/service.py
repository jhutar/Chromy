from __future__ import annotations

import re
from pathlib import Path
from typing import cast

from semchunk import semchunk

# Matches any ASCII alphanumeric character; chunks without a match are junk.
_ALPHANUMERIC = re.compile(r"[A-Za-z0-9]")


def chunk_text(
    text: str,
    chunk_size: int,
    *,
    drop_chunks_without_alphanumerics: bool = False,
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

    Returns:
        list[str]: The resulting chunks.
    """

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
) -> list[str]:
    """
    Read and chunk the file at ``filename``.

    Args:
        filename (str): Path to the file to chunk.
        chunk_size (int): Maximum tokens per chunk, as measured by tiktoken.
            Callers are responsible for sizing it to their embedder's budget.
        drop_chunks_without_alphanumerics (bool): When ``True``, drop chunks
            that contain no alphanumeric character.

    Returns:
        list[str]: The resulting chunks.
    """

    contents = Path(filename).read_text()

    return chunk_text(
        contents,
        chunk_size,
        drop_chunks_without_alphanumerics=drop_chunks_without_alphanumerics,
    )
