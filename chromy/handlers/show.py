from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rich import print

from chromy.utilities import show_document


def handle_show(
    collection_name: str,
    selector: str | None = None,
    where_str: str | None = None,
    with_metadata: bool = False,
    offset: int = 0,
    limit: int | None = None,
) -> int:
    """Print one stored document in full, optionally followed by its metadata."""

    record_id, document, metadata = show_document(
        collection_name, selector=selector, where_str=where_str
    )

    lines = document.splitlines()[offset:]
    if limit is not None:
        lines = lines[:limit]

    if lines:
        print("\n".join(lines))

    if with_metadata:
        print()
        print(f"[bold]Metadata[/] ([green]id[/]: {record_id}):")
        for key, value in _sorted_metadata(metadata):
            print(f"[green]{key}[/]: {value}")

    return 0


def _sorted_metadata(metadata: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return the metadata rows as sorted printable (key, value) pairs."""

    return sorted((str(key), str(value)) for key, value in metadata.items())
