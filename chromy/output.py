from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

from chromadb import QueryResult
from rich.console import Console
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from chromy.utilities import BROWSE_TIME_KEY

CONSOLE = Console()

# Maximum length of the one-line snippet in the browse table.
BROWSE_SNIPPET_LENGTH = 80


class BrowseFormat(str, Enum):
    """Output formats for the ``browse`` command."""

    TABLE = "table"
    IDS = "ids"
    PATHS = "paths"


def print_lines(lines: Sequence[Rule | Table | Text | str]) -> None:
    for line in lines:
        CONSOLE.print(line)


def format_collection_table(collections: Sequence[tuple[str, str]]) -> Table:
    """
    Build a Rich table listing collection names and their embedding models.

    Args:
        collections (Sequence[tuple[str, str]]): Pairs of collection name and
            embedding model spec.

    Returns:
        Table: The rendered table.
    """

    table = Table(title="Collections")
    table.add_column("Name", style="bold", no_wrap=True)
    table.add_column("Embedding model")
    for name, model in collections:
        table.add_row(name, model)
    return table


def format_count_message(collection_name: str, count: int) -> str:
    return (
        f"The '{collection_name}' collection contains [bold green]{count}[/] records."
    )


def format_query_result(result: QueryResult) -> list[Rule | Text]:
    ids = result.get("ids", [[]])
    documents = result.get("documents", [[]])
    distances = result.get("distances", [[]])
    metadatas = result.get("metadatas", [[]])

    first_ids = ids[0] if ids else []
    first_documents = documents[0] if documents else []
    first_distances = distances[0] if distances else []
    first_metadatas = metadatas[0] if metadatas else []

    if not first_ids:
        return [Text.from_markup("[yellow]No results found.[/]")]

    lines: list[Rule | Text] = [Rule(title="Query results")]

    for index, document_id in enumerate(first_ids, start=1):
        lines.append(
            Text.from_markup(f"[bold]{index}[/].\t[green]id[/]\t\t{document_id}")
        )
        i = index - 1

        if i < len(first_distances):
            lines.append(
                Text.from_markup(f"\t[green]distance[/]\t{first_distances[i]}")
            )

        if i < len(first_metadatas):
            metadata = first_metadatas[i]

            if isinstance(metadata, Mapping):
                file_name = metadata.get("file_name")

                if file_name:
                    lines.append(
                        Text.from_markup(f"\t[green]file_name[/]\t{file_name}")
                    )

                extra_items = sorted(
                    (str(key), value)
                    for key, value in metadata.items()
                    if key != "file_name"
                )

                for key, value in extra_items:
                    lines.append(Text.from_markup(f"\t[green]{key}[/]\t{str(value)}"))

        if i < len(first_documents):
            lines.append(Text.from_markup("\n[bold green]Retrieved contents[/]\n"))
            lines.append(Text(first_documents[i]))

        lines.append(Rule())

    return lines


def _browse_snippet(document: str) -> str:
    """Collapse the document to one line, truncated to the snippet length."""

    collapsed = " ".join(document.split())
    if len(collapsed) > BROWSE_SNIPPET_LENGTH:
        return collapsed[: BROWSE_SNIPPET_LENGTH - 1] + "…"
    return collapsed


def format_browse_rows(
    rows: Sequence[tuple[str, str, Mapping[str, Any]]],
    output_format: BrowseFormat = BrowseFormat.TABLE,
) -> list[Rule | Table | Text]:
    """
    Format browse rows as a table, an id list, or a file-path list.

    Args:
        rows (Sequence[tuple[str, str, Mapping[str, Any]]]): ``(id, document,
            metadata)`` tuples in display order.
        output_format (BrowseFormat): ``table`` renders a Rich table with
            metadata columns, char/word counts, and a snippet; ``ids`` prints
            record ids and ``paths`` unique ``file_name`` values, one per line.

    Returns:
        list: Renderable lines for :func:`print_lines`.
    """

    if output_format == BrowseFormat.IDS:
        return [Text(record_id) for record_id, _, _ in rows]

    if output_format == BrowseFormat.PATHS:
        paths: list[str] = []
        for _, _, metadata in rows:
            path = (
                str(metadata.get("file_name", ""))
                if isinstance(metadata, Mapping)
                else ""
            )
            if path and path not in paths:
                paths.append(path)
        return [Text(path) for path in paths]

    table = Table(title="Documents")
    table.add_column("#", style="bold", no_wrap=True, justify="right")
    table.add_column("id", no_wrap=True)
    table.add_column("file_name")
    has_time = any(BROWSE_TIME_KEY in metadata for _, _, metadata in rows)
    if has_time:
        table.add_column(BROWSE_TIME_KEY)
    table.add_column("chars", justify="right")
    table.add_column("words", justify="right")
    table.add_column("snippet")

    for index, (record_id, document, metadata) in enumerate(rows, start=1):
        file_name = (
            str(metadata.get("file_name", "")) if isinstance(metadata, Mapping) else ""
        )
        row: list[str] = [str(index), record_id, file_name]
        if has_time:
            row.append(str(metadata.get(BROWSE_TIME_KEY, "")))
        row.extend(
            [
                str(len(document)),
                str(len(document.split())),
                _browse_snippet(document),
            ]
        )
        table.add_row(*row)

    return [table]
