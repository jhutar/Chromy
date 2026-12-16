from __future__ import annotations

from rich import print

from chromy.output import BrowseFormat, format_browse_rows, print_lines
from chromy.utilities import browse_collection


def handle_browse(
    collection_name: str,
    where_str: str | None = None,
    grep: str | None = None,
    from_time: str | None = None,
    to_time: str | None = None,
    sort: str | None = None,
    output_format: BrowseFormat = BrowseFormat.TABLE,
    limit: int | None = None,
) -> int:
    """Browse collection documents and print them in the requested format."""
    rows = browse_collection(
        collection_name,
        where_str=where_str,
        grep=grep,
        from_time=from_time,
        to_time=to_time,
        sort=sort,
        limit=limit,
    )

    if not rows:
        print("[yellow]No documents found.[/]")
        return 0

    print_lines(format_browse_rows(rows, output_format))
    return 0
